"""Encode held-out control cells with a trained model's saved checkpoint (no training, no decoding).

The held-out controls are control cells of the dataset that are not in the data object the model
trained on. A control input (an h5ad of the dataset's control cells with `X` and `layers['counts']`,
the data object's genes in its order) holds both the data object's reference controls and the
held-out ones. Before anything is written the script checks that the reference controls'
expression equals the data object's, re-encodes them and compares the result with the model's
stored latent (absolute and relative tolerance 2e-4), and checks every input file against the
hashes of the manifest. Supported models: gpAE and its backbones (`kind` gpae), MSE-AE (mse),
scVI (scvi), contrastiveVI (cvi) and contrastiveVI+ (cvip; its module, `cvip_module`, default
`models.contrastive_vi_plus`, must be importable). Writes surplus_latent.h5ad (the held-out
controls' latent, posterior means for the scVI family) and encoding_audit.json into --output, a new
folder.

Example:
  python -m analyses.heldout_control_null.encode_controls --manifest manifest.json --index 0 \
      --output encoded/gpae_nb_seed42 --device cuda
"""
import argparse, hashlib, importlib, inspect, json, os, sys, time
from pathlib import Path
import numpy as np

def sha(path,algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):h.update(part)
    return h.hexdigest()

def dense(x):return x.toarray() if hasattr(x,'toarray') else np.asarray(x)

def check(condition,message):
    if not condition:raise ValueError(message)

def load_scvi_model(cls,directory,adata,device):
    parameters=inspect.signature(cls.load).parameters
    kw={'adata':adata}
    if 'accelerator' in parameters:
        kw.update(accelerator=device,device=0 if device=='cuda' else 'auto')
    elif 'use_gpu' in parameters:kw['use_gpu']=(device=='cuda')
    else:
        raise ValueError('Unsupported saved-model load interface; explicit device selection '
                         'required')
    return cls.load(str(directory),**kw)

def posterior_mean_latent(model,adata,kind):
    parameters=inspect.signature(model.get_latent_representation).parameters
    check('give_mean' in parameters,'Cannot verify posterior-mean latent interface')
    kw={'adata':adata,'give_mean':True,'batch_size':256}
    if kind!='scvi':kw['representation_kind']='salient'
    return model.get_latent_representation(**kw)

def verify_replay(actual,expected,atol=2e-4,rtol=2e-4):
    actual,expected=np.asarray(actual),np.asarray(expected)
    check(actual.shape==expected.shape and np.isfinite(actual).all()
          and np.isfinite(expected).all(),'Invalid reference latent replay shapes/values')
    error=float(np.max(np.abs(actual-expected)))
    check(np.allclose(actual,expected,atol=atol,rtol=rtol),
          'Archived reference latent replay failed: '+str(error))
    scale=np.maximum(expected.std(axis=0,ddof=1),np.finfo(np.float64).eps)
    return {'max_abs_error':error,'rms_error':float(np.sqrt(np.mean((actual-expected)**2))),
            'max_error_per_control_sd':float(np.max(np.abs(actual-expected)/scale)),
            'atol':atol,'rtol':rtol}

def read_rows(node,indices,n_cols):
    """Read only the requested rows of a dense or CSR matrix of an h5ad file, in the requested
    order."""
    import h5py
    from scipy import sparse
    ix=np.asarray(indices,dtype=np.int64)
    if isinstance(node,h5py.Dataset):
        result=np.empty((len(ix),n_cols),dtype=node.dtype)
        for j,i in enumerate(ix):result[j]=node[int(i)]
        return result
    enc=node.attrs.get('encoding-type','')
    if isinstance(enc,bytes):enc=enc.decode()
    check(enc=='csr_matrix',f'Only dense/CSR row reads supported, got {enc}')
    ptr=node['indptr'][:]
    lengths=ptr[ix+1]-ptr[ix]
    outptr=np.r_[0,np.cumsum(lengths,dtype=np.int64)]
    data=np.empty(int(outptr[-1]),dtype=node['data'].dtype)
    cols=np.empty(int(outptr[-1]),dtype=node['indices'].dtype)
    for j,i in enumerate(ix):
        a,b=int(ptr[i]),int(ptr[i+1]);oa,ob=int(outptr[j]),int(outptr[j+1])
        data[oa:ob]=node['data'][a:b];cols[oa:ob]=node['indices'][a:b]
    return sparse.csr_matrix((data,cols,outptr),shape=(len(ix),n_cols))

def read_meta(path):
    import h5py
    from anndata._io.specs import read_elem
    with h5py.File(path,'r') as f:return read_elem(f['obs']),read_elem(f['var'])

def rows(path,idx,var):
    import anndata as ad,h5py
    from anndata._io.specs import read_elem
    with h5py.File(path,'r') as h:
        obs,features=read_elem(h['obs']),read_elem(h['var'])
        selected=np.arange(len(features))[var]
        x=read_rows(h['X'],idx,len(features))[:,selected]
        out=ad.AnnData(X=x,obs=obs.iloc[np.asarray(idx)].copy(),var=features.iloc[selected].copy())
        if 'counts' in h['layers']:
            out.layers['counts']=read_rows(h['layers/counts'],idx,len(features))[:,selected]
        return out

def main(args):
    import anndata as ad, torch, yaml
    runs=json.loads(Path(args.manifest).read_text())['runs']
    check(0<=args.index<len(runs),'Manifest index out of range')
    row=runs[args.index]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);start=time.time()
    def save(name,v):(out/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    save('STARTED.json',{'run':row,'manifest_sha256':sha(args.manifest)})
    try:
        control_source=Path(row['control_input'])
        source_audit=json.loads(Path(row['control_input_audit']).read_text())
        check(source_audit.get('status')=='PASS','Native control input audit has not passed')
        check(sha(control_source)==row['control_input_sha256'],'Control matrix hash mismatch')
        check(source_audit.get('output_sha256')==row['control_input_sha256'],
              'Native audit does not attest this exact control matrix')
        check(sha(row['control_input_audit'])==row['control_input_audit_sha256'],
              'Control source audit hash mismatch')
        check(sha(row['checkpoint'])==row['expected_checkpoint_sha256'],'Checkpoint hash mismatch')
        check(row.get('expected_latent_sha256') is not None,'Missing exact archived latent hash')
        check(sha(row['latent'])==row['expected_latent_sha256'],'Archived latent hash mismatch')
        check(row.get('data_md5') is not None,'Missing exact training-input MD5')
        check(sha(row['data'],'md5')==row['data_md5'],'Exact training-input hash mismatch')
        for path,digest in row.get('model_artifact_hashes',{}).items():
            check(sha(path)==digest,'Saved-model artifact changed: '+path)
        if row.get('config_sha256'):
            check(sha(row['config'])==row['config_sha256'],'Model config hash mismatch')
        po,pv=read_meta(row['latent']);do,dv=read_meta(row['data'])
        pc=row['perturbation_column'];ct=row['cell_type_column'];cl=row['control_condition']
        check(po.index.is_unique and do.index.is_unique and dv.index.is_unique
              and pv.index.is_unique,'Duplicate production cell/feature identity')
        check(po.index.isin(do.index).all(),'Latent cells not in training input')
        for col in [pc,ct]:
            check(col in po and col in do and not po[col].isna().any()
                  and not do[col].isna().any(),'Missing original labels: '+col)
        for col in [pc,ct]:
            check(np.array_equal(po[col].astype(str),do.loc[po.index,col].astype(str)),
                  'Latent/training label mismatch: '+col)
        source=ad.read_h5ad(control_source)
        check(source.obs_names.is_unique and source.var_names.is_unique,
              'Duplicate native control cell or feature identity')
        check(np.array_equal(source.var_names,dv.index),
              'Native and training feature order mismatch')
        check(pc in source.obs and ct in source.obs and not source.obs[[pc,ct]].isna().any().any(),
              'Native source metadata missing')
        check(source.obs[pc].astype(str).eq(cl).all(),'Non-control cells in native control input')
        refnames=po.index[po[pc].astype(str).eq(cl)]
        check(len(refnames)>1 and refnames.isin(source.obs_names).all(),
              'Missing production reference controls')
        sr=source.obs_names.get_indexer(refnames);tr=do.index.get_indexer(refnames)
        # A reference-only read avoids loading the large training expression matrix.
        gold=rows(row['data'],tr,slice(None))
        check(np.array_equal(dense(gold.X),dense(source.X[sr])),
              'Reference log-expression differs from exact training input')
        check('counts' in gold.layers and 'counts' in source.layers,'Missing original count layer')
        check(np.array_equal(dense(gold.layers['counts']),dense(source.layers['counts'][sr])),
              'Reference counts differ from exact training input')
        for col in [pc,ct]:
            check(np.array_equal(gold.obs[col].astype(str),source.obs.iloc[sr][col].astype(str)),
                  'Native reference labels differ')
        extra=~source.obs_names.isin(do.index)
        check(extra.any(),'No controls outside the entire training cohort')
        check(not source.obs_names[extra].isin(po.index).any(),
              'Surplus controls overlap scored latent cells')
        device='cuda' if args.device=='cuda' else 'cpu'
        if device=='cuda':check(torch.cuda.is_available(),'Requested GPU unavailable')
        torch.manual_seed(42);np.random.seed(42)
        torch.set_num_threads(4)
        kind=row['kind']
        cfg=yaml.safe_load(Path(row['config']).read_text()) if row.get('config') else {}
        if kind in ['scvi','cvi','cvip']:
            if kind=='cvip':
                ContrastiveVIPlusModel=importlib.import_module(
                    row.get('cvip_module','models.contrastive_vi_plus')).ContrastiveVIPlusModel
                from scvi.model.base import BaseModelClass
                model=BaseModelClass.load.__func__(ContrastiveVIPlusModel,
                                                   str(Path(row['checkpoint']).parent),
                                                   adata=source,use_gpu=(device=='cuda'))
            else:
                import scvi
                from scvi.external import ContrastiveVI
                cls=scvi.model.SCVI if kind=='scvi' else ContrastiveVI
                # Load transfers the SAVED registry/setup recipe. A fresh
                # setup_anndata call could overwrite batch/covariate semantics.
                model=load_scvi_model(cls,Path(row['checkpoint']).parent,source,device)
            z=posterior_mean_latent(model,source,kind)
        elif kind=='mse':
            from gpae.models.mse_ae import MSEAutoEncoder
            mc=cfg['model']
            model=MSEAutoEncoder(input_dim=source.n_vars,latent_dim=mc['latent_dim'],
                                 hidden_units=mc['hidden_units'],beta=mc['beta'],
                                 dropout=mc['dropout']).to(device).eval()
            ck=torch.load(row['checkpoint'],map_location=device,weights_only=False)
            model.load_state_dict(ck['model_state'])
            values=[]
            with torch.no_grad():
                for k in range(0,source.n_obs,256):
                    x=torch.as_tensor(dense(source.X[k:k+256]),dtype=torch.float32,device=device)
                    values.append(model.encode(x).cpu().numpy())
            z=np.concatenate(values)
        elif kind=='gpae':
            from gpae.utils.loading import load_model
            model,ck=load_model(row['checkpoint'],cfg,source.n_vars,device);model.eval()
            xx=source.layers['counts'] if cfg['model'].get('backbone')=='nb_vae' else source.X
            values=[]
            with torch.no_grad():
                for k in range(0,source.n_obs,256):
                    x=torch.as_tensor(dense(xx[k:k+256]),dtype=torch.float32,device=device)
                    values.append(model.encode(x).cpu().numpy())
                    print(json.dumps({'encoded_controls':min(k+256,source.n_obs),
                                      'elapsed_seconds':time.time()-start}),flush=True)
            z=np.concatenate(values)
        else:raise ValueError('Unsupported saved encoder: '+kind)
        check(z.shape==(source.n_obs,len(pv)) and np.isfinite(z).all(),
              'Non-finite or wrong-shape encoded latents')
        a=ad.read_h5ad(row['latent'],backed='r')
        try:expected=dense(a[po.index.get_indexer(refnames)].X)
        finally:a.file.close()
        replay=verify_replay(z[sr],expected,float(row.get('replay_atol',2e-4)),
                             float(row.get('replay_rtol',2e-4)))
        error=replay['max_abs_error']
        latent=ad.AnnData(X=z[extra],obs=source.obs.loc[extra].copy(),var=pv.copy())
        latent.write_h5ad(out/'surplus_latent.h5ad',compression='gzip')
        reread=ad.read_h5ad(out/'surplus_latent.h5ad')
        check(np.array_equal(reread.obs_names,source.obs_names[extra])
              and np.array_equal(reread.var_names,pv.index),
              'Encoded surplus identities failed roundtrip')
        check(np.array_equal(dense(reread.X),z[extra]),
              'Encoded surplus coordinates failed roundtrip')
        audit={'status':'PASS',
               'run':row,
               'latent_replay_max_abs_error':error,
               'n_reference':len(sr),
               'n_surplus':int(extra.sum()),
               'n_dimensions':z.shape[1],
               'controls_by_partition':latent.obs.groupby(ct,observed=True).size().to_dict(),
               'device':device,
               'gpu':torch.cuda.get_device_name() if device=='cuda' else None,
               'elapsed_seconds':time.time()-start,
               'control_input_sha256':sha(control_source),
               'checkpoint_sha256':sha(row['checkpoint']),
               'surplus_latent_sha256':sha(out/'surplus_latent.h5ad'),
               'checks':{'production_reference_replay_pass':True,
                         'preserves_input_feature_order':True,'same_encoding_recipe':True,
                         'control_source_identity_pass':True,
                         'training_cohort_disjoint_pass':True},
               'interpretation':'Frozen encoder inference only. This does not validate '
                                'exchangeability or discovery calibration.'}
        audit['reference_replay']=replay
        audit['environment']={'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,
                              'model_class':type(model).__module__+'.'+type(model).__name__}
        if kind in ['scvi','cvi','cvip']:
            import scvi
            audit['environment']['scvi']=scvi.__version__
        audit['exact_training_input_md5']=sha(row['data'],'md5')
        audit['archived_latent_sha256']=sha(row['latent'])
        audit['reference_obs_sha256']=hashlib.sha256(
            json.dumps(list(map(str,refnames)),separators=(',',':')).encode()).hexdigest()
        audit['surplus_obs_sha256']=hashlib.sha256(
            json.dumps(list(map(str,latent.obs_names)),separators=(',',':')).encode()).hexdigest()
        save('encoding_audit.json',audit);save('COMPLETE.json',audit)
        print(json.dumps(audit,default=str),flush=True)
    except Exception as exc:
        save('FAILED.json',{'status':'FAILED','error':repr(exc),
                            'elapsed_seconds':time.time()-start})
        raise

def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--manifest',required=True)
    p.add_argument('--index',required=True,type=int)
    p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    return p.parse_args(argv)

if __name__=='__main__':
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError('Optimized Python is not supported')
    main(parse_args())
