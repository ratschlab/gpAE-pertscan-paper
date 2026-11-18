"""Decode one trained model on a fixed subset of its training cells (reconstruction scoring).

Reads one row of a decoder manifest written by prep_row.py ({"runs": [row]}: data object,
latent, checkpoint, model config, model kind and the columns to check); the latent's cells, in
data-file order, are the cohort. Steps:
1. checks: the data object's md5, the config's and checkpoint's sha256 (when the row gives them),
   cell names, and the perturbation and cell-type columns of latent and data;
2. cells: the first --cells (10,000) of np.random.default_rng(20261019).permutation(n cells), so
   that every method of a dataset decodes the same cells; numpy and torch are seeded with 19057;
3. the latent is re-encoded and must match the stored latent within 2e-4 (latent replay);
4. one draw per cell from the model's predictive distribution: scvi, posterior_predictive_sample;
   cvi and cvip, a ZINB draw from the salient and background latents (controls use the training
   background latent); gpae, reconstruct_nb_lognorm(sample=True, sample_latent=True) for gpAE-NB
   and NB-VAE and a draw of the hurdle-quantile decoder in its log space for gpAE-CRPS and CRPS;
   mse, the deterministic MSE-AE decoder (no predictive distribution). Count draws are returned
   as log1p CP10K.
Writes <out>/original.h5ad, reconstructed.h5ad, cells.tsv, genes.tsv and COMPLETE.json (inputs,
checks, seeds, readout, and the sha256 of the outputs, which score_reconstruction.py checks).
The draws depend on the device (CPU or GPU); the paper's decodes used the CPU.

Needs anndata, torch, scvi-tools and gpAE (gpae); ContrastiveVI+ decoding needs its model class
importable as the module named in the row (cvip_module, default models.contrastive_vi_plus).

Example:
  python -m scoring.reconstruction.reconstruct_subset --manifest manifests/shi__gpae_nb__s42.json \\
      --index 0 --out decode/shi__gpae_nb__s42
"""
import argparse, importlib, json, hashlib, time, os, sys
from pathlib import Path
import numpy as np

def sha(p, algorithm='sha256'):
    h=hashlib.new(algorithm)
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def dense(x):
    if hasattr(x,'toarray'):return x.toarray()
    if hasattr(x,'todense'):return np.asarray(x.todense())
    return np.asarray(x)

def main(a):
    import anndata as ad, torch, yaml
    from scipy import sparse
    row=json.loads(Path(a.manifest).read_text())['runs'][a.index]
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);t=time.time()
    if row.get('config_sha256'):assert sha(row['config'])==row['config_sha256']
    expected_md5=row.get('data_md5') or row.get('input_provenance',{}).get('md5')
    actual_md5=sha(row['data'],'md5')
    if expected_md5:assert actual_md5==expected_md5,('training input mismatch',actual_md5,
                                                     expected_md5)
    # Whole cohort is loaded before conditioning statistics are calculated.
    if a.stream_input:
        import h5py
        from anndata._io.specs import read_elem
        from anndata._core.sparse_dataset import sparse_dataset
        with h5py.File(row['latent'],'r') as f:
            lat=ad.AnnData(obs=read_elem(f['obs']),var=read_elem(f['var']))
        with h5py.File(row['data'],'r') as f:
            # Keep full-cohort metadata for conditioning; expression remains on disk.
            data=ad.AnnData(obs=read_elem(f['obs']),var=read_elem(f['var']))
    else:
        lat=ad.read_h5ad(row['latent']);data=ad.read_h5ad(row['data'])
    assert data.obs_names.is_unique and lat.obs_names.is_unique and data.var_names.is_unique
    pos=data.obs_names.get_indexer(lat.obs_names);assert (pos>=0).all()
    data=data[pos].copy();assert data.obs_names.equals(lat.obs_names)
    cfg=yaml.safe_load(Path(row['config']).read_text()) if row.get('config') else {}
    perturbation_column=row.get('perturbation_column',cfg.get('data',{}).get('perturbation_column',
                                                                             'perturbation'))
    for col in [perturbation_column,row.get('cell_type_column','cell_type')]:
        assert np.array_equal(data.obs[col].astype(str),lat.obs[col].astype(str)),col
    # Identical cell selection for all methods with identical cohort; hash it below.
    selected=np.random.default_rng(20261019).permutation(data.n_obs)[:min(a.cells,data.n_obs)]
    if a.stream_input:
        def read_rows(node, indices):
            if isinstance(node,h5py.Group):return sparse_dataset(node)[indices]
            # h5py dense indexing needs ascending rows; restore exact requested order.
            order=np.argsort(indices);return node[indices[order]][np.argsort(order)]
        with h5py.File(row['data'],'r') as f:
            sub=ad.AnnData(X=read_rows(f['X'],pos[selected]),obs=data.obs.iloc[selected].copy(),
                           var=data.var.copy())
            if 'counts' in f.get('layers',{}):
                sub.layers['counts']=read_rows(f['layers/counts'],pos[selected])
    else:
        sub=data[selected].copy()
    if a.stream_input:
        with h5py.File(row['latent'],'r') as f:expected=dense(read_rows(f['X'],selected))
    else:expected=dense(lat.X[selected])
    assert np.isfinite(expected).all()
    np.random.seed(19057);torch.manual_seed(19057)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(19057)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    ckpath=Path(row['checkpoint']);checkpoint_sha=sha(ckpath)
    if row.get('expected_checkpoint_sha256'):
        assert checkpoint_sha==row['expected_checkpoint_sha256']
    info=dict(run=row,device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None,
              perturbation_column=perturbation_column,checkpoint_sha256=checkpoint_sha,
              input_md5=actual_md5,latent_sha256=sha(row['latent']),stream_input=a.stream_input,
              selection_seed=20261019,draw_seed=19057,
              n_full_cells=data.n_obs,n_cells=sub.n_obs,n_genes=sub.n_vars,
              scope='descriptive reconstruction of training-input cohort; not held-out '
                    'generalization',
              sample_design='uniform cells without replacement; population-abundance weighted')
    (out/'STARTED.json').write_text(json.dumps(info,indent=2))
    kind=row['kind'];method=row['method']; batch=256
    if kind in ['scvi','cvi','cvip']:
        import scvi
        if kind!='cvip':
            from scvi.external import ContrastiveVI
        if kind=='cvip':
            ContrastiveVIPlusModel=importlib.import_module(
                row.get('cvip_module','models.contrastive_vi_plus')).ContrastiveVIPlusModel
            cls=ContrastiveVIPlusModel
            # Loading transfers the original saved registry, including all label categories.
            from scvi.model.base import BaseModelClass
            # This artifact was saved with BaseModelClass.save; the CVI+ override
            # instead accepts an in-memory Lightning checkpoint dict.
            saved=torch.load(ckpath,map_location='cpu',weights_only=False)
            assert {'model_state_dict','var_names','attr_dict'} <= set(saved)
            del saved
            model=BaseModelClass.load.__func__(cls,str(ckpath.parent),adata=sub,
                                               use_gpu=(device=='cuda'))
        else:
            cls=scvi.model.SCVI if kind=='scvi' else ContrastiveVI
            cls.setup_anndata(sub,layer='counts');model=cls.load(str(ckpath.parent),adata=sub,
                                                                 accelerator=device,device=0
                                                                 if device=='cuda' else 'auto')
        got=(model.get_latent_representation(sub) if kind=='scvi'
             else model.get_latent_representation(sub,representation_kind='salient'))
        err=float(np.max(np.abs(got-expected)));assert np.allclose(got,expected,rtol=2e-4,
                                                                   atol=2e-4),('latent replay',err)
        blocks=[]
        model.module.eval()
        if kind in ['cvi','cvip']:
            background_label=row['background_label']
            full_bg=data.obs[perturbation_column].astype(str).eq(background_label)
            chosen_bg=sub.obs[perturbation_column].astype(str).eq(background_label)
            assert full_bg.any() and (~full_bg).any()
            assert int(full_bg.sum())==row['expected_background_count'], \
                'training background count mismatch'
            membership_source=row['background_evidence']
            if kind=='cvip':
                import pandas as pd
                split=pd.read_csv(row['training_split'],index_col='obs_name')
                assert sha(row['training_split'])==row['training_split_sha256']
                assert split.index.is_unique and set(split.index)==set(data.obs_names)
                split=split.loc[data.obs_names]
                assert np.array_equal(split['group'].eq('background').to_numpy(),
                                      full_bg.to_numpy()), 'training background membership mismatch'
                assert set(split['group'])=={'background','target'}
            info['background_decode']={'label':background_label,'n_full':int(full_bg.sum()),
                                       'n_selected':int(chosen_bg.sum()),
                                       'membership_source':membership_source,'rule':'zero'
                                       if kind=='cvi' else 'learned basal_mean'}
            # Compare against the model's actual training inference path on a small fixture.
            from scvi import REGISTRY_KEYS
            fixture_idx=np.r_[np.flatnonzero(chosen_bg)[:3],np.flatnonzero(~chosen_bg)[:3]]
            nbg=min(3,int(chosen_bg.sum()));assert nbg>0 and len(fixture_idx)>nbg
            fixture=sub[fixture_idx].copy()
            tensors=next(iter(model._make_data_loader(adata=model._validate_anndata(fixture),
                                                      batch_size=len(fixture_idx),shuffle=False)))
            args={'x':tensors[REGISTRY_KEYS.X_KEY].to(device),
                  'batch_index':tensors[REGISTRY_KEYS.BATCH_KEY].to(device)}
            if kind=='cvip':args['labels']=tensors[REGISTRY_KEYS.LABELS_KEY].to(device)
            with torch.no_grad(),torch.random.fork_rng(devices=[] if device=='cpu'
                                                       else [torch.cuda.current_device()]):
                torch.manual_seed(6731)
                actual=model.module.inference(background={k:v[:nbg] for k,v in args.items()},
                                              target={k:v[nbg:] for k,v in args.items()},
                                              n_samples=1)
                torch.manual_seed(6731)
                generic=model.module._generic_inference(**args,n_samples=1)
                corrected=generic['s'].clone()
                corrected[:nbg]=0 if kind=='cvi' else model.module.basal_mean.reshape(1,-1)
                torch.testing.assert_close(corrected[:nbg],actual['background']['s'],rtol=0,atol=0)
                torch.testing.assert_close(corrected[nbg:],actual['target']['s'],rtol=0,atol=0)
                torch.testing.assert_close(generic['z'],torch.cat([actual['background']['z'],
                                                                   actual['target']['z']]),rtol=0,
                                                                   atol=0)
            info['background_decode']['training_inference_fixture']='PASS'
            print(json.dumps({'training_inference_fixture':'PASS','kind':kind,'n_background':nbg}),
                  flush=True)
        with torch.no_grad():
            for start in range(0,sub.n_obs,batch):
                part=sub[start:start+batch].copy()
                if kind=='scvi':v=model.posterior_predictive_sample(part,n_samples=1,
                                                                    batch_size=batch);v=dense(v)
                else:
                    from scvi import REGISTRY_KEYS
                    from scvi.distributions import ZeroInflatedNegativeBinomial
                    dl=model._make_data_loader(adata=model._validate_anndata(part),batch_size=batch,
                                               shuffle=False)
                    vals=[];offset=0
                    for tensors in dl:
                        x=tensors[REGISTRY_KEYS.X_KEY].to(device)
                        b=tensors[REGISTRY_KEYS.BATCH_KEY].to(device)
                        extra=({'labels':tensors[REGISTRY_KEYS.LABELS_KEY].to(device)}
                               if kind=='cvip' else {})
                        inf=model.module._generic_inference(x=x,batch_index=b,n_samples=1,**extra)
                        mask=torch.as_tensor(
                            part.obs[perturbation_column].astype(str).eq(background_label)
                            .to_numpy()[offset:offset+len(x)],device=device)
                        salient=inf['s'].clone()
                        salient[mask]=0 if kind=='cvi' else model.module.basal_mean.reshape(1,-1)
                        offset+=len(x)
                        gen=model.module._generic_generative(z=inf['z'],s=salient,
                                                             library=inf['library'],batch_index=b)
                        vals.append(ZeroInflatedNegativeBinomial(
                            mu=gen['px_rate'],theta=gen['px_r'],
                            zi_logits=gen['px_dropout']).sample().cpu().numpy())
                    v=np.concatenate(vals)
                v=np.asarray(v,dtype=np.float32)
                if v.ndim==3 and v.shape[-1]==1:v=v[:,:,0]
                assert v.shape==(part.n_obs,sub.n_vars) and np.isfinite(v).all() and (v>=0).all()
                v=np.log1p(v/np.maximum(v.sum(1,keepdims=True),1)*1e4);blocks.append(v)
                print(json.dumps({'finite_embedding_decode_cells':min(start+batch,sub.n_obs),
                                  'elapsed_s':time.time()-t}),flush=True)
        recon=np.concatenate(blocks)
        info['readout']='posterior latent sample plus likelihood sample, then log1p CP10K'
        if kind in ['cvi','cvip']:info['readout']+='; controls use training background latent'
        info['scvi_version']=scvi.__version__
    elif kind=='mse':
        from gpae.models.mse_ae import MSEAutoEncoder
        cfg=yaml.safe_load(Path(row['config']).read_text());mc=cfg['model']
        model=MSEAutoEncoder(input_dim=data.n_vars,latent_dim=mc['latent_dim'],
                             hidden_units=mc['hidden_units'],beta=mc['beta'],
                             dropout=mc['dropout']).to(device).eval()
        ck=torch.load(ckpath,map_location=device,
                      weights_only=False);model.load_state_dict(ck['model_state'])
        codes=[];blocks=[]
        with torch.no_grad():
            for start in range(0,sub.n_obs,batch):
                x=torch.tensor(dense(sub.X[start:start+batch]),dtype=torch.float32,device=device)
                z=model.encode(x);v=model.decode(z)
                codes.append(z.cpu().numpy());blocks.append(v.cpu().numpy())
                print(json.dumps({'finite_embedding_decode_cells':min(start+batch,sub.n_obs),
                                  'finite':bool(torch.isfinite(v).all()),
                                  'elapsed_s':time.time()-t}),flush=True)
        got=np.concatenate(codes);err=float(np.max(np.abs(got-expected)))
        assert np.allclose(got,expected,rtol=2e-4,atol=2e-4),('latent replay',err)
        recon=np.concatenate(blocks)
        info['readout']=('deterministic MSE decoder in log-normalized space; '
                         'no predictive distribution')
    elif kind=='gpae':
        from gpae.utils.loading import load_model
        from gpae.utils.utils import (extract_log_library_sizes,standardize_log_lib,
                                      reconstruct_nb_lognorm)
        from gpae.scripts.reconstruct import _reconstruct_batched
        cfg=yaml.safe_load(Path(row['config']).read_text()); model,ck=load_model(str(ckpath),cfg,
                                                                                 data.n_vars,device)
        is_nb=cfg['model'].get('backbone')=='nb_vae';lib=None
        if cfg['model'].get('lib_size_conditioning',False):
            raw=extract_log_library_sizes(data,column=cfg['model'].get('lib_size_column'))
            full,mean,std=standardize_log_lib(raw,ck.get('lib_mean'),
                                              ck.get('lib_std'));lib=full[selected]
            info['library_conditioning']={'mean':float(mean),'std':float(std),
                                          'computed_before_subsetting':True,'source':'checkpoint'
                                          if ck.get('lib_mean') is not None
                                          and ck.get('lib_std') is not None else 'full cohort'}
        values=[]
        with torch.no_grad():
            for start in range(0,sub.n_obs,batch):
                x=sub.layers['counts'][start:start+batch] if is_nb else sub.X[start:start+batch]
                values.append(model.encode(torch.tensor(dense(x),dtype=torch.float32,
                                                        device=device)).cpu().numpy())
        got=np.concatenate(values);err=float(np.max(np.abs(got-expected)))
        assert np.allclose(got,expected,rtol=2e-4,atol=2e-4),('latent replay',err)
        # Match posterior-predictive semantics across NB and scVI.
        blocks=[]
        for start in range(0,sub.n_obs,batch):
            if is_nb:v=reconstruct_nb_lognorm(model,sub.layers['counts'][start:start+batch],device,
                                              batch=batch,sample=True,sample_latent=True)
            else:v=_reconstruct_batched(model,sub.X[start:start+batch],device,batch=batch,
                                        recon_strategy='sample',log_lib=None if lib is None
                                        else lib[start:start+batch])
            assert np.isfinite(v).all();blocks.append(v)
            print(json.dumps({'finite_embedding_decode_cells':min(start+batch,sub.n_obs),
                              'elapsed_s':time.time()-t}),flush=True)
        recon=np.concatenate(blocks)
        info['readout']=('posterior latent and NB likelihood sampled' if is_nb
                         else 'hurdle quantile distribution sampled; deterministic encoder')
    else:raise ValueError('Unsupported decoder adapter: '+kind)
    assert recon.shape==sub.shape and np.isfinite(recon).all()
    info['latent_replay_max_abs_error']=err
    # The original X is the log-normalised gene space of the training input.
    original=ad.AnnData(X=sub.X.copy(),obs=sub.obs.copy(),var=sub.var.copy())
    reconstructed=ad.AnnData(X=recon,obs=sub.obs.copy(),var=sub.var.copy())
    original.write_h5ad(out/'original.h5ad');reconstructed.write_h5ad(out/'reconstructed.h5ad')
    sub.obs_names.to_series().to_csv(out/'cells.tsv',index=False,
                                     header=False);sub.var_names.to_series().to_csv(out/'genes.tsv',
                                                                                    index=False,
                                                                                    header=False)
    info.update(elapsed_seconds=time.time()-t,original_sha256=sha(out/'original.h5ad'),
                reconstruction_sha256=sha(out/'reconstructed.h5ad'),
                cells_sha256=sha(out/'cells.tsv'),genes_sha256=sha(out/'genes.tsv'),
                status='COMPLETE')
    (out/'COMPLETE.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Decode one trained model on 10,000 of its training '
                                          'cells.')
    p.add_argument('--manifest',required=True,help='decoder manifest written by prep_row.py')
    p.add_argument('--index',type=int,required=True,help='row of the manifest (0 for prep_row.py '
                                                         'output)')
    p.add_argument('--out',required=True,help='new folder for the decode')
    p.add_argument('--cells',type=int,default=10000)
    p.add_argument('--stream-input',action='store_true',help='read the data object row by row '
                                                             '(large data)')
    main(p.parse_args())
