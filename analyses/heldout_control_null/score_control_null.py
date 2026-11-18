"""Score one encoded model against the held-out control null (all statistics, every cell type).

Input: a JSON manifest {"runs": [...]}; --index selects one model x dataset x seed. Each run gives
the latent of the data object (`latent`), the held-out controls encoded by the same model
(`surplus_latent`, encode_controls.py), the cell-type and perturbation columns, the control label,
the cell types, the minimum arm size, the expected pairs [[cell type, perturbation, cells], ...],
and the sha256 of every input file (`source_hashes`: latent, surplus_latent, checkpoint, data,
encoding_audit), which are checked first. Per cell type and statistic: the observed statistic of
every arm against the cell type's controls, the null of held-out controls for every arm size
(heldout_control_null.py) and z. Writes per_pert_control_null.csv (method, dataset, seed,
cell_type, perturbation, statistic, n_pert_cells, n_ctrl_cells, n_surplus_cells, T_obs, E_T_null,
sd_T_null, s0, z, null_draws), the null values per size (stratum_<i>/*.npy) and audit.json into
--output, a new folder.

Example:
  python -m analyses.heldout_control_null.score_control_null --manifest manifest.json --index 0 \
      --output control_null/gpae_nb_seed42
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from analyses.heldout_control_null.heldout_control_null import (CachedNullMetrics, metric_value,
                                                                sample_null, standardize_observed)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def validate_source_files(row):
    expected=row.get('source_hashes',{})
    required=[row[k] for k in ['latent','surplus_latent','checkpoint','data','encoding_audit']]
    if not expected or any(p not in expected for p in required):
        raise ValueError('Missing required input/checkpoint/audit file hash')
    actual={}
    for path,digest in sorted(expected.items()):
        if not Path(path).is_file():raise FileNotFoundError(path)
        actual[path]=sha(path)
        if actual[path]!=digest:raise ValueError(f'Source hash mismatch: {path}')
    audit=json.loads(Path(row['encoding_audit']).read_text())
    if audit.get('status')!='PASS':raise ValueError('Encoder audit is not PASS')
    checks=audit.get('checks',{})
    for flag in ['production_reference_replay_pass','preserves_input_feature_order',
                 'same_encoding_recipe','control_source_identity_pass',
                 'training_cohort_disjoint_pass']:
        if checks.get(flag) is not True:raise ValueError(f'Missing encoder gate {flag}')
    return actual


def score_run(row,output,progress=None):
    import anndata as ad
    sources=validate_source_files(row)
    prod,pool=ad.read_h5ad(row['latent']),ad.read_h5ad(row['surplus_latent'])
    ct_col,pert_col=row['ct_col'],row['pert_col']
    ctrl=row['control_condition']; cts=row['cell_types'];mincells=int(row['min_pert_cells'])
    if len(cts)!=len(set(cts)) or not cts:raise ValueError('Invalid cell-type list')
    for data in [prod,pool]:
        if not data.obs_names.is_unique:raise ValueError('Duplicate obs_names')
        for col in [ct_col,pert_col]:
            if col not in data.obs or data.obs[col].isna().any():
                raise ValueError(f'Missing {col} metadata')
    if set(pool.obs_names)&set(prod.obs_names):
        raise ValueError('Surplus pool overlaps entire production cohort')
    if not (pool.obs[pert_col].astype(str)==str(ctrl)).all():
        raise ValueError('Non-control cells in surplus pool')
    if not np.array_equal(prod.var_names,pool.var_names):
        raise ValueError('Latent-coordinate identity/order mismatch')
    key=row.get('latent_key','X')
    def matrix(a):
        z=a.X if key=='X' else a.obsm[key]
        z=z.toarray() if hasattr(z,'toarray') else np.asarray(z)
        if z.ndim!=2 or not np.isfinite(z).all():raise ValueError('Invalid latent matrix')
        return z.astype(np.float64)
    zp,zs=matrix(prod),matrix(pool)
    if zp.shape[1]!=zs.shape[1]:raise ValueError('Latent dimensionality mismatch')
    allpairs=[];groups={}
    labels=prod.obs[pert_col].astype(str).to_numpy();pcts=prod.obs[ct_col].astype(str).to_numpy()
    scts=pool.obs[ct_col].astype(str).to_numpy()
    for ct in cts:
        selected=np.flatnonzero(pcts==str(ct))
        if not len(selected):raise ValueError(f'Missing production stratum {ct}')
        ref=np.flatnonzero((pcts==str(ct))&(labels==str(ctrl)))
        if len(ref)<2:raise ValueError(f'Insufficient reference cells: {ct}')
        arms=[]
        for pert in sorted(set(labels[selected])-{str(ctrl)}):
            ix=np.flatnonzero((pcts==str(ct))&(labels==pert))
            if len(ix)>=mincells:
                arms.append((pert,ix));allpairs.append([ct,pert,len(ix)])
        groups[ct]=(ref,np.flatnonzero(scts==str(ct)),arms)
    expected=row.get('expected_pairs')
    if expected is None or sorted(allpairs)!=sorted(expected):
        raise ValueError('Declared complete perturbation/cell-count coverage mismatch')
    rows=[];metaaudit=[];draws=int(row.get('null_draws',200));seed=int(row.get('scoring_seed',42))
    for ci,ct in enumerate(cts):
        ref,six,arms=groups[ct]
        if not arms:raise ValueError(f'No eligible arms in {ct}')
        sizes=np.array([len(ix) for _,ix in arms],dtype=int)
        if sizes.max()>len(six):
            missing=[p for p,ix in arms if len(ix)>len(six)]
            raise ValueError(f'Without-replacement pool unavailable for {ct}: pool={len(six)}, '
                             f'arms={missing}')
        cache=CachedNullMetrics(zs[six],zp[ref],pool.obs_names[six],prod.obs_names[ref],
              prod.obs_names,
              energy_max_cells=int(row.get('energy_max_cells',300)),
              silhouette_max_cells=int(row.get('silhouette_max_cells',5000)),
              max_cache_bytes=int(row.get('max_cache_bytes',2**31)))
        cdir=Path(output)/f'stratum_{ci}';cdir.mkdir()
        for metric in ['l2','energy','silhouette']:
            obs=np.array([metric_value(zp[ix],zp[ref],metric,seed,
                cache.energy_max_cells,cache.silhouette_max_cells) for _,ix in arms])
            nulls={}
            for n in np.unique(sizes):
                def step(event):
                    if progress:progress(dict(stratum=ct,metric=metric,n=int(n),**event))
                entry=sample_null(cache,metric,int(n),draws=draws,seed=seed,progress=step)
                nulls[int(n)]=entry
                np.save(cdir/f'{metric}_n{n}_null.npy',entry['values'],allow_pickle=False)
                if progress:progress(dict(stratum=ct,metric=metric,n=int(n),draws=draws,
                                         finite=True,selection_sha256=entry['selection_sha256']))
            z,mu,sd,s0=standardize_observed(obs,sizes,nulls,float(row.get('s0_percentile',5)))
            for j,(pert,ix) in enumerate(arms):
                rows.append(dict(method=row['method'],dataset=row['dataset'],seed=row['seed'],
                    cell_type=ct,perturbation=pert,statistic=metric,n_pert_cells=len(ix),
                    n_ctrl_cells=len(ref),n_surplus_cells=len(six),T_obs=float(obs[j]),
                    E_T_null=float(mu[j]),sd_T_null=float(sd[j]),s0=s0,z=float(z[j]),
                    null_draws=draws))
            metaaudit.append(dict(stratum=ct,metric=metric,cache_mode=cache.cache_mode,
                cache_bytes=cache.cache_bytes,
                null_by_size={str(n):{k:v for k,v in val.items() if k!='values'}
                              for n,val in nulls.items()}))
    with (Path(output)/'per_pert_control_null.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(Path(output)/'audit.json',dict(status='PASS',source_hashes=sources,
         n_pairs=len(allpairs),n_rows=len(rows),nulls=metaaudit,
         interpretation='Conditional finite-pool control-reference standardized scores; '
                        'not calibrated p/q values or biological ground truth.'))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--manifest',required=True);p.add_argument('--index',type=int,required=True)
    p.add_argument('--output',required=True);a=p.parse_args()
    if os.environ.get('PYTHONOPTIMIZE') or __debug__ is False:
        raise RuntimeError('Optimized Python is unsupported')
    manifest=json.loads(Path(a.manifest).read_text());runs=manifest['runs']
    if len({(r['dataset'],r['method'],r['seed']) for r in runs})!=len(runs):
        raise ValueError('Duplicate model identity in manifest')
    if not 0<=a.index<len(runs):raise ValueError('Manifest index out of range')
    row=runs[a.index];out=Path(a.output);out.mkdir(parents=True,exist_ok=False);start=time.time()
    dump(out/'STARTED.json',dict(row=row,manifest_sha256=sha(a.manifest)))
    def progress(event):
        event['elapsed_seconds']=time.time()-start
        with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        print(json.dumps(event),flush=True)
    try:
        rows=score_run(row,out,progress)
        outputs={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
        dump(out/'COMPLETE.json',dict(status='PASS',n_rows=len(rows),
             elapsed_seconds=time.time()-start,
             manifest_sha256=sha(a.manifest),outputs=outputs))
    except Exception as exc:
        dump(out/'FAILED.json',dict(status='FAILED',error=repr(exc),
                                    elapsed_seconds=time.time()-start))
        raise


if __name__=='__main__':main()
