"""The scPerturb E-test computed from sufficient statistics, for the Replogle screens.

The same test as reference_etest.py (scperturb.etest), computed from sums and sums of squares, so
that a permutation costs O(cells x PCs) instead of a distance matrix and 100,000 permutations of
every arm are feasible. Three actions:

  validate  checks the statistic and the p-value against scperturb.etest (scperturb 0.1.0) on
            three small random data sets; writes a JSON verdict to --out.
  prepare   keeps the cells of --partition (obs 'cell_type'), drops invalid and composite ('+')
            labels and arms with fewer than 40 cells, runs sc.pp.pca(n_comps=--n-pcs,
            random_state=0) on X as stored (log1p CP10K; all genes unless var['highly_variable']
            exists) and writes pca.npy, obs.tsv, genes.tsv and COMPLETE.json to --out.
  test      tests arms[--chunk::--chunks] of a prepared folder against all controls with --runs
            permutations; writes results.tsv and COMPLETE.json to --out.

Each permutation draws a uniform subset of n of the n + m cells of an arm and its controls. Each
arm has its own stream, RandomState(seed) with seed = the first four bytes (little-endian) of
sha256('IVP6:57:' + arm), so its p-value does not depend on the chunking. For Replogle
genome-wide the prepare step is exact_pca.py; combine the chunks with sufficient_stat_combine.py.

Example (Replogle essential, 50 PCs, chunk 0 of 4):
    python baselines/etest/sufficient_stat_etest.py prepare \\
        --input replogle_essential_label_input.h5ad \\
        --out etest/replogle_essential_50pc/prepared --n-pcs 50
    python baselines/etest/sufficient_stat_etest.py test \\
        --prepared etest/replogle_essential_50pc/prepared \\
        --out etest/replogle_essential_50pc/test/part0 --chunk 0 --chunks 4 --runs 100000
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd

INVALID = {'', 'nan', 'NaN', 'None', 'unassigned', 'Unassigned', 'multiple', 'Multiple', 'NA'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''): h.update(b)
    return h.hexdigest()


def statistic(x, y):
    # Unbiased estimate of 2 ||population mean difference||^2. May be negative.
    n, m = len(x), len(y)
    sx, sy = x.sum(0), y.sum(0)
    qx, qy = np.square(x).sum(), np.square(y).sum()
    return 2 * ((sx @ sx - qx)/(n*(n-1)) + (sy @ sy-qy)/(m*(m-1)) - 2*(sx @ sy)/(n*m))


def validate(out):
    import anndata as ad
    import scperturb
    from scipy.spatial.distance import cdist
    checks=[]
    for n,m in [(7,11),(40,100),(100,40)]:
        rng=np.random.RandomState(71+n); z=rng.normal(size=(n+m,5))
        labels=np.array(['p']*n+['control']*m)
        a=ad.AnnData(np.zeros((n+m,1)),
                     obs=pd.DataFrame({'perturbation':labels},index=[str(i) for i in range(n+m)]))
        a.obsm['X_pca']=z
        d=cdist(z,z,metric='sqeuclidean')
        np.random.seed(57)
        official=scperturb.etest(a,runs=200,n_jobs=1,verbose=False)
        np.random.seed(57); values=[]; max_error=0.
        for _ in range(200):
            mask=np.random.permutation(labels)=='p'; x,y=z[mask],z[~mask]
            direct=(2*d[np.ix_(mask,~mask)].mean()-d[np.ix_(mask,mask)].sum()/(n*(n-1))
                    -d[np.ix_(~mask,~mask)].sum()/(m*(m-1)))
            fast=statistic(x,y); max_error=max(max_error,abs(fast-direct)); values.append(fast)
        observed=statistic(z[:n],z[n:]); p=max(1,sum(v>=observed for v in values))/200
        assert max_error<1e-10 and abs(observed-official.loc['p','edist'])<1e-10
        assert p==official.loc['p','pvalue'], (p,official)
        checks.append(dict(n=n,m=m,max_abs_error=max_error,p=p))
    Path(out).write_text(json.dumps({'verdict':'PASS','checks':checks,
                                     'package_sha':sha(scperturb.__file__)},indent=2))


def prepare(a):
    import anndata as ad, scanpy as sc
    out=Path(a.out);out.mkdir(exist_ok=False,parents=True); t=time.time()
    data=ad.read_h5ad(a.input); ps=data.obs.perturbation.astype(str)
    keep=((data.obs.cell_type.astype(str)==a.partition) & ~ps.isin(INVALID)
          & ~ps.str.contains(r'\+',na=False))
    data=data[keep].copy(); counts=data.obs.perturbation.astype(str).value_counts()
    data=data[data.obs.perturbation.astype(str).isin(set(counts[counts>=40].index)|{'control'})]\
        .copy()
    assert data.obs_names.is_unique and data.var_names.is_unique
    assert (data.obs.perturbation.astype(str)=='control').sum()>1
    assert np.isfinite(data.X.data if hasattr(data.X,'data') and not isinstance(data.X,np.ndarray)
                       else data.X).all()
    # The input is already log1p(CP10K); nothing is normalised or removed here.
    sc.pp.pca(data,n_comps=a.n_pcs,random_state=0)
    z=np.asarray(data.obsm['X_pca'],dtype=np.float64); assert np.isfinite(z).all()
    np.save(out/'pca.npy',z); data.obs[['cell_type','perturbation']].to_csv(out/'obs.tsv',sep='\t')
    data.var_names.to_series().to_csv(out/'genes.tsv',index=False,header=False)
    arms=sorted(set(data.obs.perturbation.astype(str))-{'control'})
    meta=dict(input=a.input,input_sha256=sha(a.input),n_cells=data.n_obs,n_genes=data.n_vars,
              n_arms=len(arms),arms=arms,
              counts=data.obs.perturbation.astype(str).value_counts().to_dict(),
              pca_sha256=sha(out/'pca.npy'),
              obs_sha256=sha(out/'obs.tsv'),scanpy=sc.__version__,elapsed_seconds=time.time()-t,
              estimand='native total-response mean-shift reference; own targets and neighbours '
                       'included',
              normalization='input already log1p CP10K',pca_seed=0,n_pcs=a.n_pcs)
    (out/'COMPLETE.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta),flush=True)


def run_arm(z, labels, arm, runs):
    mask=np.isin(labels,[arm,'control']); w=z[mask]; lab=labels[mask]; idx=lab==arm
    w=w-w.mean(0); n=int(idx.sum()); m=len(w)-n
    observed=statistic(w[idx],w[~idx]); total=w.sum(0); norms=np.square(w).sum(1)
    totalq=norms.sum()
    seed=int.from_bytes(hashlib.sha256(('IVP6:57:'+arm).encode()).digest()[:4],'little')
    rng=np.random.RandomState(seed); exceed=0; t=time.time()
    # Draw uniform subsets of the original arm size: the same permutation null.
    for _ in range(runs):
        ix=rng.choice(len(w),size=n,replace=False); sx=w[ix].sum(0); sy=total-sx
        qx=norms[ix].sum(); qy=totalq-qx
        value=2*((sx@sx-qx)/(n*(n-1))+(sy@sy-qy)/(m*(m-1))-2*(sx@sy)/(n*m))
        exceed+=value>=observed
    return dict(perturbation=arm,edist=observed,pvalue=max(1,exceed)/runs,exceedances=int(exceed),
                pvalue_plus_one=(exceed+1)/(runs+1),runs=runs,rng_seed=seed,n=n,n_control=m,
                elapsed_seconds=time.time()-t)


def test(a):
    root=Path(a.prepared);meta=json.loads((root/'COMPLETE.json').read_text())
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    assert sha(root/'pca.npy')==meta['pca_sha256'] and sha(root/'obs.tsv')==meta['obs_sha256']
    z=np.load(root/'pca.npy')
    labels=pd.read_csv(root/'obs.tsv',sep='\t',index_col=0).perturbation.astype(str).values
    if a.pilot:
        ordered=sorted(meta['arms'],key=lambda p:(meta['counts'][p],p))
        arms=[ordered[0],ordered[len(ordered)//2],ordered[-1]]
    else: arms=meta['arms'][a.chunk::a.chunks]
    rows=[]
    for arm in arms:
        row=run_arm(z,labels,arm,a.runs);rows.append(row);print(json.dumps(row),flush=True)
        pd.DataFrame(rows).to_csv(out/'progress.tsv',sep='\t',index=False)
    pd.DataFrame(rows).to_csv(out/'results.tsv',sep='\t',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(
        pca_sha256=meta['pca_sha256'],obs_sha256=meta['obs_sha256'],arms=arms,
        runs=a.runs,chunk=a.chunk,chunks=a.chunks,pilot=a.pilot,
        results_sha256=sha(out/'results.tsv')),indent=2))


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['validate','prepare','test'])
    p.add_argument('--out',required=True)
    p.add_argument('--input');p.add_argument('--prepared')
    p.add_argument('--runs',type=int,default=100000)
    p.add_argument('--chunk',type=int,default=0);p.add_argument('--chunks',type=int,default=1)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--partition',default='K562')   # value of obs 'cell_type' to keep
    p.add_argument('--n-pcs',type=int,default=50);a=p.parse_args(argv)
    if a.action=='validate':validate(a.out)
    elif a.action=='prepare':prepare(a)
    else:test(a)


if __name__=='__main__':
    main()
