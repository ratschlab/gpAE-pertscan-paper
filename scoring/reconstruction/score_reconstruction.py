"""Reconstruction metrics of one decoded fit (Fig. 6c, Supplementary Tables 12 and 13).

Reads a decode folder written by reconstruct_subset.py (original.h5ad, reconstructed.h5ad and
COMPLETE.json, the same cells and genes in the same order) and computes, between the original
(log1p CP10K) and the reconstructed expression:
- W1: the per-gene 1-D Wasserstein distance (wasserstein_per_gene.npy), its mean and median;
- the per-cell Pearson r over the genes a cell expresses, averaged over cells;
- ICC(A,1) and ICC(3,1) of the per-cell means;
- the Mantel r of the cell-cell correlation matrices (2,000 cells, seed 42);
- the kNN Jaccard of the 20-nearest-neighbour sets;
- the population energy distance (recon_energy.py, paired, chunks of 512 cells).

The inputs are checked against the sha256 sums of COMPLETE.json, and the energy routine against
two fixtures (its value on 13 random cells equals a direct cdist computation; E(X, X) = 0).
Writes <out>/COMPLETE.json (the metrics) and <out>/wasserstein_per_gene.npy; refuses an existing
<out>.

Example:
  python -m scoring.reconstruction.score_reconstruction --input decode/shi__gpae_nb__s42 \\
      --out scores/shi__gpae_nb__s42
"""
import argparse, json, hashlib, time
from pathlib import Path
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

def main(a):
    import anndata as ad
    from scipy.spatial.distance import cdist
    import scoring.evaluate as ev
    from scoring.reconstruction.recon_energy import energy_distance_population
    root=Path(a.input);meta=json.loads((root/'COMPLETE.json').read_text())
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False);t=time.time()
    for name,key in [('original.h5ad','original_sha256'),
                     ('reconstructed.h5ad','reconstruction_sha256')]:
        assert sha(root/name)==meta[key]
    real=ad.read_h5ad(root/'original.h5ad');recon=ad.read_h5ad(root/'reconstructed.h5ad')
    assert real.obs_names.is_unique and real.var_names.is_unique
    assert real.obs_names.equals(recon.obs_names) and real.var_names.equals(recon.var_names)
    x=real.X.toarray() if hasattr(real.X,'toarray') else real.X;y=np.asarray(recon.X)
    assert np.isfinite(x).all() and np.isfinite(y).all() and x.shape==y.shape
    # Analytic identity and direct-distance fixtures validate the energy routine.
    rng=np.random.default_rng(33)
    u=rng.normal(size=(13,7)).astype('float32');v=rng.normal(size=(13,7)).astype('float32')
    def direct(u,v):
        d=cdist(u,v)
        return (2*(d.sum()-np.trace(d))-cdist(u,u).sum()-cdist(v,v).sum())/(len(u)*(len(u)-1))
    assert abs(energy_distance_population(u,v,chunk_size=5,paired=True)-direct(u,v))<1e-5
    assert abs(energy_distance_population(u,u,chunk_size=5,paired=True))<1e-5
    w=ev.compute_1d_wasserstein_per_gene(x,y);assert np.isfinite(w).all()
    np.save(out/'wasserstein_per_gene.npy',w)
    result=dict(method=meta['run']['method'],dataset=meta['run']['dataset'],
        seed=meta['run']['seed'],
        readout=meta['readout'],scope=meta['scope'],n_cells=len(x),n_genes=x.shape[1],
        cells_sha256=meta['cells_sha256'],genes_sha256=meta['genes_sha256'],
        wasserstein_all=float(w.mean()),wasserstein_median=float(np.median(w)),
        mean_pearson_nonzero_genes=float(ev.mean_pearson_per_cell_posthoc(x,y)),
        icc_a1=float(ev.icc_A1(x,y)),icc_31=float(ev.icc_31(x,y)),
        input_completion_sha256=sha(root/'COMPLETE.json'),
        interpretation='W1/energy assess marginal distribution fidelity; Pearson/ICC/Mantel/kNN '
                       'are descriptive paired/geometry metrics on this readout. No '
                       'uncertainty-calibration or held-out claim.')
    # The cell ordering is fixed (the decoder's order).
    np.random.seed(20261019)
    result['mantel_r']=float(ev.mantel_r(x,y,subsample=min(2000,len(x))))
    np.random.seed(20261019)
    result['knn_jaccard']=float(ev.knn_jaccard(x,y,k=20,max_cells=min(10000,len(x))))
    print(json.dumps(result),flush=True)
    result['energy_distance']=float(energy_distance_population(x,y,chunk_size=512,
                                                                paired=True))
    for key in ['wasserstein_all','wasserstein_median','mean_pearson_nonzero_genes','icc_a1',
                'icc_31','mantel_r','knn_jaccard','energy_distance']:
        assert np.isfinite(result[key]),key
    result.update(elapsed_seconds=time.time()-t,status='COMPLETE')
    (out/'COMPLETE.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Reconstruction metrics of one decoded fit.')
    p.add_argument('--input',required=True,help='decode folder of reconstruct_subset.py')
    p.add_argument('--out',required=True,
                   help='new folder for COMPLETE.json and the per-gene W1')
    main(p.parse_args())
