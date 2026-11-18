"""PCA baseline: 50 principal components of log-normalised expression, all genes, every cell.

Fits scikit-learn's PCA(n_components=50, random_state=42) on X of a model-input file and writes
the 50-dimensional projection of every cell. X must be log1p(counts / cell total x 10,000); the
script checks this on 100 evenly spaced cells against layers['counts']. All genes are used, as a
dense float32 matrix, without gene scaling. scikit-learn chooses its randomized solver for these
data. The PCA is fitted once (seed 42); it is a fixed reference, not a five-seed model.

--cells restricts the fit to the cells listed in a file (one obs name per line); --expect-cells
stops the run unless exactly that many cells are used. --ct-col and --pert-col name obs columns
that must exist; they do not change the fit.

Inputs: --data, an h5ad with log-normalised X and raw counts in layers['counts'].
Outputs, in --out (refused if it exists):
  latent_embeddings.h5ad   the projection (X, 50 columns latent_0..latent_49), obs copied
  pca_model.pkl            the fitted PCA (joblib)
  genes.json               the genes, in order
  pca_report.json          shape, solver, scikit-learn version, explained variance, sha256 of the
                           input and the latent

Example (Frangieh):
  python baselines/pca/run_pca.py --data data/frangieh_model_input.h5ad --out runs/pca/frangieh \\
      --ct-col cell_type --pert-col perturbation --expect-cells 111805
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.decomposition import PCA


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--ct-col', required=True)
    parser.add_argument('--pert-col', required=True)
    parser.add_argument('--cells', default=None,
                        help='optional file: one obs_name per line (the cells to fit on)')
    parser.add_argument('--expect-cells', type=int, required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.time()
    a = ad.read_h5ad(args.data)
    assert a.obs_names.is_unique and a.var_names.is_unique
    assert {args.ct_col, args.pert_col} <= set(a.obs)
    if args.cells:
        keep = [x.strip() for x in open(args.cells) if x.strip()]
        assert len(keep) == len(set(keep))
        assert bool(pd.Index(keep).isin(a.obs_names).all()), 'cohort cells missing from the input'
        a = a[a.obs_names.isin(keep)].copy()
    assert a.n_obs == args.expect_cells, (a.n_obs, args.expect_cells)
    assert 'counts' in a.layers
    ix = np.linspace(0, a.n_obs - 1, min(100, a.n_obs), dtype=int)
    counts = a.layers['counts'][ix]
    counts = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    expected = np.log1p(counts * (10000 / counts.sum(axis=1))[:, None])
    observed = a.X[ix].toarray() if sp.issparse(a.X) else np.asarray(a.X[ix])
    assert np.allclose(observed, expected, atol=2e-5, rtol=2e-5), 'X is not log1p(counts/total*1e4)'
    obs = a.obs.copy()
    genes = a.var_names.tolist()
    X = a.X.toarray().astype(np.float32) if sp.issparse(a.X) else np.asarray(a.X, dtype=np.float32)
    del a, counts, observed, expected
    assert np.isfinite(X).all()
    print(json.dumps({'stage': 'PCA_FIT_START', 'shape': X.shape, 'seed': 42,
                      'sklearn': sklearn.__version__, 'input': args.data,
                      'cells_file': args.cells}), flush=True)
    pca = PCA(n_components=50, random_state=42)
    pca.fit(X)
    Z = pca.transform(X).astype(np.float32)
    assert Z.shape == (len(obs), 50) and np.isfinite(Z).all()
    # Independent reconstruction of the first 32 projected rows checks export.
    assert np.allclose(Z[:32], (X[:32] - pca.mean_) @ pca.components_.T, atol=1e-4, rtol=1e-4)
    assert np.all(Z.std(axis=0) > 0)
    latent = ad.AnnData(X=Z, obs=obs)
    latent.var_names = [f'latent_{i}' for i in range(50)]
    latent.uns['pca'] = dict(seed=42, n_components=50, fit_cells=len(obs),
                                   sklearn=sklearn.__version__, solver=pca._fit_svd_solver,
                                   expression='log1p(counts / cell_total * 10000)',
                                   gene_scaling='none')
    latent.write_h5ad(out / 'latent_embeddings.h5ad')
    joblib.dump(pca, out / 'pca_model.pkl')
    (out / 'genes.json').write_text(json.dumps(genes))
    report = {'input_sha256': digest(args.data),
              'latent_sha256': digest(out / 'latent_embeddings.h5ad'),
              'shape': list(Z.shape), 'fit_cells': len(obs), 'n_genes': len(genes),
              'seed': 42, 'replicate_type': 'fixed_reference_not_training_seed',
              'solver': pca._fit_svd_solver, 'sklearn': sklearn.__version__,
              'explained_variance_ratio_sum': float(pca.explained_variance_ratio_.sum()),
              'elapsed_seconds': time.time() - t0, 'finite': True, 'cells_file': args.cells,
              'recipe': 'PCA baseline; all cells of the input, all genes; latent only '
                        '(no reconstruction export)'}
    (out / 'pca_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('PCA_COMPLETE ' + json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
