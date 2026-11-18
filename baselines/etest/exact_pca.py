"""Exact float64 PCA of the cells the E-test keeps, as a prepared folder for the test step.

Replaces `sufficient_stat_etest.py prepare` for large inputs (Replogle genome-wide and the external
screens of Supplementary Table 3): instead of running sc.pp.pca on the whole matrix in memory, it
streams the matrix twice, and its memory grows with genes squared, not with cells.

  cells   the filter of `sufficient_stat_etest.py prepare` (--partition, --min-cells, controls)
  genes   all of them; X as stored (log1p CP10K), centred, not scaled
  pass 1  float64 sum and Gram matrix (sum of x x^T) of the kept cells, in row blocks
  eigen   the top --n-comps eigenvectors V of the centred Gram matrix (scipy.linalg.eigh), each
          signed so that its largest-|loading| entry is positive
  pass 2  the embedding z = (x - mean) @ V in float64, cells in file order

The E-statistic uses only squared Euclidean distances, which a rotation or sign flip within the
subspace leaves unchanged, so for the test this embedding differs from scanpy's PCA of the same
cells only by the float32 rounding of scanpy's solver. The eigendecomposition and the embedding
are checked; with --expect-md5 or --expect-sha256 an input hash mismatch stops the script.

Outputs in --out: pca.npy, obs.tsv, genes.tsv, loadings.npy, mean.npy, eigenvalues.npy and
COMPLETE.json (with the keys the test step reads: arms, counts, pca_sha256, obs_sha256).

Example (Replogle genome-wide):
    python baselines/etest/exact_pca.py --input replogle_genome_wide_label_input.h5ad \\
        --out etest/replogle_genome_wide_50pc/prepared --partition K562 --min-cells 40 \\
        --n-comps 50 --block-rows 8192
"""
import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

INVALID = {'', 'nan', 'NaN', 'None', 'unassigned', 'Unassigned', 'multiple', 'Multiple', 'NA'}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def sha(p, kind='sha256'):
    h = hashlib.new(kind)
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def hash_worker(path, out):
    """md5 and sha256 of the input in one sequential read (hashlib releases the GIL)."""
    try:
        m, s = hashlib.md5(), hashlib.sha256()
        t = time.time()
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(16 << 20), b''):
                m.update(b)
                s.update(b)
        out.update(md5=m.hexdigest(), sha256=s.hexdigest(), seconds=time.time() - t)
    except BaseException as e:  # noqa: BLE001
        out['error'] = repr(e)


class Matrix:
    """Row-block reader for an h5ad X stored dense (h5py Dataset) or as CSR."""

    def __init__(self, path):
        self.f = h5py.File(path, 'r', rdcc_nbytes=512 * 1024 ** 2, rdcc_nslots=100003)
        X = self.f['X']
        if isinstance(X, h5py.Dataset):
            self.kind, self.X, self.shape, self.dtype = 'dense', X, tuple(X.shape), X.dtype
        else:
            enc = X.attrs.get('encoding-type')
            enc = enc.decode() if isinstance(enc, bytes) else enc
            if enc != 'csr_matrix':
                raise ValueError(f'X encoding {enc} not supported')
            self.kind = 'csr'
            self.data, self.indices = X['data'], X['indices']
            self.indptr = X['indptr'][:].astype(np.int64)
            self.shape = tuple(int(v) for v in X.attrs['shape'])
            self.dtype = self.data.dtype

    def block(self, b0, b1):
        if self.kind == 'dense':
            return np.asarray(self.X[b0:b1])
        import scipy.sparse as sp
        s0, s1 = int(self.indptr[b0]), int(self.indptr[b1])
        M = sp.csr_matrix((self.data[s0:s1], self.indices[s0:s1], self.indptr[b0:b1 + 1] - s0),
                          shape=(b1 - b0, self.shape[1]))
        return M.toarray()

    def close(self):
        self.f.close()


def iter_blocks(path, keep, block_rows):
    """Yield (k0, x) for consecutive row blocks restricted to kept rows; k0 is the index of the
    block's first kept row. A reader thread prefetches up to two blocks."""
    q = queue.Queue(maxsize=2)

    def producer():
        try:
            M = Matrix(path)
            assert M.shape[0] == len(keep), (M.shape, len(keep))
            k0 = 0
            for b0 in range(0, len(keep), block_rows):
                b1 = min(b0 + block_rows, len(keep))
                m = keep[b0:b1]
                if not m.any():
                    continue
                x = M.block(b0, b1)
                if not m.all():
                    x = x[m]
                q.put((k0, x))
                k0 += len(x)
            M.close()
            q.put(None)
        except BaseException as e:  # noqa: BLE001
            q.put(e)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    th.join()


def versions():
    import scipy
    import anndata
    v = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
             pandas=pd.__version__, h5py=h5py.__version__, anndata=anndata.__version__)
    try:
        from threadpoolctl import threadpool_info
        v['blas'] = [{k: d.get(k) for k in ('internal_api', 'version', 'num_threads',
                                             'threading_layer')}
                     for d in threadpool_info()]
    except Exception:  # noqa: BLE001
        pass
    return v


def run(a):
    import anndata as ad
    from scipy.linalg import eigh
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    hth = threading.Thread(target=hash_worker, args=(a.input, hashes), daemon=True)
    hth.start()

    # ---- cells: the filter of `sufficient_stat_etest.py prepare`, on backed obs
    data = ad.read_h5ad(a.input, backed='r')
    obs_all, var = data.obs.copy(), data.var.copy()
    n_file, g = data.shape
    data.file.close()
    assert obs_all.index.is_unique and var.index.is_unique
    ps = obs_all.perturbation.astype(str)
    keep = ((obs_all.cell_type.astype(str) == a.partition) & ~ps.isin(INVALID)
            & ~ps.str.contains(r'\+', na=False))
    counts = ps[keep].value_counts()
    keep = keep & ps.isin(set(counts[counts >= a.min_cells].index) | {'control'})
    keep = keep.to_numpy()
    obs = obs_all.loc[keep]
    assert (obs.perturbation.astype(str) == 'control').sum() > 1
    counts = obs.perturbation.astype(str).value_counts()
    arms = sorted(set(obs.perturbation.astype(str)) - {'control'})
    n = int(keep.sum())
    hv = 'highly_variable' in var.columns
    log(f"{a.input}: {n_file:,} cells x {g:,} genes; kept {n:,} cells, {len(arms):,} arms + "
        f"{int(counts['control']):,} controls; var columns {list(var.columns)}; "
        f"highly_variable present: {hv}")

    # ---- pass 1: float64 total and Gram over the kept cells
    total = np.zeros(g, dtype=np.float64)
    gram = np.zeros((g, g), dtype=np.float64)
    xmin, xmax, seen = np.inf, -np.inf, 0
    t1 = time.time()
    for k0, x in iter_blocks(a.input, keep, a.block_rows):
        assert np.isfinite(x).all()
        xmin, xmax = min(xmin, float(x.min())), max(xmax, float(x.max()))
        y = x.astype(np.float64)
        total += y.sum(0)
        gram += y.T @ y
        seen += len(y)
        if (k0 // a.block_rows) % 25 == 0:
            log(f"  pass 1: {seen:,}/{n:,} cells ({time.time() - t1:.0f}s)")
    assert seen == n, (seen, n)
    pass1_s = time.time() - t1
    log(f"pass 1 done in {pass1_s:.0f}s; X range [{xmin}, {xmax}]")

    # ---- exact eigendecomposition of the centred covariance (sum of squares; scale irrelevant)
    mean = total / n
    cov = gram - np.outer(total, total) / n
    cov = (cov + cov.T) * 0.5
    del gram
    trace = float(np.trace(cov))
    k = a.n_comps
    t2 = time.time()
    vals, vecs = eigh(cov, subset_by_index=[g - k - 1, g - 1], driver='evr', check_finite=True)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    eig_s = time.time() - t2
    V = np.ascontiguousarray(vecs[:, :k])
    flip = np.sign(V[np.abs(V).argmax(0), np.arange(k)])  # sign: largest-|loading| entry positive
    V = V * flip
    resid = float(np.linalg.norm(cov @ V - V * vals[:k]) / np.linalg.norm(vals[:k]))
    orth = float(np.linalg.norm(V.T @ V - np.eye(k)))
    gap = float((vals[k - 1] - vals[k]) / vals[k - 1])
    log(f"eigh {eig_s:.0f}s: lambda_1 {vals[0]:.6g}, lambda_{k} {vals[k - 1]:.6g}, "
        f"lambda_{k + 1} {vals[k]:.6g} "
        f"(relative gap {gap:.4g}); residual {resid:.3g}; orthogonality {orth:.3g}; "
        f"explained {vals[:k].sum() / trace:.4f} of trace {trace:.6g}")
    assert resid < 1e-10 and orth < 1e-10 and vals[k - 1] > vals[k] > 0, \
        (resid, orth, vals[k - 1], vals[k])
    del cov

    # ---- pass 2: embedding (x - mean) @ V in float64, cells in file order
    z = np.empty((n, k), dtype=np.float64)
    t3 = time.time()
    seen = 0
    for k0, x in iter_blocks(a.input, keep, a.block_rows):
        z[k0:k0 + len(x)] = (x.astype(np.float64) - mean) @ V
        seen += len(x)
    assert seen == n
    pass2_s = time.time() - t3
    assert np.isfinite(z).all()
    # consistency of the two passes: column sums of squares = eigenvalues, column means ~ 0
    ss = np.square(z).sum(0)
    ss_rel = float(np.max(np.abs(ss - vals[:k]) / vals[:k]))
    mean_rel = float(np.max(np.abs(z.mean(0)) / np.sqrt(vals[:k] / n)))
    log(f"pass 2 done in {pass2_s:.0f}s; max |sum z_k^2 - lambda_k|/lambda_k {ss_rel:.3g}; "
        f"max |mean z_k|/sd {mean_rel:.3g}")
    assert ss_rel < 1e-8 and mean_rel < 1e-8, (ss_rel, mean_rel)

    # ---- the prepared folder read by `sufficient_stat_etest.py test`
    np.save(out / 'pca.npy', z)
    obs[['cell_type', 'perturbation']].to_csv(out / 'obs.tsv', sep='\t')
    var.index.to_series().to_csv(out / 'genes.tsv', index=False, header=False)
    np.save(out / 'loadings.npy', V)
    np.save(out / 'mean.npy', mean)
    np.save(out / 'eigenvalues.npy', vals)
    hth.join()
    if 'error' in hashes:
        raise SystemExit(f"input hashing failed: {hashes['error']}")
    log(f"input md5 {hashes['md5']} sha256 {hashes['sha256']} ({hashes['seconds']:.0f}s)")
    if a.expect_md5 and hashes['md5'] != a.expect_md5:
        raise SystemExit(f"INPUT MD5 MISMATCH {hashes['md5']} != {a.expect_md5}")
    if a.expect_sha256 and hashes['sha256'] != a.expect_sha256:
        raise SystemExit(f"INPUT SHA256 MISMATCH {hashes['sha256']} != {a.expect_sha256}")
    me = Path(__file__).resolve()
    meta = dict(
        # the keys of `sufficient_stat_etest.py prepare` (its test step reads pca_sha256,
        # obs_sha256, arms and counts)
        input=a.input, input_sha256=hashes['sha256'], n_cells=n, n_genes=g, n_arms=len(arms),
        arms=arms,
        counts={str(kk): int(vv) for kk, vv in counts.items()}, pca_sha256=sha(out / 'pca.npy'),
        obs_sha256=sha(out / 'obs.tsv'),
        scanpy='not used (exact float64 Gram + LAPACK eigh replaces sc.pp.pca)',
        elapsed_seconds=time.time() - T0,
        estimand='native total-response mean-shift reference; own targets and neighbours included',
        normalization='input already log1p CP10K', pca_seed=None,
        # additions
        input_md5=hashes['md5'], input_hash_seconds=hashes['seconds'], n_cells_file=int(n_file),
        partition=a.partition, min_cells=a.min_cells, var_columns=list(var.columns),
        highly_variable_present=hv,
        genes_used='all var (no mask)', x_min=xmin, x_max=xmax,
        pca_method='exact: float64 Gram streamed over row blocks, C = Gram - n mean mean^T, '
                   'scipy.linalg.eigh(subset_by_index, driver=evr); embedding (x - mean) @ V in '
                   'float64; sign: largest-|loading| entry of each component positive',
        n_comps=k, eigenvalues=vals.tolist(), trace=trace,
        explained_variance_ratio=(vals[:k] / trace).tolist(),
        eig_residual=resid, eig_orthogonality=orth, relative_gap_k=gap,
        sumsq_vs_eigenvalue_max_rel=ss_rel,
        z_mean_over_sd_max=mean_rel, loadings_sha256=sha(out / 'loadings.npy'),
        mean_sha256=sha(out / 'mean.npy'),
        genes_sha256=sha(out / 'genes.tsv'), block_rows=a.block_rows,
        threads=os.environ.get('OMP_NUM_THREADS'),
        seconds=dict(pass1=pass1_s, eigh=eig_s, pass2=pass2_s), versions=versions(),
        source=str(me),
        host=os.uname().nodename,
        finished=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    (out / 'COMPLETE.json').write_text(json.dumps(meta, indent=2))
    log(f"wrote {out}/COMPLETE.json; pca_sha256 {meta['pca_sha256']}; "
        f"obs_sha256 {meta['obs_sha256']}")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--partition', default='K562')
    p.add_argument('--min-cells', type=int, default=40)
    p.add_argument('--n-comps', type=int, default=50)
    p.add_argument('--block-rows', type=int, default=8192)
    p.add_argument('--expect-md5')
    p.add_argument('--expect-sha256')
    run(p.parse_args(argv))


if __name__ == '__main__':
    main()
