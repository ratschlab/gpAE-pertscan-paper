"""Per-group Wilcoxon rank-sum (Mann-Whitney U) tests against a fixed control pool, in ONE streamed
pass over X.

Why streamed: the Replogle genome-wide label input is 1,944,563 cells x 8,235 genes, dense float32
(64 GB). Holding it is not needed: every perturbation is tested against the same 1,000 control
cells, so the perturbation's Mann-Whitney U for gene g is

    U[k, g] = sum over the perturbation's cells i of
              ( #controls < x_ig  +  0.5 * #controls == x_ig ),

which needs only the sorted control values of gene g (1,000 numbers) and one look-up per cell. U
equals the rank sum of the perturbation in (perturbation U controls) with average ranks, minus
n1 (n1 + 1) / 2. The z score below is therefore the one of
scanpy.tl.rank_genes_groups(method="wilcoxon", reference="control", tie_correct=False), the routine
of gene_tests.py behind the other datasets' DEG counts, and the p value is 2 * norm.sf(|z|) as
there.

Per (group, gene) the pass also accumulates, in float64:
    S1 = sum x,  S2 = sum x^2 (x widened to float64 first),
    S2F = sum of float32 x*x widened to float64 (pertscan's grouped_mean_std_fast convention),
    E = sum expm1(x) (CP10K scale),  NZ = #(x > 0) (int64).
These are the sufficient statistics for the Welch t, pertscan's moderated-t feature selection and
L2, and fold changes. Group 'control' is one of the groups.

A library: streaming_deg_counts.py runs it.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def md5_file(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------- input


def read_obs_var(path):
    """obs and var of an h5ad without touching X (anndata backed mode)."""
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    obs = a.obs.copy()
    var = a.var.copy()
    shape = a.shape
    a.file.close()
    return obs, var, shape


class Matrix:
    """Row-block reader for X stored dense (h5py Dataset) or as CSR (anndata csr_matrix group)."""

    def __init__(self, path):
        # a large chunk cache: the CSR file's gzip chunks are 1M elements (4 MB), larger than
        # h5py's 1 MB default
        self.f = h5py.File(path, "r", rdcc_nbytes=512 * 1024 ** 2, rdcc_nslots=100003)
        X = self.f["X"]
        if isinstance(X, h5py.Dataset):
            self.kind = "dense"
            self.X = X
            self.shape = tuple(X.shape)
            self.dtype = X.dtype
        else:
            enc = X.attrs.get("encoding-type")
            enc = enc.decode() if isinstance(enc, bytes) else enc
            if enc != "csr_matrix":
                raise ValueError(f"X encoding {enc} not supported")
            self.kind = "csr"
            self.data, self.indices = X["data"], X["indices"]
            self.indptr = X["indptr"][:].astype(np.int64)
            self.shape = tuple(int(v) for v in X.attrs["shape"])
            self.dtype = self.data.dtype

    def block(self, b0, b1):
        if self.kind == "dense":
            return np.asarray(self.X[b0:b1])
        s0, s1 = int(self.indptr[b0]), int(self.indptr[b1])
        M = sp.csr_matrix((self.data[s0:s1], self.indices[s0:s1], self.indptr[b0:b1 + 1] - s0),
                          shape=(b1 - b0, self.shape[1]))
        return M.toarray()

    def rows(self, idx):
        idx = np.asarray(idx, dtype=np.int64)
        assert np.all(np.diff(idx) > 0), "row indices must be strictly increasing"
        if self.kind == "dense":
            return np.asarray(self.X[idx])
        out = np.zeros((len(idx), self.shape[1]), dtype=self.dtype)
        for r, i in enumerate(idx):
            s0, s1 = int(self.indptr[i]), int(self.indptr[i + 1])
            out[r, self.indices[s0:s1]] = self.data[s0:s1]
        return out

    def close(self):
        self.f.close()


# ---------------------------------------------------------------------------------------- pass


def stream_accumulate(path, codes, n_groups, ctrl_code, block_rows=16384, threads=8,
                      max_rows=None):
    """One pass over X. codes: int array (n_cells,), group code per cell, -1 = ignore.

    Returns dict of accumulators (n_groups x n_genes) and the sorted control matrix
    (n_genes x n_ctrl, float32).
    """
    M = Matrix(path)
    n_cells, n_genes = M.shape
    assert len(codes) == n_cells, (len(codes), n_cells)
    if M.dtype != np.float32:
        log(f"WARNING: X dtype {M.dtype}; values are cast to float32 for the rank comparisons")
    ctrl_idx = np.flatnonzero(codes == ctrl_code)
    log(f"reading {len(ctrl_idx)} control rows ({M.kind})")
    C = M.rows(ctrl_idx).astype(np.float32, copy=False)
    ctrl_sorted = np.ascontiguousarray(np.sort(C.T, axis=1))           # (G, n_ctrl)
    n_ctrl = ctrl_sorted.shape[1]
    zero_ctrl = np.array([np.searchsorted(ctrl_sorted[g], np.float32(0), side="right")
                          for g in range(n_genes)])
    if (ctrl_sorted < 0).any():
        raise ValueError("negative values in X: the zero-tie shortcut assumes X >= 0")
    acc = {k: np.zeros((n_groups, n_genes), dtype=np.float64)
           for k in ("U", "S1", "S2", "S2F", "E")}
    acc["NZ"] = np.zeros((n_groups, n_genes), dtype=np.int64)
    counts = np.bincount(codes[codes >= 0], minlength=n_groups).astype(np.int64)
    chunks = np.array_split(np.arange(n_genes), max(1, threads * 4))
    stop = n_cells if max_rows is None else min(n_cells, max_rows)
    t_read = t_rank = t_red = 0.0
    seen = 0
    with ThreadPoolExecutor(threads) as ex:
        for b0 in range(0, stop, block_rows):
            b1 = min(b0 + block_rows, stop)
            t = time.time()
            Xb = M.block(b0, b1).astype(np.float32, copy=False)
            cb = codes[b0:b1]
            t_read += time.time() - t
            t = time.time()
            keep = cb >= 0
            order = np.flatnonzero(keep)[np.argsort(cb[keep], kind="stable")]
            cs = cb[order]
            seen += len(cs)
            XT = np.ascontiguousarray(Xb[order].T)                     # (G, B'), sorted by group
            del Xb
            B = XT.shape[1]
            Cmat = np.empty((n_genes, B), dtype=np.float64)

            def work(gs):
                for g in gs:
                    col = XT[g]
                    lo = np.searchsorted(ctrl_sorted[g], col, side="left")
                    hi = np.searchsorted(ctrl_sorted[g], col, side="right")
                    Cmat[g] = lo + 0.5 * (hi - lo)

            list(ex.map(work, chunks))
            t_rank += time.time() - t
            t = time.time()
            starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            grp = cs[starts]
            acc["U"][grp] += np.add.reduceat(Cmat, starts, axis=1).T
            del Cmat
            acc["S1"][grp] += np.add.reduceat(XT, starts, axis=1, dtype=np.float64).T
            X64 = XT.astype(np.float64)
            acc["S2"][grp] += np.add.reduceat(X64 * X64, starts, axis=1).T
            acc["E"][grp] += np.add.reduceat(np.expm1(X64), starts, axis=1).T
            del X64
            acc["S2F"][grp] += np.add.reduceat((XT * XT).astype(np.float64), starts, axis=1).T
            acc["NZ"][grp] += np.add.reduceat((XT > 0).astype(np.int64), starts, axis=1).T
            del XT
            t_red += time.time() - t
            if (b0 // block_rows) % 10 == 0 or b1 == stop:
                log(f"  rows {b1:,}/{stop:,}  read {t_read:.0f}s rank {t_rank:.0f}s "
                    f"reduce {t_red:.0f}s")
    M.close()
    if max_rows is None:
        assert seen == int((codes >= 0).sum())
    else:
        counts = np.bincount(codes[:stop][codes[:stop] >= 0], minlength=n_groups).astype(np.int64)
    return acc, counts, ctrl_sorted, zero_ctrl, dict(read_s=t_read, rank_s=t_rank,
                                                     reduce_s=t_red, n_ctrl=int(n_ctrl),
                                                     kind=M.kind)


def control_nonzero_ties(ctrl_sorted):
    """Per gene: sum over tie groups of NONZERO control values of (t^3 - t) (exact,
    control-internal only)."""
    out = np.zeros(ctrl_sorted.shape[0])
    for g in range(ctrl_sorted.shape[0]):
        v = ctrl_sorted[g]
        v = v[v > 0]
        if len(v) < 2:
            continue
        _, cnt = np.unique(v, return_counts=True)
        cnt = cnt[cnt > 1].astype(np.float64)
        out[g] = float(np.sum(cnt ** 3 - cnt))
    return out


# ------------------------------------------------------------------------------- statistics


def wilcoxon_z(U, n1, n2):
    """scanpy's z (tie_correct=False): (R1 - n1 (n1+n2+1)/2) / sqrt(n1 n2 (n1+n2+1)/12), with
    R1 = U + n1(n1+1)/2.

    Computed through R1 exactly as scanpy does, so the float64 result is the same bit pattern."""
    n1 = int(n1)
    n2 = int(n2)
    R1 = U + n1 * (n1 + 1) / 2.0
    std_dev = np.sqrt(1 * n1 * n2 * (n1 + n2 + 1) / 12.0)
    z = (R1 - (n1 * ((n1 + n2 + 1) / 2.0))) / std_dev
    z = np.where(np.isnan(z), 0.0, z)
    return z


def wilcoxon_z_tiecorrected(U, n1, n2, nz_arm, zero_ctrl, ctrl_nz_ties):
    """Tie-corrected z with the ZERO tie group exact and the control-internal nonzero ties exact;
    nonzero ties that involve the perturbation's cells are ignored (rare for log1p CP10K; they
    would shrink the variance very slightly)."""
    N = float(n1 + n2)
    t0 = (n1 - nz_arm).astype(np.float64) + zero_ctrl.astype(np.float64)
    ties = t0 ** 3 - t0 + ctrl_nz_ties
    var = n1 * n2 / 12.0 * (N + 1.0 - ties / (N * (N - 1.0)))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(var > 0, (U - n1 * n2 / 2.0) / np.sqrt(np.maximum(var, 0)), 0.0)
    return z


def two_sided_p(z):
    return 2 * stats.distributions.norm.sf(np.abs(z))


def bh_statsmodels(p):
    """Benjamini-Hochberg exactly as statsmodels.multipletests(method='fdr_bh') (scanpy's
    corr_method)."""
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(p, dtype=np.float64).copy()
    p[np.isnan(p)] = 1
    return multipletests(p, alpha=0.05, method="fdr_bh")[1]


def bh_rows(P):
    """Row-wise BH with statsmodels' arithmetic (p_sorted / (rank/m), reverse cumulative min,
    clip at 1)."""
    P = np.asarray(P, dtype=np.float64)
    m = P.shape[1]
    o = np.argsort(P, axis=1)
    Ps = np.take_along_axis(P, o, axis=1)
    ecdf = np.arange(1, m + 1) / float(m)
    Q = np.minimum.accumulate((Ps / ecdf)[:, ::-1], axis=1)[:, ::-1]
    Q[Q > 1] = 1
    out = np.empty_like(Q)
    np.put_along_axis(out, o, Q, axis=1)
    return out


def welch_from_sums(S1, S2, n1, C1, C2, n0):
    """Welch t / df / two-sided p from sums (the formula of the CRISPRi neighbour rule)."""
    with np.errstate(all="ignore"):
        m1, m0 = S1 / n1, C1 / n0
        v1 = np.maximum(S2 - S1 * S1 / n1, 0.0) / (n1 - 1)
        v0 = np.maximum(C2 - C1 * C1 / n0, 0.0) / (n0 - 1)
        a1, a0 = v1 / n1, v0 / n0
        se2 = a1 + a0
        t = np.where(se2 > 0, (m1 - m0) / np.sqrt(se2), np.nan)
        df = np.where(se2 > 0, se2 * se2 / (a1 * a1 / (n1 - 1) + a0 * a0 / (n0 - 1)), np.nan)
        p = np.where(np.isfinite(t), 2.0 * stats.t.sf(np.abs(t), df), np.nan)
    return t, df, p, m1, m0


def pertscan_moments(S1, S2F, counts):
    """mean and ddof-1 std per group exactly as pertscan.stats.grouped_mean_std_fast."""
    denom = counts[:, None].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S1 / denom
        var = (S2F - (S1 * S1) / denom) / (denom - 1.0)
    var = np.clip(var, 0.0, None)
    return mean, np.sqrt(var)


# ---------------------------------------------------------------------------------------- outputs


def save_accumulators(out_dir, acc, counts, labels, genes, ctrl_sorted, zero_ctrl):
    out_dir = Path(out_dir)
    for k, v in acc.items():
        np.save(out_dir / f"acc_{k}.npy", v)
    np.save(out_dir / "ctrl_sorted.npy", ctrl_sorted)
    np.save(out_dir / "zero_ctrl.npy", zero_ctrl)
    pd.DataFrame({"group": labels, "n_cells": counts}).to_csv(out_dir / "groups.tsv", sep="\t",
                                                              index_label="code")
    genes.to_csv(out_dir / "genes.tsv", sep="\t", index_label="position")


def load_accumulators(out_dir, mmap=True):
    out_dir = Path(out_dir)
    acc = {}
    for k in ("U", "S1", "S2", "S2F", "E", "NZ"):
        acc[k] = np.load(out_dir / f"acc_{k}.npy", mmap_mode="r" if mmap else None)
    groups = pd.read_csv(out_dir / "groups.tsv", sep="\t", index_col="code", keep_default_na=False)
    genes = pd.read_csv(out_dir / "genes.tsv", sep="\t", index_col="position",
                        keep_default_na=False)
    ctrl_sorted = np.load(out_dir / "ctrl_sorted.npy")
    zero_ctrl = np.load(out_dir / "zero_ctrl.npy")
    return acc, groups, genes, ctrl_sorted, zero_ctrl


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def versions():
    import scipy
    import h5py as _h5
    v = {"numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
         "h5py": _h5.__version__}
    try:
        import statsmodels
        v["statsmodels"] = statsmodels.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import anndata
        v["anndata"] = anndata.__version__
    except Exception:  # noqa: BLE001
        pass
    return v


def new_out_dir(base, name):
    """A NEW directory base/name_<timestamp>; refuses to reuse one."""
    p = Path(base) / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    p.mkdir(parents=True, exist_ok=False)
    return p


def script_md5s(paths):
    return {str(p): md5_file(p) for p in paths if os.path.exists(p)}
