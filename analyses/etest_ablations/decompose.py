"""The E-test and the shared-space ablation of pertscan on Santinha, one component at a time
(Supplementary Table 1): the arrays of the factorial decomposition.

Why does pertscan in a shared 100-PC space call 7 of the 12 validated pairs while the E-test at 100
PCs calls 3, when both measure distances between a perturbation and its controls? Everything is
computed on identical cells, per cell type, for both bases:
  ps  the ablation's basis: exact eigh of the cell type's gene covariance (all genes, centred, not
      scaled), top 100 (shared_space_core.covariance_eigh)
  et  the E-test runner's basis: sc.pp.pca(adata, n_comps=100) with scanpy's defaults on the
  runner's
      own cell filter (the logic of baselines/etest/reference_etest.py, copied below)
Statistics per perturbation (against the cell type's controls):
  l2      ||mean(perturbation) - mean(control)||                   (the ablation's l2)
  edist   scPerturb E-distance, sqeuclidean, sample-corrected
  energy  dcor V-statistic energy distance, Euclidean               (shared_space_core.energy_v)
Nulls:
  n1  per-perturbation permutation of the perturbation and control labels (the E-test's), --r1
      draws per perturbation
  n2  the ablation's whole-cell-type label shuffle (shared_space.original_label_draws, the draws of
      the published Santinha run; rep 1 = observed), --r2 - 1 null draws
Calibration (p + BH, z + SAM), scoring and AP / AUROC: decomposition_tables.py, on the saved arrays.
Calibration check: pseudo-perturbations of control cells (75 / 150 / 300 cells) against the
remaining controls.

    python -m analyses.etest_ablations.decompose --h5ad SantinhaPlatt2023_strict.h5ad --out decomp
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from analyses.etest_ablations.shared_space import (CellType, load_santinha_original,
                                                   original_label_draws)
from analyses.etest_ablations.shared_space_core import _mean_pairwise, covariance_eigh, energy_v

CT_COL, PERT_COL, CTRL = "cell_types_broad", "perturbation", "control"
CTS = ("Interneurons", "Deep_layer_neurons", "Supp_layer_neurons")
INVALID = {"", "nan", "NaN", "None", "unassigned", "Unassigned", "multiple", "Multiple", "NA"}
K = 100
STATS = ("l2", "edist", "energy")
PSEUDO_SIZES = (75, 150, 300)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- statistics

def stats_sets(A, C, dcc=None):
    """(l2, edist, energy) for arm rows A vs control rows C (float64 arrays)."""
    na, nc = A.shape[0], C.shape[0]
    ma, mc = A.mean(0), C.mean(0)
    d2 = float(((ma - mc) ** 2).sum())
    tra = float(((A - ma) ** 2).sum()) / (na - 1)
    trc = float(((C - mc) ** 2).sum()) / (nc - 1)
    return np.sqrt(d2), 2.0 * (d2 - tra / na - trc / nc), energy_v(A, C, dcc)


def pairwise_euclid(Z):
    sq = np.einsum("ij,ij->i", Z, Z)
    D2 = sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T)
    np.fill_diagonal(D2, 0.0)
    np.maximum(D2, 0.0, out=D2)
    return np.sqrt(D2)


def perm_null(Zu, na, R, rng, chunk=500):
    """Null of (l2, edist, energy) when na of the rows of Zu are relabelled 'arm', the rest
    'control'.

    Zu: (N, d) float64, the union of arm and control cells. Returns (3, R) float64.
    """
    N = Zu.shape[0]
    nc = N - na
    q = np.einsum("ij,ij->i", Zu, Zu)
    S, Q = Zu.sum(0), q.sum()
    D = pairwise_euclid(Zu)
    rsum = D.sum(1)
    T = rsum.sum()
    out = np.empty((3, R))
    for s in range(0, R, chunk):
        m = min(chunk, R - s)
        keys = rng.random((m, N))
        arm = np.argpartition(keys, na - 1, axis=1)[:, :na]       # na random rows per draw
        I = np.zeros((N, m))
        I[arm.T, np.arange(m)[None, :]] = 1.0
        sumA = Zu.T @ I
        qA = q @ I
        ma = sumA / na
        mc = (S[:, None] - sumA) / nc
        d2 = ((ma - mc) ** 2).sum(0)
        tra = (qA - na * (ma ** 2).sum(0)) / (na - 1)
        trc = ((Q - qA) - nc * (mc ** 2).sum(0)) / (nc - 1)
        out[0, s:s + m] = np.sqrt(d2)
        out[1, s:s + m] = 2.0 * (d2 - tra / na - trc / nc)
        DI = D @ I
        saa = (I * DI).sum(0)                    # sum_{i,j in A} D_ij
        sar = rsum @ I                           # sum_{i in A} sum_j D_ij
        sac = sar - saa
        scc = T - 2.0 * sar + saa
        out[2, s:s + m] = 2.0 * sac / (na * nc) - saa / na ** 2 - scc / nc ** 2
    return out


# --------------------------------------------------------------------------- the E-test basis

def etest_basis(adata, ct):
    """run_reference_etest.py's filter + sc.pp.pca(adata, n_comps=K), scanpy defaults."""
    import scanpy as sc
    a = adata[adata.obs[CT_COL].astype(str).values == ct].copy()
    ps = a.obs[PERT_COL].astype(str)
    keep = ~ps.isin(INVALID).values & ~ps.str.contains(r"\+", na=False).values
    a = a[keep].copy()
    vc = a.obs[PERT_COL].astype(str).value_counts()
    keep_p = set(vc[vc >= 75].index) | {CTRL}
    a = a[a.obs[PERT_COL].astype(str).isin(keep_p).values].copy()
    has_hvg = "highly_variable" in a.var.columns
    n_hvg = int(a.var["highly_variable"].sum()) if has_hvg else None
    sc.pp.pca(a, n_comps=K)
    pcs = np.asarray(a.varm["PCs"])
    info = {"n_cells": int(a.n_obs), "n_genes": int(a.n_vars), "var_has_highly_variable": has_hvg,
            "n_highly_variable": n_hvg,
            "genes_with_nonzero_loading": int((np.abs(pcs).sum(1) > 0).sum()),
            "pca_params": {k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v))
                           for k, v in a.uns["pca"].get("params", {}).items()},
            "var_ratio_100": float(np.sum(a.uns["pca"]["variance_ratio"]))}
    return pd.DataFrame(np.asarray(a.obsm["X_pca"], dtype=np.float64), index=a.obs_names), pcs, \
        np.asarray(a.var_names).astype(str), info


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--r1", type=int, default=10000)
    ap.add_argument("--r2", type=int, default=1000)
    ap.add_argument("--n-pseudo", type=int, default=200)
    ap.add_argument("--r-pseudo-n2", type=int, default=999)
    ap.add_argument("--n-workers", type=int, default=8)
    a = ap.parse_args()
    guard = os.path.join(a.out, "run_meta.json")
    if os.path.exists(guard):
        raise SystemExit(f"refusing to overwrite {guard}")
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    import anndata as ad
    import scanpy as sc
    meta = {"args": vars(a), "versions": {"scanpy": sc.__version__, "anndata": ad.__version__,
                                          "numpy": np.__version__}, "started": time.ctime()}
    log("versions", meta["versions"])

    # ---- PertScan ablation inputs + draws (verbatim functions)
    X, lab, genes = load_santinha_original(a.h5ad)
    ctv = lab[CT_COL].astype(str).values
    pert0 = lab[PERT_COL].astype(str).values
    rows = {c: np.nonzero(ctv == c)[0] for c in pd.unique(ctv)}
    names = {c: np.unique(pert0[r]) for c, r in rows.items()}
    draws = {c: [] for c in rows}
    for rep, labels in original_label_draws(lab, CT_COL, PERT_COL, a.r2):
        for c, r in rows.items():
            cd = np.searchsorted(names[c], labels[r])
            assert np.array_equal(names[c][cd], labels[r]), (rep, c)
            draws[c].append(cd)
    log(f"ablation inputs: X {X.shape}, cell types {[(c, r.size) for c, r in rows.items()]}")

    # ---- the E-test's adata (runner filter), read once
    adata = ad.read_h5ad(a.h5ad)
    meta["h5ad_var_columns"] = list(adata.var.columns)
    meta["h5ad_X_type"] = type(adata.X).__name__
    log("var columns:", meta["h5ad_var_columns"], "X:", meta["h5ad_X_type"])
    meta["cell_types"] = {}

    for ct_name in CTS:
        t1 = time.time()
        r = rows[ct_name]
        ct = CellType(ct_name, np.ascontiguousarray(X[r]), pert0[r], genes, CTRL, draws[ct_name],
                      a.r2,
                      SimpleNamespace(max_ctrl=10 ** 9, target_alias=None))
        obs_names = lab.index.values[r]
        # bases
        with threadpool_limits(a.n_workers):
            mu, lam, U, _ = covariance_eigh(ct.X)
            Zps = (ct.X.astype(np.float64) @ U[:, :K]) - (mu @ U[:, :K])
            Xet, pcs_et, genes_et, info = etest_basis(adata, ct_name)
        same_cells = set(Xet.index) == set(obs_names)
        info["same_cell_set_as_ablation"] = bool(same_cells)
        assert same_cells, f"{ct_name}: E-test cell filter differs from the ablation's"
        Zet = Xet.loc[obs_names].values
        assert list(genes_et) == list(genes), "gene order differs"
        sv = np.linalg.svd(U[:, :K].T @ pcs_et, compute_uv=False)
        info["principal_cos"] = {"min": float(sv.min()), "median": float(np.median(sv)),
                                 "n_gt_0.99": int((sv > 0.99).sum()),
                                 "mean_cos2": float((sv ** 2).mean())}
        info["ps_var_ratio_100"] = float(lam[:K].sum() / lam.sum())
        meta["cell_types"][ct_name] = info
        log(f"[{ct_name}] bases ready ({time.time() - t1:.0f}s): {info}")
        bases = {"ps": Zps, "et": Zet}

        arms = ct.arms
        arm_names = ct.group_names[arms]
        ia = {g: ct.cells(0, g) for g in arms}
        ic = ct.cells(0, ct.ctrl)
        n_arm = np.array([ia[g].size for g in arms])
        out = {"arm_names": arm_names.astype(str), "n_arm": n_arm, "n_ctrl": np.array(ic.size)}

        for b, Z in bases.items():
            # observed
            Zc = Z[ic]
            dcc = _mean_pairwise(Zc)
            obs = np.array([stats_sets(Z[ia[g]], Zc, dcc) for g in arms]).T        # (3, arms)
            out[f"{b}_obs"] = obs
            # n1: per-arm permutation of arm + control labels
            t2 = time.time()

            def one_arm(j):
                g = arms[j]
                Zu = np.concatenate([Z[ia[g]], Zc])
                rng = np.random.default_rng([20261101, CTS.index(ct_name), int(j)])
                return perm_null(Zu, ia[g].size, a.r1, rng)
            with threadpool_limits(1), ThreadPoolExecutor(a.n_workers) as ex:
                # (3, arms, R1)
                n1 = np.stack(list(ex.map(one_arm, range(arms.size))), axis=1)
            out[f"{b}_n1"] = n1.astype(np.float32)
            log(f"[{ct_name}/{b}] n1 done ({time.time() - t2:.0f}s)")
            # n2: the ablation's whole-cell-type shuffle, reps 2..R2
            t2 = time.time()

            def one_rep(rr):
                cidx = ct.cells(rr, ct.ctrl)
                Zc2 = Z[cidx]
                d2 = _mean_pairwise(Zc2)
                return np.array([stats_sets(Z[ct.cells(rr, g)], Zc2, d2) for g in arms]).T
            with threadpool_limits(1), ThreadPoolExecutor(a.n_workers) as ex:
                # (3, arms, R2-1)
                n2 = np.stack(list(ex.map(one_rep, range(1, a.r2))), axis=2)
            out[f"{b}_n2"] = n2.astype(np.float32)
            log(f"[{ct_name}/{b}] n2 done ({time.time() - t2:.0f}s)")

            # pseudo-arms of control cells (calibration check)
            t2 = time.time()
            rng = np.random.default_rng([20261102, CTS.index(ct_name)])
            ps_obs, ps_size = [], []
            for s in PSEUDO_SIZES:
                for _ in range(a.n_pseudo):
                    sel = rng.choice(ic.size, size=s, replace=False)
                    mask = np.zeros(ic.size, bool)
                    mask[sel] = True
                    ps_obs.append(stats_sets(Z[ic[mask]], Z[ic[~mask]]))
                    ps_size.append(s)
            out[f"{b}_pseudo_obs"] = np.array(ps_obs).T
            out["pseudo_size"] = np.array(ps_size)
            # pseudo n1 null (union = all controls, depends only on the size) and n2 null (random
            # disjoint subsets of sizes s and n_ctrl - s from the whole cell type)
            allc = np.arange(ct.X.shape[0])
            for s in PSEUDO_SIZES:
                rng1 = np.random.default_rng([20261103, CTS.index(ct_name), s])
                out[f"{b}_pseudo_n1_s{s}"] = perm_null(Zc, s, a.r1, rng1).astype(np.float32)
                rng2 = np.random.default_rng([20261104, CTS.index(ct_name), s])
                vals = np.empty((3, a.r_pseudo_n2))
                for k in range(a.r_pseudo_n2):
                    pick = rng2.choice(allc.size, size=ic.size, replace=False)
                    vals[:, k] = stats_sets(Z[pick[:s]], Z[pick[s:]])
                out[f"{b}_pseudo_n2_s{s}"] = vals.astype(np.float32)
            log(f"[{ct_name}/{b}] pseudo-arms done ({time.time() - t2:.0f}s)")

        np.savez_compressed(os.path.join(a.out, f"decomp_{ct_name}.npz"), **out)
        np.save(os.path.join(a.out, f"et_pcs_{ct_name}.npy"), pcs_et.astype(np.float32))
        log(f"[{ct_name}] saved ({time.time() - t1:.0f}s)")

    meta["seconds"] = round(time.time() - T0)
    meta["finished"] = time.ctime()
    with open(guard, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    log("done", meta["seconds"], "s")


if __name__ == "__main__":
    main()
