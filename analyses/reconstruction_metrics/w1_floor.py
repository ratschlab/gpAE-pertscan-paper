#!/usr/bin/env python
"""Finite-sample floor of the per-gene W1 (side table w1_floor.tsv; one dataset per run).

The reconstruction W1 compares 10,000 observed cells with 10,000 draws. Even a perfect generative
model would score W1 > 0, because two finite samples of one law differ. Two estimates of that floor,
with the scorer's per-gene function (scoring.evaluate.compute_1d_wasserstein_per_gene) on the
log-normalised X of the model input:
  (a) control against control: the cohort's control cells split at random into two equal halves
      (m = floor(n_ctrl / 2)), --reps repeats, and a size ladder m, m/2, m/4, m/8 to fit W1 ~ m^-b
      and extrapolate to m = 10,000;
  (b) two disjoint uniform 10,000-cell draws of the cohort (the same law, n = 10,000 exactly),
      min(--reps, 5) repeats: the like-for-like floor of the 10,000-cell comparison, with the cell
      types and perturbations mixed as in the reconstructions; (a) is the homogeneous version.
The cohort is every cell of the model input, or, with --pairs (Santinha), the cells of the
evaluated pairs and the controls of their cell types.
Writes <out>.json (summary) and <out>_pergene_{ctrl,cohort10k}.npy (per-gene mean floor over
repeats).

Example:
    python -m analyses.reconstruction_metrics.w1_floor --dataset santinha \\
        --data santinha_model_input.h5ad --pert-col perturbation --ctrl control \\
        --ct-col cell_types_broad --pairs labels/tables/santinha/validated_pairs.csv \\
        --out floor/santinha
"""
import argparse
import json
import os
import sys
import time

import numpy as np


def read_rows(path, idx):
    """Rows idx (any order) of X as dense float32, in the requested order (h5py; a sparse CSR
    group or a dense dataset)."""
    import h5py
    from anndata._core.sparse_dataset import sparse_dataset
    idx = np.asarray(idx)
    order = np.argsort(idx)
    with h5py.File(path, "r") as f:
        node = f["X"]
        if isinstance(node, h5py.Group):
            m = sparse_dataset(node)[idx[order]]
            m = m.toarray()
        else:
            m = node[idx[order]]
    out = np.empty_like(m, dtype=np.float32)
    out[order] = m
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True, help="dataset key (written into the summary)")
    ap.add_argument("--data", required=True, help="the model input h5ad (X log-normalised)")
    ap.add_argument("--pert-col", required=True, help="perturbation column of obs")
    ap.add_argument("--ctrl", required=True, help="control label of --pert-col")
    ap.add_argument("--ct-col", help="cell type column of obs (with --pairs)")
    ap.add_argument("--pairs", help="evaluated pairs that define the cohort (cell_type, "
                                     "perturbation; .csv or .tsv)")
    ap.add_argument("--expect-cohort", type=int, default=None,
                    help="cells of the cohort (optional check)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    if os.path.exists(a.out + ".json"):
        sys.exit(f"FATAL: {a.out}.json exists")
    import anndata as ad
    import pandas as pd
    from scoring.evaluate import compute_1d_wasserstein_per_gene
    t0 = time.time()
    D = ad.read_h5ad(a.data, backed="r")
    obs = D.obs.copy()
    n_genes = D.n_vars
    D.file.close()
    if a.pairs:            # Santinha: the evaluated pairs and the controls of their cell types
        pairs = pd.read_csv(a.pairs, sep="," if a.pairs.endswith(".csv") else "\t")
        P = set(zip(pairs.cell_type.astype(str), pairs.perturbation.astype(str)))
        cts = set(pairs.cell_type.astype(str))
        c_s, p_s = obs[a.ct_col].astype(str).to_numpy(), obs[a.pert_col].astype(str).to_numpy()
        keep = [(c in cts) and (((c, q) in P) or q == a.ctrl) for c, q in zip(c_s, p_s)]
        cohort = np.flatnonzero(keep)
    else:
        cohort = np.arange(len(obs))
    assert a.expect_cohort in (None, len(cohort)), len(cohort)
    pert = obs[a.pert_col].astype(str).to_numpy()
    ctrl = cohort[pert[cohort] == a.ctrl]
    rng = np.random.default_rng(a.seed)
    res = dict(dataset=a.dataset, data=a.data, n_cohort=int(len(cohort)), n_ctrl=int(len(ctrl)),
               n_genes=int(n_genes), reps=a.reps, seed=a.seed)
    # (a) control-vs-control halves + size ladder
    m = len(ctrl) // 2
    Xc = read_rows(a.data, ctrl)
    ladder = {}
    pg_ctrl = np.zeros(n_genes)
    for frac in (1, 2, 4, 8):
        mm = m // frac
        vals_mean, vals_med = [], []
        for r in range(a.reps):
            p = rng.permutation(len(ctrl))
            w = compute_1d_wasserstein_per_gene(Xc[p[:mm]], Xc[p[mm:2 * mm]])
            vals_mean.append(float(w.mean()))
            vals_med.append(float(np.median(w)))
            if frac == 1:
                pg_ctrl += w / a.reps
        ladder[mm] = dict(W1_mean=float(np.mean(vals_mean)),
                          W1_mean_sd=float(np.std(vals_mean, ddof=1)),
                          W1_median=float(np.mean(vals_med)))
    ms = np.array(sorted(ladder))
    ys = np.array([ladder[k]["W1_mean"] for k in ms])
    b, c = np.polyfit(np.log(ms), np.log(ys), 1)          # log W1 = b log m + c
    res["ctrl_split"] = dict(m_half=int(m), ladder={str(k): v for k, v in ladder.items()},
                             loglog_slope=float(b),
                             extrap_10k_fitted=float(np.exp(c + b * np.log(10000))),
                             extrap_10k_sqrt=float(ladder[m]["W1_mean"] * np.sqrt(m / 10000)))
    np.save(a.out + "_pergene_ctrl.npy", pg_ctrl.astype(np.float32))
    print(json.dumps(res["ctrl_split"]), flush=True)
    # (b) two disjoint uniform 10k draws from the cohort
    vals_mean, vals_med = [], []
    pg_coh = np.zeros(n_genes)
    reps_b = min(a.reps, 5)
    for r in range(reps_b):
        p = rng.permutation(len(cohort))[:20000]
        X = read_rows(a.data, cohort[p])
        w = compute_1d_wasserstein_per_gene(X[:10000], X[10000:])
        vals_mean.append(float(w.mean()))
        vals_med.append(float(np.median(w)))
        pg_coh += w / reps_b
        del X
    res["cohort_10k_split"] = dict(reps=reps_b, W1_mean=float(np.mean(vals_mean)),
                                   W1_mean_sd=float(np.std(vals_mean, ddof=1)),
                                   W1_median=float(np.mean(vals_med)), W1_mean_each=vals_mean)
    np.save(a.out + "_pergene_cohort10k.npy", pg_coh.astype(np.float32))
    res["elapsed_s"] = time.time() - t0
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
