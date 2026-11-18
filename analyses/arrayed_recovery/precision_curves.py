#!/usr/bin/env python3
"""Precision of the gene rankings against the arrayed reference genes (Supplementary Fig. 5).

For each combination of an arrayed-validated perturbation (Dgcr14, Dgcr8, Gnb1l) and cell type,
and for each gene test, the script computes precision(N) = 100 x (strong reference genes among
the test's top N genes, ranked by p-value) / N for N = 1, ..., 9 and 10, 15, ..., 500, and the
list depth at the test's matched 10% empirical-FDR cutoff (the dotted lines of Supplementary
Fig. 5). Reference set, gene universe, empirical FDR and cutoff grid are those of recovery.py in
its --tptn mode, whose load(), _combo_fdr() and _pstar_idx() this script reuses.

gpAE-Welch is computed per backbone (gpAE-NB "nbvae", gpAE-CRPS "crps") and seed (42, 1, 2, 3, 4).
Welch and Wilcoxon do not depend on the run and use the gene universe of the nbvae_s42 run.

Inputs:
  --runs DIR        one folder per run, <backbone>_s<seed>, holding the gpAE-Welch tables
                    meanstd_r_oof_train_<cell type>__<perturbation>.csv
                    (probe_loop_1/stats/iter_1/ of a trained run, see training/)
  --baselines DIR   the Santinha gene-test tables baseline_<cell type>__<perturbation>.csv
  --truth CSV       the arrayed reference (labels/tables/santinha/arrayed_truth.csv)
Outputs in --out: curves.tsv (precision per N) and depth_10fdr.tsv (depth at the cutoff).

Run from the repository root:
    python -m analyses.arrayed_recovery.precision_curves --runs runs \\
        --baselines labels/tables/santinha/gene_tests \\
        --truth labels/tables/santinha/arrayed_truth.csv --out precision_curves
"""
import argparse
import os

import numpy as np
import pandas as pd

from analyses.arrayed_recovery import recovery as AR

NS = np.unique(np.r_[np.arange(1, 10), np.arange(10, 501, 5)])
SEEDS = ["42", "1", "2", "3", "4"]


def compute(runs, baselines, truth, out):
    rows, depth = [], []
    for bb in ("nbvae", "crps"):
        for s in SEEDS:
            combos, tn, *_, n_tn, _ = AR.load(os.path.join(runs, f"{bb}_s{s}"), baselines, truth,
                                              True, None)
            for c in combos:
                for m in AR.M:
                    if m != "ours" and not (bb == "nbvae" and s == "42"):
                        continue          # Welch, Wilcoxon: once (they depend on no run)
                    ranked = list(c[m].index)
                    hits = np.cumsum([g in c["st"] for g in ranked[:NS.max()]])
                    for N in NS:
                        rows.append(dict(backbone=bb, seed=s, method=m, cell_type=c["ct"],
                                         perturbation=c["pert"], n_truth=len(c["st"]), N=int(N),
                                         precision=100 * hits[N - 1] / N))
                    full = np.sort(c[m].values.astype(float))
                    called, fdr = AR._combo_fdr(full, tn[m], n_tn)
                    idx = AR._pstar_idx(called, fdr, 0.10)
                    depth.append(dict(backbone=bb, seed=s, method=m, cell_type=c["ct"],
                                      perturbation=c["pert"],
                                      depth_10fdr=float(called[idx]) if idx is not None else 0.0))
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "curves.tsv"), sep="\t", index=False)
    pd.DataFrame(depth).to_csv(os.path.join(out, "depth_10fdr.tsv"), sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="folder with <backbone>_s<seed>/ run folders")
    ap.add_argument("--baselines", required=True, help="folder of the gene-test tables")
    ap.add_argument("--truth", required=True, help="arrayed reference CSV")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    compute(a.runs, a.baselines, a.truth, a.out)


if __name__ == "__main__":
    main()
