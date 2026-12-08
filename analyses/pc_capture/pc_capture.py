"""How much of each perturbation's mean expression change is retained in the E-test's PCA space
(Extended Data Fig. 2c)?

The E-test (`baselines/etest/reference_etest.py`) scores every perturbation in the first 50 PCs of
its cell type or condition (scanpy's PCA of all genes, log-normalised X, fitted on the controls and
the perturbations with at least --min-cells cells). pertscan scores each perturbation on its own
top genes. For every (cell type, perturbation) with at least --min-cells cells:
    d = mean(X_pert) - mean(X_ctrl)                (gene space, log-normalised)
    captured = ||V^T d||^2 / ||d||^2               (V = the 50 PC loadings, orthonormal)
    noise_captured = median captured share of a pure-noise shift of the same size: --n-null random
                     splits of the control cells, one part the perturbation's size (at most half the
                     controls), numpy.random.default_rng(--seed)
    excess = captured - noise_captured
The pairs are joined with the pertscan q and the E-test calls (BH q < --q over the partition's
perturbations) and grouped: both, pertscan_only, etest_only, neither.

Writes <out>_pairs.tsv (one row per pair) and <out>_summary.tsv (medians per group).

    python -m analyses.pc_capture.pc_capture --h5ad replogle_essential_label_input.h5ad \
        --cell-type K562 --cell-type-column cell_type --perturbation-column perturbation \
        --control control --min-cells 40 --n-pcs 50 --n-null 50 \
        --pertscan labels/tables/replogle_essential/significance/pval_df_K562.tsv \
        --etest etest_results.tsv --q 0.05 --seed 0 --out k562
"""
import argparse

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from statsmodels.stats.multitest import multipletests



def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the dataset (log-normalised X)")
    ap.add_argument("--cell-type", required=True)
    ap.add_argument("--cell-type-column", required=True)
    ap.add_argument("--perturbation-column", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--min-cells", type=int, default=40)
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--n-null", type=int, default=50)
    ap.add_argument("--pertscan", required=True, help="pertscan pval_df of the cell type")
    ap.add_argument("--etest", required=True, help="the E-test's etest_results.tsv")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    A = ad.read_h5ad(a.h5ad)
    A = A[A.obs[a.cell_type_column].astype(str) == a.cell_type].copy()
    pert = A.obs[a.perturbation_column].astype(str)
    counts = pert.value_counts()
    keep = [p for p, n in counts.items() if p == a.control or n >= a.min_cells]
    A = A[pert.isin(keep).values].copy()
    pert = A.obs[a.perturbation_column].astype(str).values
    sc.pp.pca(A, n_comps=a.n_pcs)                       # the call of the E-test's runner
    V = A.varm["PCs"]                                   # genes x n_pcs, orthonormal columns
    X = A.X.toarray() if hasattr(A.X, "toarray") else np.asarray(A.X)
    ctrl = X[pert == a.control]
    mu_c = ctrl.mean(0)

    def captured(d):
        tot = float(d @ d)
        return float(((V.T @ d) ** 2).sum() / tot) if tot > 0 else np.nan

    rows = []
    for p in sorted(set(pert) - {a.control}):
        Xp = X[pert == p]
        n = len(Xp)
        d = Xp.mean(0) - mu_c
        null = []
        for _ in range(a.n_null):                       # size-matched noise shift, controls only
            idx = rng.choice(len(ctrl), size=min(n, len(ctrl) // 2), replace=False)
            rest = np.setdiff1d(np.arange(len(ctrl)), idx)
            null.append(captured(ctrl[idx].mean(0) - ctrl[rest].mean(0)))
        rows.append(dict(cell_type=a.cell_type, perturbation=p, n_cells=n, captured=captured(d),
                         noise_captured=float(np.nanmedian(null)),
                         shift_norm=float(np.sqrt(d @ d))))
    R = pd.DataFrame(rows)
    R["excess"] = R.captured - R.noise_captured

    ps = pd.read_csv(a.pertscan, sep="\t")[["perturbation", "qval_l2_sam"]]
    et = pd.read_csv(a.etest, sep="\t")[["perturbation", "pvalue", "significant_adj"]]
    et["etest_bh"] = multipletests(et.pvalue, method="fdr_bh")[1] < a.q
    R = R.merge(ps, on="perturbation", how="left").merge(et, on="perturbation", how="left")
    R["pertscan"] = R.qval_l2_sam < a.q
    R["etest"] = R.etest_bh.fillna(False).astype(bool)
    R["group"] = np.select([R.pertscan & R.etest, R.pertscan & ~R.etest, ~R.pertscan & R.etest],
                           ["both", "pertscan_only", "etest_only"], "neither")
    R.to_csv(f"{a.out}_pairs.tsv", sep="\t", index=False)
    S = R.groupby("group").agg(n=("perturbation", "size"), captured_median=("captured", "median"),
                               noise_median=("noise_captured", "median"),
                               excess_median=("excess", "median"),
                               shift_median=("shift_norm", "median")).reset_index()
    S.insert(0, "cell_type", a.cell_type)
    S.to_csv(f"{a.out}_summary.tsv", sep="\t", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
