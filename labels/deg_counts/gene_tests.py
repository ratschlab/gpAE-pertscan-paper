#!/usr/bin/env python3
"""Per-gene Welch and Wilcoxon tests of every (partition, perturbation) pair against its controls.

For each pair the script tests every gene of .X of --h5ad between the pair's cells and the control
cells of the same partition (cell type or condition), and writes one table per pair,
<out-dir>/<moderation>/baseline_<partition>__<perturbation>.csv, with the columns gene,
welch_pval, welch_qval, wilcox_pval, wilcox_qval, rank_welch and rank_wilcox.

  Wilcoxon  scanpy.tl.rank_genes_groups(method="wilcoxon", reference=control), no tie correction;
            wilcox_qval is Benjamini-Hochberg over the genes of the pair. A Wilcoxon DEG is a gene
            with wilcox_qval < 0.05.
  Welch     unweighted Welch t-test (gpAE's WelchTEngine with uniform weights) with the variance
            moderation --variance-moderation: "none" (plain Welch), "s0" (SAM-style s0 added to
            the standard error, the --se-moderation-quantile quantile of the per-gene standard
            errors) or "ebayes" (limma-style empirical Bayes). The DEG counts use only the Wilcoxon
            columns, so the moderation changes no DEG count and no tier.

Pairs with at least 5 cells are tested; partitions with fewer than 5 controls are skipped. When
obs has a train_split column, only its 'train' cells are used unless --use-all-cells is given.
The output folder is <out-dir>/s0_q<quantile> for s0. The paper uses s0 with quantile 0.05 for
Shi, Frangieh and Replogle essential, and none with --use-all-cells for Santinha.

Example (Frangieh):
  python -m labels.deg_counts.gene_tests --h5ad frangieh_label_input.h5ad \\
      --cell-type-column cell_type --perturbation-column perturbation --control control \\
      --cell-types untreated IFNg coculture --variance-moderation s0 \\
      --se-moderation-quantile 0.05 --out-dir gene_tests/frangieh
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import scanpy as sc

from gpae.utils.utils import WelchTEngine


def run(raw_path, ct_col, pert_col, ctrl_cond, cts, perturbations_of_interest=None,
        var_mod="ebayes", se_mod_q=0.5, use_all_as_train=False, output_dir="."):
    t0 = time.time()

    # ------------------------------------------------------------------ Setup
    cts = list(cts)
    var_mod = str(var_mod)
    se_mod_q = float(se_mod_q)

    # Separate output dir per moderation mode (and quantile for s0)
    if var_mod == "s0":
        out_dir = os.path.join(output_dir, f"s0_q{se_mod_q}")
    else:
        out_dir = os.path.join(output_dir, var_mod)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[baselines] variance moderation: {var_mod}  (s0 quantile={se_mod_q})")
    print(f"[baselines] output: {out_dir}")

    if perturbations_of_interest is not None:
        poi = set(perturbations_of_interest)
    else:
        poi = None  # discover from data

    _use_all_as_train = bool(use_all_as_train)

    print(f"[baselines] loading {raw_path}")
    adata = sc.read_h5ad(raw_path)

    # Filter to train cells only (as the gpAE pipeline does)
    if "train_split" in adata.obs.columns and not _use_all_as_train:
        n_before = adata.n_obs
        adata = adata[adata.obs["train_split"] == "train"].copy()
        print(f"[baselines] filtered to train split: {n_before} → {adata.n_obs} cells")
    else:
        if _use_all_as_train:
            print(f"[baselines] use_all_as_train=True — using all {adata.n_obs} cells")
        else:
            print(f"[baselines] no train_split column — using all {adata.n_obs} cells")

    adata = adata[adata.obs[ct_col].isin(cts)].copy()

    if poi is None:
        poi = set(p for p in adata.obs[pert_col].unique() if p != ctrl_cond)
        print(f"[baselines] auto-discovered {len(poi)} perturbations")
    else:
        print(f"[baselines] using {len(poi)} specified perturbations")

    n_genes = adata.n_vars
    genes = adata.var_names.values
    print(f"[baselines] {len(cts)} cell types, {len(poi)} perturbations, {n_genes} genes")

    # ------------------------------------------------------------------ Compute
    welch_engine = WelchTEngine(
        min_pos_eff=1.0,
        min_ctrl_cells=5,
        min_var=1e-6,
        weight_gamma=1.0,
        ctrl_weight_mode="unweighted",
        variance_moderation=var_mod,
        se_moderation_quantile=se_mod_q,
    )

    n_pairs = 0
    for ct in cts:
        ct_adata = adata[adata.obs[ct_col] == ct].copy()

        # Keep only control + perturbations with enough cells
        pert_counts = ct_adata.obs[pert_col].value_counts()
        keep_perts = set(p for p, n in pert_counts.items()
                         if (p == ctrl_cond) or (p in poi and n >= 5))
        ct_adata = ct_adata[ct_adata.obs[pert_col].isin(keep_perts)].copy()
        valid_perts = sorted(keep_perts - {ctrl_cond})

        n_ctrl = int((ct_adata.obs[pert_col] == ctrl_cond).sum())
        print(f"\n[baselines] CT={ct}: {n_ctrl} controls, {len(valid_perts)} perturbations")

        if n_ctrl < 5 or len(valid_perts) == 0:
            continue

        # --- Wilcoxon (via scanpy) ---
        t1 = time.time()
        sc.tl.rank_genes_groups(
            ct_adata, groupby=pert_col, reference=ctrl_cond,
            method="wilcoxon", use_raw=False,
        )
        wilcox_results = {}
        for pert in valid_perts:
            df = sc.get.rank_genes_groups_df(ct_adata, group=pert)
            wilcox_results[pert] = df.set_index("names")[["pvals", "pvals_adj"]].rename(
                columns={"pvals": "wilcox_pval", "pvals_adj": "wilcox_qval"}
            )
        print(f"  wilcoxon done in {time.time() - t1:.1f}s")

        # --- Welch t-test (via WelchTEngine, variance-moderated) ---
        t1 = time.time()
        X_ct = ct_adata.X
        ct_perts = ct_adata.obs[pert_col].values
        ctrl_mask = (ct_perts == ctrl_cond)
        uniform_w = np.ones(ct_adata.n_obs, dtype=np.float32)

        welch_results = {}
        for pert in valid_perts:
            pert_mask = (ct_perts == pert)
            result = welch_engine._group_stats_sparse(
                uniform_w, X_ct, pert_mask, ctrl_mask
            )
            if result is None:
                welch_results[pert] = pd.DataFrame({
                    "welch_pval": np.ones(n_genes),
                    "welch_qval": np.ones(n_genes),
                }, index=genes)
            else:
                delta, t_vals, df_vals, p_vals, q_vals, n_pos, n_ctrl_eff = result
                welch_results[pert] = pd.DataFrame({
                    "welch_pval": p_vals,
                    "welch_qval": q_vals,
                }, index=genes)
        print(f"  welch ({var_mod}-moderated) done in {time.time() - t1:.1f}s")

        # --- Save per-pert CSVs ---
        for pert in valid_perts:
            merged = welch_results[pert].join(wilcox_results[pert], how="outer")
            merged = merged.fillna(1.0)
            merged = merged.reset_index().rename(columns={"names": "gene", "index": "gene"})

            # Add ranks
            merged = merged.sort_values("welch_pval").reset_index(drop=True)
            merged["rank_welch"] = range(1, len(merged) + 1)
            merged = merged.sort_values("wilcox_pval").reset_index(drop=True)
            merged["rank_wilcox"] = range(1, len(merged) + 1)
            merged = merged.sort_values("welch_pval").reset_index(drop=True)

            fname = f"baseline_{ct}__{pert}.csv"
            merged.to_csv(os.path.join(out_dir, fname), index=False)
            n_pairs += 1

        print(f"  saved {len(valid_perts)} CSVs for {ct}")

    elapsed = time.time() - t0
    print(f"\n[baselines] done: {n_pairs} pairs in {elapsed:.0f}s. Output: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--h5ad", required=True, help="log-normalised data object (.X is tested)")
    ap.add_argument("--cell-type-column", required=True, help="obs column of the partition")
    ap.add_argument("--perturbation-column", required=True)
    ap.add_argument("--control", required=True, help="control label of --perturbation-column")
    ap.add_argument("--cell-types", required=True, nargs="+", help="partition levels to test")
    ap.add_argument("--perturbations", nargs="+", default=None,
                    help="perturbations to test (default: every non-control label)")
    ap.add_argument("--variance-moderation", default="ebayes", choices=("none", "s0", "ebayes"))
    ap.add_argument("--se-moderation-quantile", type=float, default=0.5,
                    help="quantile of the per-gene standard errors used as s0 (s0 only)")
    ap.add_argument("--use-all-cells", action="store_true",
                    help="ignore a train_split column and test all cells")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    run(a.h5ad, a.cell_type_column, a.perturbation_column, a.control, a.cell_types,
        a.perturbations, a.variance_moderation, a.se_moderation_quantile, a.use_all_cells,
        a.out_dir)


if __name__ == "__main__":
    main()
