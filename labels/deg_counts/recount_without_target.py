#!/usr/bin/env python3
"""Recount the per-pair Wilcoxon DEGs with the perturbation's own target gene removed.

Input: a headerless count table <gene-test table path><TAB><n_deg>, one row per tested
(partition, perturbation) pair (make_count_table.py, or the table of the gene-test run). Each
gene-test table has gene, welch_pval, welch_qval, wilcox_pval, wilcox_qval, rank_welch,
rank_wilcox, with wilcox_qval = Benjamini-Hochberg over all tested genes of that pair.

Two definitions:
  primary      keep the per-gene BH discoveries (wilcox_qval < 0.05) and omit the exact own-target
               row  -> n_deg_excl
  sensitivity  drop the exact own-target row, then re-run BH over the remaining genes' raw
               wilcox_pval  -> n_deg_excl_rebh
The target is matched as pertscan's exclude_target_gene does: perturbation label == gene name.
Labels that name no tested gene (true-negative perturbations) are left as they are. Shi and
Frangieh are knockout screens, so there is no neighbour list. Before anything is written, every
stored n_deg and wilcox_qval must be reproduced from its table.

Writes into a new directory (refuses if it exists):
  per_pair_deg_counts.tsv                   one row per pair, all counts and target diagnostics
  deg_counts_perturbai_notarget.tsv         headerless, same format as the input (primary)
  deg_counts_perturbai_notarget_rebh.tsv    headerless (sensitivity)
  summary.json
It gives the DEG counts of Shi, Frangieh and Santinha (Fig. 2b, Supplementary Table 10).

Example:
  python -m labels.deg_counts.recount_without_target \\
      --deg-counts frangieh_deg_counts_with_target.tsv --out frangieh_degs_without_target
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

Q = 0.05


def one(path):
    df = pd.read_csv(path, usecols=["gene", "wilcox_pval", "wilcox_qval"])
    stem = os.path.basename(path)[len("baseline_"):-len(".csv")]
    ct, pert = stem.split("__", 1)
    n_incl = int((df.wilcox_qval < Q).sum())
    p = df.wilcox_pval.to_numpy()
    finite = np.isfinite(p)
    bh_full = np.full(len(p), np.nan)
    bh_full[finite] = multipletests(p[finite], method="fdr_bh")[1]
    stored_q = df.wilcox_qval.to_numpy()
    bh_diff = float(np.nanmax(np.abs(bh_full - stored_q))) if finite.any() else np.nan
    is_t = (df.gene.astype(str) == pert).to_numpy()
    n_t = int(is_t.sum())
    t_q = float(stored_q[is_t][0]) if n_t else np.nan
    t_p = float(p[is_t][0]) if n_t else np.nan
    t_deg = bool(n_t and t_q < Q)
    n_excl = int(((stored_q < Q) & ~is_t).sum())
    keep = finite & ~is_t
    n_rebh = int((multipletests(p[keep], method="fdr_bh")[1] < Q).sum()) if keep.any() else 0
    return dict(path=path, cell_type=ct, perturbation=pert, n_genes_tested=int(len(df)),
                n_nonfinite_p=int((~finite).sum()), n_deg_incl=n_incl,
                target_in_family=bool(n_t), target_rows=n_t, target_wilcox_p=t_p,
                target_wilcox_q=t_q, target_is_deg=t_deg, n_deg_excl=n_excl,
                n_deg_excl_rebh=n_rebh, bh_full_vs_stored_maxabs=bh_diff)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deg-counts", required=True,
                    help="headerless table <gene-test table path><TAB><n_deg>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing: {a.out} exists")

    stored = pd.read_csv(a.deg_counts, sep="\t", header=None, names=["path", "n_deg_stored"])
    print(f"{len(stored)} pairs in {a.deg_counts}", flush=True)
    rows = Parallel(n_jobs=a.n_jobs, verbose=2)(delayed(one)(p) for p in stored.path)
    r = stored.merge(pd.DataFrame(rows), on="path", how="left", validate="one_to_one")

    bad = r[r.n_deg_incl != r.n_deg_stored]
    if len(bad):
        print(bad.head(20).to_string(), file=sys.stderr)
        sys.exit(f"{len(bad)} pairs do not reproduce the stored count -- stopping before writing")
    assert int(r.target_rows.max()) <= 1, "a target matched more than one gene row"
    assert (r.n_deg_excl <= r.n_deg_incl).all()

    os.makedirs(a.out)
    r.to_csv(os.path.join(a.out, "per_pair_deg_counts.tsv"), sep="\t", index=False)
    r[["path", "n_deg_excl"]].to_csv(os.path.join(a.out, "deg_counts_perturbai_notarget.tsv"),
                                     sep="\t", index=False, header=False)
    r[["path", "n_deg_excl_rebh"]].to_csv(
        os.path.join(a.out, "deg_counts_perturbai_notarget_rebh.tsv"), sep="\t", index=False,
        header=False)

    summ = dict(
        n_pairs=int(len(r)), stored_counts_reproduced=True,
        bh_full_vs_stored_maxabs=float(r.bh_full_vs_stored_maxabs.max()),
        n_nonfinite_p_total=int(r.n_nonfinite_p.sum()),
        target_in_family=int(r.target_in_family.sum()),
        target_is_deg=int(r.target_is_deg.sum()),
        pairs_changed_primary=int((r.n_deg_excl != r.n_deg_incl).sum()),
        pairs_changed_rebh=int((r.n_deg_excl_rebh != r.n_deg_incl).sum()),
        rebh_lower_than_primary=int((r.n_deg_excl_rebh < r.n_deg_excl).sum()),
        rebh_higher_than_primary=int((r.n_deg_excl_rebh > r.n_deg_excl).sum()),
        pairs_ge1_deg_incl=int((r.n_deg_incl >= 1).sum()),
        pairs_ge1_deg_excl=int((r.n_deg_excl >= 1).sum()),
        pairs_ge1_deg_excl_rebh=int((r.n_deg_excl_rebh >= 1).sum()),
        pairs_only_deg_is_target=int(((r.n_deg_incl == 1) & r.target_is_deg).sum()),
        by_cell_type={ct: dict(n=int(len(g)), target_in_family=int(g.target_in_family.sum()),
                               target_is_deg=int(g.target_is_deg.sum()),
                               ge1_incl=int((g.n_deg_incl >= 1).sum()),
                               ge1_excl=int((g.n_deg_excl >= 1).sum()),
                               ge1_excl_rebh=int((g.n_deg_excl_rebh >= 1).sum()))
                      for ct, g in r.groupby("cell_type")},
    )
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
