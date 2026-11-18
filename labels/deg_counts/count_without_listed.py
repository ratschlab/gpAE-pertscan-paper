#!/usr/bin/env python3
"""Wilcoxon DEG counts without the own target and the listed genes (Replogle genome-wide).

Reads the run folder of streaming_deg_counts.py (per_arm.tsv, genes.tsv and Q.npy, the per-gene
Benjamini-Hochberg q of every perturbation) and the excluded-gene list of the label run. For
every perturbation with listed genes:
  n_deg_excl_target_list  genes with q < 0.05 other than the own target and the listed genes
                          (q not re-adjusted)
  n_list_genes_deg        listed genes with q < 0.05
A perturbation without listed genes keeps n_deg_excl_target. Fig. 2b and Supplementary Table 10
use n_deg_excl_target_list.

Writes <out> (TSV): arm, n_deg, n_deg_excl_target, list_genes (comma-separated),
n_list_genes_deg, n_deg_excl_target_list.

Example:
  python -m labels.deg_counts.count_without_listed --run-dir de/replogle_genome_wide_<time> \\
      --list labels/tables/replogle_genome_wide/replogle_genome_wide_excluded_genes.tsv \\
      --out replogle_genome_wide_deg_counts.tsv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def count_without_listed(per_arm, genes, Q, lst):
    """per_arm, genes: tables of the run folder; Q: perturbations x genes (row order of per_arm);
    lst: the list (perturbation, gene). Returns the counts, indexed by arm."""
    arm_row = {x: i for i, x in enumerate(per_arm["arm"])}
    gnames = genes["gene"].astype(str).to_numpy()
    gpos = {g: i for i, g in enumerate(gnames)}
    G = len(gnames)
    lst = lst[lst["perturbation"].isin(arm_row) & lst["gene"].isin(gpos)]
    by_arm = lst.groupby("perturbation")["gene"].apply(list).to_dict()
    rows_x = []
    for arm, gl in by_arm.items():
        r = arm_row[arm]
        q = np.asarray(Q[r], dtype=np.float64)
        drop = [gpos[g] for g in gl] + ([gpos[arm]] if arm in gpos else [])
        keep = np.ones(G, bool)
        keep[drop] = False
        rows_x.append({"arm": arm, "list_genes": ",".join(gl),
                       "n_list_genes_deg": int((q[[gpos[g] for g in gl]] < 0.05).sum()),
                       "n_deg_excl_target_list": int((q[keep] < 0.05).sum())})
    xl = per_arm[["arm", "n_deg", "n_deg_excl_target"]].set_index("arm").join(
        pd.DataFrame(rows_x).set_index("arm") if rows_x else pd.DataFrame(), how="left")
    xl["n_deg_excl_target_list"] = (xl["n_deg_excl_target_list"].fillna(xl["n_deg_excl_target"])
                                    .astype(int))
    return xl


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True, help="run folder of streaming_deg_counts.py")
    ap.add_argument("--list", required=True, help="excluded-gene list (perturbation, gene)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing: {a.out} exists")
    run = Path(a.run_dir)
    per_arm = pd.read_csv(run / "per_arm.tsv", sep="\t", keep_default_na=False,
                          na_values=["", "nan", "NaN"])
    genes = pd.read_csv(run / "genes.tsv", sep="\t", index_col="position", keep_default_na=False)
    Q = np.load(run / "Q.npy", mmap_mode="r")
    lst = pd.read_csv(a.list, sep="\t")[["perturbation", "gene"]]
    xl = count_without_listed(per_arm, genes, Q, lst)
    xl.to_csv(a.out, sep="\t")
    print(f"{len(xl):,} perturbations, {int(xl.list_genes.notna().sum()):,} with listed genes; "
          f"{int((xl.n_list_genes_deg.fillna(0) > 0).sum()):,} with a listed gene that is a DEG "
          f"-> {a.out}")


if __name__ == "__main__":
    main()
