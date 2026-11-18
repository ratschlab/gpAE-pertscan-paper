#!/usr/bin/env python3
"""Tier table of one label set from per-pair counts, by the rule of tier_rule.py.

tier_rule.py reads the benchmark data object and one gene-test table per pair. This script reads
the same quantities from small tables instead:

  universe  the non-control pairs with at least 76 cells in the cell counts of the label run
            (pertscan stats/cell_counts.tsv); the label input and the benchmark data object hold
            the same cells for these pairs
  ed        pertscan qval_l2_sam < 0.05 (significance/pval_df_<partition>.tsv)
  n_deg     the pair's Wilcoxon DEG count with the own target counted (a column of a per-pair DEG
            count table from labels/deg_counts/)
  tier      tier_rule.tier(ed, n_deg)

The output is sorted by partition and perturbation, as tier_rule.py writes it, with the columns of
tier_rule.SCHEMA, or the first seven of them with --short (the columns of the Shi table).

Example (Shi):
  python -m labels.tiers.tiers_from_counts --sig-dir labels/tables/shi/significance \\
      --cell-counts labels/tables/shi/stats/cell_counts_*.tsv \\
      --deg-counts labels/tables/shi/deg_counts.tsv --count-column n_deg_incl --short \\
      --out shi_tiers.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from labels.tiers import tier_rule as R


def read_labels(sig_dir):
    """pertscan q per 'partition|perturbation' from the pval_df_*.tsv files of a folder."""
    q = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(Path(sig_dir).glob("pval_df_*.tsv"))])
    if "cell_type" not in q.columns:
        sys.exit("FATAL: pertscan output has no 'cell_type' column")
    q = q.set_index(q.cell_type.astype(str) + "|" + q.perturbation.astype(str))["qval_l2_sam"]
    if q.index.duplicated().any():
        sys.exit("FATAL: duplicated (cell_type, perturbation) rows in the pertscan output")
    return q


def read_universe(cell_count_files, control):
    """Non-control pairs with at least R.MIN_PAIR cells, sorted by partition and perturbation."""
    c = pd.concat([pd.read_csv(p, sep="\t") for p in cell_count_files])
    c = c[c.perturbation.astype(str) != control]
    c = c.rename(columns={"cell_type": "ct", "perturbation": "pert", "n_pert_cells": "n_cells"})
    c["ct"], c["pert"] = c.ct.astype(str), c.pert.astype(str)
    if c.duplicated(["ct", "pert"]).any():
        sys.exit("FATAL: a pair appears in more than one cell-count table")
    c = c[c.n_cells >= R.MIN_PAIR]
    return c.sort_values(["ct", "pert"]).reset_index(drop=True)[["ct", "pert", "n_cells"]]


def read_counts(path, count_column, partition):
    """n_deg per 'partition|perturbation' from a per-pair DEG count table."""
    d = pd.read_csv(path, sep="\t")
    if "cell_type" in d.columns:
        ct = d.cell_type.astype(str)
    elif partition is not None:
        ct = pd.Series(partition, index=d.index)
    else:
        sys.exit(f"FATAL: {path} has no cell_type column; give --partition")
    n = pd.Series(d[count_column].to_numpy(), index=ct + "|" + d.perturbation.astype(str))
    if n.index.duplicated().any():
        sys.exit(f"FATAL: duplicated pairs in {path}")
    return n


def build(sig_dir, cell_count_files, deg_counts, count_column, null_prefix=None,
          control="control", partition=None):
    uni = read_universe(cell_count_files, control)
    q = read_labels(sig_dir)
    n = read_counts(deg_counts, count_column, partition)
    rows, missing_q, missing_n = [], [], []
    for r in uni.itertuples(index=False):
        pk = f"{r.ct}|{r.pert}"
        if pk not in q.index or pd.isna(q[pk]):
            missing_q.append(pk)
            continue
        if pk not in n.index or pd.isna(n[pk]):
            missing_n.append(pk)
            continue
        ed = bool(q[pk] < R.Q_ED)
        n_deg = int(n[pk])
        inter = bool(null_prefix) and str(r.pert).startswith(null_prefix)
        rows.append(dict(pair_key=pk, ct=r.ct, pert=r.pert, ed=ed, n_deg=n_deg,
                         qval_l2_sam=float(q[pk]), tier=R.tier(ed, n_deg), n_cells=int(r.n_cells),
                         intergenic=inter))
    if missing_q or missing_n:
        sys.exit(f"FATAL: {len(missing_q)} universe pairs without a pertscan q "
                 f"(e.g. {missing_q[:5]}), {len(missing_n)} without a DEG count "
                 f"(e.g. {missing_n[:5]})")
    return pd.DataFrame(rows, columns=R.SCHEMA)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sig-dir", required=True, help="pertscan significance folder (pval_df_*.tsv)")
    ap.add_argument("--cell-counts", required=True, nargs="+",
                    help="pertscan cell_counts.tsv of the label run (one per run)")
    ap.add_argument("--deg-counts", required=True, help="per-pair DEG count table (TSV)")
    ap.add_argument("--count-column", required=True,
                    help="column of --deg-counts with the DEG count, own target counted")
    ap.add_argument("--partition", default=None,
                    help="partition of every row when --deg-counts has no cell_type column")
    ap.add_argument("--null-prefix", default=None,
                    help="label prefix of the true-negative perturbations (intergenic column)")
    ap.add_argument("--control", default="control")
    ap.add_argument("--short", action="store_true",
                    help="write the first seven columns only (pair_key ... tier)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists():
        sys.exit(f"FATAL: {a.out} exists -- refusing to overwrite")
    t = build(a.sig_dir, a.cell_counts, a.deg_counts, a.count_column, a.null_prefix, a.control,
              a.partition)
    cols = R.SCHEMA[:7] if a.short else R.SCHEMA
    t[cols].to_csv(a.out, index=False)
    c = t.tier.value_counts().reindex(["WEAK", "MID", "STRONG", "ND"], fill_value=0)
    print(f"{len(t):,} pairs, {int(t.ed.sum()):,} ED -> {a.out}; "
          + ", ".join(f"{k} {int(v):,}" for k, v in c.items()))
    print(f"[provenance] md5 {R.md5(a.out)}  {a.out}")


if __name__ == "__main__":
    main()
