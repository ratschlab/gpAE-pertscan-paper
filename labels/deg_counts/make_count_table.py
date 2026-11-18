#!/usr/bin/env python3
"""Headerless <path><TAB><n_deg> table of a folder of per-pair gene-test tables.

n_deg is the number of genes with wilcox_qval < --q (0.05) in each baseline_<partition>__<pert>.csv
of --deg-dir (the output of gene_tests.py), the own target counted. The table is the input of
recount_without_target.py. Shi and Frangieh had such a table from their gene-test runs; for
Santinha it was made with this script, so the recount's check of the stored counts is
self-referential for Santinha.

Example:
  python -m labels.deg_counts.make_count_table --deg-dir gene_tests/santinha/none \\
      --out santinha_deg_counts_with_target.tsv
"""
import argparse
import glob
import os
import sys

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deg-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q", type=float, default=0.05)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"refusing: {a.out} exists")
    files = sorted(glob.glob(os.path.join(a.deg_dir, "baseline_*__*.csv")))
    rows = []
    for f in files:
        d = pd.read_csv(f, usecols=["wilcox_qval"])
        rows.append((f, int((d.wilcox_qval < a.q).sum())))
    pd.DataFrame(rows).to_csv(a.out, sep="\t", header=False, index=False)
    print(f"{len(rows)} files -> {a.out}")


if __name__ == "__main__":
    main()
