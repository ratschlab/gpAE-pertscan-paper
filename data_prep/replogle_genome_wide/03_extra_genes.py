#!/usr/bin/env python3
"""Extra genes of the Replogle genome-wide redraw: the CRISPRi neighbour list resolved on the file.

Input list: replogle_genome_wide_excluded_genes.tsv, the 978-row list the labels exclude (976
flagged nearest neighbours + 2 own-target aliases, HSPA14 / TBCE; derived with the functions of
data_prep/replogle_essential/04_neighbour_genes.py, primary BH family 'flagged'; columns
perturbation, gene, gene_id, source, tss_dist_bp, z, adj_p, flag_column).
Kept: rows whose label is a target arm of the file of the pairs with at least 76 cells. Then, as
data_prep/replogle_essential/05_redraw_own_target.py resolves the Replogle essential list:
  - the gene must be a var gene, and its var gene_ids must equal the row's gene_id (refused
    otherwise);
  - a gene equal to the label itself is dropped (the own target is redrawn anyway);
  - control / non-targeting-element labels and duplicate (label, gene) rows are refused;
    flag_column must be 'flagged' throughout.
Rows of labels with 40-75 cells (tested by the labels, not in the model input) are left out and
listed. Writes <out> (same columns, input order; 888 rows on the published file) and <out>.md5 (GNU
md5sum format, relative name); refuses to overwrite.

Usage (from the repository root):
  python -m data_prep.replogle_genome_wide.03_extra_genes \
      --input <dir>/replogle_genome_wide_model_input_before_redraw.h5ad \
      --list data_prep/replogle_genome_wide/replogle_genome_wide_excluded_genes.tsv \
      --expect-list-md5 <its md5 in data_prep/inputs.tsv> \
      --out <dir>/replogle_genome_wide_redraw_extra_genes.tsv
"""
import argparse
import hashlib
import os
import sys

import h5py
import pandas as pd

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

CONTROL, NULL_PREFIX = "control", "NTCelem_"
COLS = ["perturbation", "gene", "gene_id", "source", "tss_dist_bp", "z", "adj_p", "flag_column"]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", dest="frozen", required=True,
                    help="the model input before the redraw (step 02)")
    ap.add_argument("--list", required=True)
    ap.add_argument("--expect-list-md5", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for p in (a.out, a.out + ".md5"):
        if os.path.exists(p):
            sys.exit(f"FATAL: {p} exists -- refusing to overwrite")
    if md5(a.list) != a.expect_list_md5:
        sys.exit(f"FATAL: {a.list} md5 {md5(a.list)} != {a.expect_list_md5}")
    t = pd.read_csv(a.list, sep="\t", dtype=str, keep_default_na=False)
    if list(t.columns) != COLS:
        sys.exit(f"FATAL: list columns {list(t.columns)} != {COLS}")
    if (set(t["flag_column"]) != {"flagged"}
        or not set(t["source"]) <= {"neighbour", "own_target_alias"}):
        sys.exit(f"FATAL: flag_column {sorted(set(t['flag_column']))} / source "
                 f"{sorted(set(t['source']))}")
    if t.duplicated(["perturbation", "gene"]).any():
        sys.exit("FATAL: duplicate (perturbation, gene) rows")
    bad = t[(t["perturbation"] == CONTROL) | t["perturbation"].str.startswith(NULL_PREFIX)]
    if len(bad):
        sys.exit(f"FATAL: control / null-arm labels in the list: "
                 f"{bad['perturbation'].tolist()[:5]}")
    with h5py.File(a.frozen, "r") as h:
        lab = pd.Series(read_elem(h["obs"]["perturbation"])).astype(str)
        var = read_elem(h["var"])
    labels = set(lab) - {CONTROL}
    labels = {x for x in labels if not x.startswith(NULL_PREFIX)}
    vid = var["gene_ids"].astype(str)
    if vid.duplicated().any():
        sys.exit("FATAL: var gene_ids not unique")
    inl = t["perturbation"].isin(labels)
    out_lab = t.loc[~inl, "perturbation"].unique()
    keep, drop = [], []
    for r in t[inl].itertuples(index=False):
        if r.gene not in var.index:
            drop.append((r.perturbation, r.gene, "not a var gene"))
            continue
        if vid[r.gene] != r.gene_id:
            sys.exit(f"FATAL: {r.perturbation} -> {r.gene}: list gene_id {r.gene_id} != var "
                     f"gene_ids {vid[r.gene]}")
        if r.gene == r.perturbation:
            drop.append((r.perturbation, r.gene, "the label's own target"))
            continue
        keep.append(r)
    res = pd.DataFrame(keep, columns=COLS)
    res.to_csv(a.out, sep="\t", index=False)
    with open(a.out + ".md5", "w") as fh:
        fh.write(f"{md5(a.out)}  {os.path.basename(a.out)}\n")
    print(f"[extra] list {len(t)} rows ({(t.source == 'neighbour').sum()} neighbours, "
          f"{(t.source == 'own_target_alias').sum()} aliases); file {len(labels):,} target labels")
    print(f"[extra] kept {len(res)} rows on {res.perturbation.nunique()} labels "
          f"({(res.source == 'neighbour').sum()} "
          f"neighbours, {(res.source == 'own_target_alias').sum()} aliases)")
    print(f"[extra] list labels not in the model input (40-75 cells): {len(out_lab)} "
          f"{sorted(out_lab)[:20]}")
    print(f"[extra] dropped on the model input's labels: {len(drop)} {drop[:10]}")
    print(f"[extra] wrote {a.out} md5 {md5(a.out)}")


if __name__ == "__main__":
    main()
