#!/usr/bin/env python3
"""Supplementary Table 2: the tiers of every dataset.

  part a  the 12 arrayed-validated Santinha pairs (Santinha's positives): cell type, perturbation,
          Wilcoxon DEG count, tier, perturbed cells, control cells of the cell type, pertscan call
  part b  pairs per tier, every dataset and partition: pairs, positives, STRONG / MID / WEAK and
          negatives (ND). The printed table shows the rows of partition 'all'.

Every number is read from the tier tables of labels/tables/ (built by the scripts of this folder)
and the cell counts of the Santinha label run. The script checks the tier rule on every table.

Writes one TSV with a 'section' column (santinha_validated_pair, tier_counts). The printed table
writes the tiers in lower case, 'Sup. layer' as 'Superficial layer' and the positive label in
lower case.

Example (from the repository root; the defaults are the shipped tables):
  python -m labels.tiers.supp_table_2 --out supp_table_2.tsv
"""
import argparse
import os
import sys

import pandas as pd

from labels.tiers.tier_rule import STRONG_MIN, WEAK_MAX

T = "labels/tables"
DEFAULT_TIERS = [("Shi", f"{T}/shi/tiers.csv"),
                 ("Santinha", f"{T}/santinha/tiers_detail.csv"),
                 ("Frangieh", f"{T}/frangieh/tiers.csv"),
                 ("Replogle essential", f"{T}/replogle_essential/tiers.csv"),
                 ("Replogle genome-wide", f"{T}/replogle_genome_wide/tiers_detail.csv")]
POS_LABEL = {"Shi": "PertScan ED", "Santinha": "arrayed-validated", "Frangieh": "PertScan ED",
             "Replogle essential": "PertScan ED", "Replogle genome-wide": "PertScan ED"}
CELLTYPE_DISPLAY = {"005 L4-5 IT CTX Glut": "L4-5 IT CTX", "052 Pvalb Gaba": "Pvalb",
                    "151 TH Prkcd Grin2c Glut": "TH Prkcd",
                    "Deep_layer_neurons": "Deep layer", "Supp_layer_neurons": "Sup. layer",
                    "Interneurons": "Interneurons"}
PARTITION_DISPLAY = {**CELLTYPE_DISPLAY, "untreated": "untreated", "IFNg": "IFN-γ",
                     "coculture": "co-culture", "K562": "K562"}
TIER_ORDER = ["STRONG", "MID", "WEAK"]


def rule(n):
    return "WEAK" if n <= WEAK_MAX else ("MID" if n < STRONG_MIN else "STRONG")


def santinha_pairs(detail, cell_counts, validated):
    """The 12 validated Santinha pairs, sorted by tier and DEG count, with perturbed and control
    cells from the cell counts of the label run."""
    d = pd.read_csv(detail)
    v = pd.read_csv(validated)
    c = pd.read_csv(cell_counts, sep="\t")
    ctrl = c[c.perturbation == "control"].set_index("cell_type").n_pert_cells
    cnt = c[c.perturbation != "control"].assign(n_ctrl_cells=lambda x: x.cell_type.map(ctrl))
    d = d.merge(cnt, left_on=["ct", "pert"], right_on=["cell_type", "perturbation"], how="left",
                validate="one_to_one")
    d = d.merge(v.rename(columns={"ed": "validated"}), on=["cell_type", "perturbation"],
                how="left", validate="one_to_one")
    assert len(d) == 84 and d.n_pert_cells.notna().all() and d.validated.notna().all()
    assert (d.n_cells == d.n_pert_cells).all(), "detail n_cells != label-run n_pert_cells"
    assert (d.ed == d.validated.astype(bool)).all() and d.ed.sum() == 12, \
        "positives != arrayed-validated set"
    pos = d[d.ed].copy()
    assert (pos.tier == pos.n_deg.map(rule)).all() and (d[~d.ed].tier == "ND").all(), "tier rule"
    assert (pos.n_deg == pos.n_deg_excl_target).all() and not pos.target_is_deg.any()
    pos["order"] = pos.tier.map(TIER_ORDER.index) * 10000 - pos.n_deg
    return pos.sort_values("order"), d


def tier_counts(tier_files):
    rows = []
    for ds, p in tier_files:
        t = pd.read_csv(p)
        pos = t.ed.astype(bool)
        assert ((t.tier == "ND") == ~pos).all()
        assert (t[pos].tier == t[pos].n_deg.map(rule)).all(), f"{ds}: tier rule"
        for part, g in [("all", t)] + sorted(t.groupby("ct"), key=lambda x: str(x[0])):
            r = dict(dataset=ds, partition=PARTITION_DISPLAY.get(part, part),
                     positive_label=POS_LABEL[ds],
                     pairs=len(g), positives=int((g.tier != "ND").sum()),
                     **{k: int((g.tier == k).sum()) for k in TIER_ORDER},
                     ND=int((g.tier == "ND").sum()), source=p)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for ds, p in DEFAULT_TIERS:
        ap.add_argument("--" + ds.lower().replace(" ", "-"), default=p,
                        help=f"tier table of {ds} (default {p})")
    ap.add_argument("--santinha-cell-counts", default=f"{T}/santinha/stats/cell_counts.tsv")
    ap.add_argument("--santinha-validated", default=f"{T}/santinha/validated_pairs.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists -- refusing to overwrite")
    files = [(ds, getattr(a, ds.lower().replace(" ", "_").replace("-", "_")))
             for ds, _ in DEFAULT_TIERS]
    detail = dict(files)["Santinha"]
    pairs, _ = santinha_pairs(detail, a.santinha_cell_counts, a.santinha_validated)
    counts = tier_counts(files)
    sa = pd.DataFrame(dict(section="santinha_validated_pair", dataset="Santinha",
                           partition=pairs.ct.map(lambda c: CELLTYPE_DISPLAY.get(c, c)),
                           perturbation=pairs.pert, tier=pairs.tier, n_deg=pairs.n_deg,
                           n_deg_excl_target=pairs.n_deg_excl_target, n_cells=pairs.n_cells,
                           n_ctrl_cells=pairs.n_ctrl_cells.astype(int),
                           pertscan_ed=pairs.pertscan_ed, pertscan_qval_l2_sam=pairs.qval_l2_sam,
                           source=detail + "; cell counts = " + a.santinha_cell_counts))
    sb = counts.assign(section="tier_counts")
    out = pd.concat([sa, sb], ignore_index=True)
    cols = ["section", "dataset", "partition", "perturbation", "tier", "n_deg",
            "n_deg_excl_target", "n_cells", "n_ctrl_cells", "pertscan_ed", "pertscan_qval_l2_sam",
            "positive_label", "pairs", "positives", "STRONG", "MID", "WEAK", "ND", "source"]
    for c in ("n_deg", "n_deg_excl_target", "n_cells", "n_ctrl_cells", "pairs", "positives",
              "STRONG", "MID", "WEAK", "ND"):
        out[c] = out[c].astype("Int64")
    out[cols].to_csv(a.out, sep="\t", index=False)
    print(counts[counts.partition == "all"].drop(columns="source").to_string(index=False))


if __name__ == "__main__":
    main()
