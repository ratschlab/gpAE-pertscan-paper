#!/usr/bin/env python3
"""Composition shift in Santinha: the source data of Fig. 5d, of the gpAE-Welch rows of Extended
Data Fig. 5c and of the design numbers printed in the Methods and the captions.

score.py tests each 150-cell pseudo-perturbation against the 1,077 comparison controls (Benjamini-
Hochberg over all genes of an arm, a call is q < 0.05). Per test and Interneuron level (5% to 95%),
this script takes the mean, min and max over the replicate arms (3 without an effect, 2 positive)
and, for gpAE-Welch, over the three training seeds: the genes called on the arms without an effect
(Fig. 5d, left; all false positives) and the average precision of the planted programme's 100
genes on the positive arms (Fig. 5d, right). Drawn tests: gpAE-Welch (matched), Welch
(unweighted_s0), Welch (eBayes) (welch_ebayes) and Wilcoxon (wilcoxon); labelled_only is scored
but not drawn. Extended Data Fig. 5c draws the gpAE-Welch numbers next to Mixscape + Wilcoxon
(analyses/mixscape_tests/). Its table here holds every test without Mixscape and adds the positive
arms' TPR and other genes called.

Design numbers come from the build tables of build_dataset.py: the comparison controls and their
Interneuron share (the dashed line of Fig. 5d and Extended Data Fig. 5c), the pseudo-perturbations,
the planted program and the planted cells per positive arm (the dotted line of Extended Data
Fig. 5c).

Inputs (inputs.tsv): per_arm_tests.tsv (score.py), arms.tsv, cells.tsv.gz and programme.tsv
(build_dataset.py).
Outputs (--out-dir): fig5d.tsv, ed_fig5c_without_mixscape.tsv, text_numbers.tsv.

Example (from the repository root):
    python -m analyses.composition_shift.summarise --inputs <deposit root> \\
        --out-dir composition_shift_out
"""
import argparse
import os

import pandas as pd

from analyses.common.deposit import Inputs

FOLDER = os.path.dirname(os.path.abspath(__file__))
TESTS_TABLE = "analyses/composition_shift/per_arm_tests.tsv"
ARMS = "analyses/composition_shift/arms.tsv"
CELLS = "analyses/composition_shift/cells.tsv.gz"
PROGRAMME = "analyses/composition_shift/programme.tsv"

# the tests drawn in Fig. 5d, with their names in the figure
DRAWN = {"matched": "gpAE-Welch", "unweighted_s0": "Welch", "welch_ebayes": "Welch (eBayes)",
         "wilcoxon": "Wilcoxon"}
QUANTITY = {"null": ("n_called", "genes called (no-effect arms)"),
            "prog": ("ap", "planted-gene AP (positive arms)")}


def read_tsv(path):
    # the arm kind "null" must stay a string
    return pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""])


def level_stats(per, kind, value):
    """mean, min, max and number of values per test and Interneuron level over the arms of one
    kind (and over seeds, where a test has them)"""
    d = per[per.kind == kind].copy()
    s = d.groupby(["test", "f_inter"])[value].agg(["mean", "min", "max", "count"]).reset_index()
    s["share"] = 100 * s.f_inter
    s["tv"] = s.f_inter.map(d.groupby("f_inter").tv.first())
    return s


def fig5d_table(per):
    """Fig. 5d: the drawn tests; left, genes called on no-effect arms; right, AP on positive arms"""
    parts = []
    for kind, (value, outcome) in QUANTITY.items():
        s = level_stats(per, kind, value)
        s = s[s.test.isin(DRAWN)]
        s.insert(0, "panel", "left" if kind == "null" else "right")
        s.insert(1, "outcome", outcome)
        s.insert(3, "label", s.test.map(DRAWN))
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def by_level(per):
    """Extended Data Fig. 5c, the tests without Mixscape (drawn: gpAE-Welch): per test, kind of
    arm and level, the genes called (no-effect arms) or the AP (positive arms), with TPR and other
    calls"""
    allt = per[per.test.isin(DRAWN)].copy()
    rows = []
    for (test, kind, f), g in allt.groupby(["test", "kind", "f_inter"]):
        val = g.n_called if kind == "null" else g.ap
        r = dict(test=test, kind=kind, f_inter=f, share=100 * f, tv=g.tv.iloc[0],
                 tv_signed=g.tv_signed.iloc[0], n=len(g), mean=float(val.mean()),
                 min=float(val.min()), max=float(val.max()), outcome=QUANTITY[kind][1])
        if kind == "prog":
            r.update(tpr_mean=float(g.tpr.mean()), other_called_mean=float(g.other_called.mean()))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["kind"] = out.kind.map({"null": "no_effect", "prog": "positive"})
    return out


def design_numbers(arms, cells, programme, per):
    ctrl = cells[cells.arm == "control"]
    n_inter = int((ctrl.sub_type == "Interneurons").sum())
    size = arms[[c for c in arms.columns if c.startswith("n_") and c != "n_penetrant"]].sum(axis=1)
    per_level = arms.groupby(["f_inter_target", "kind"]).size().unstack()
    pos = arms[arms.kind == "prog"]
    if size.nunique() != 1 or per_level.nunique().max() != 1 or pos.n_penetrant.nunique() != 1:
        raise ValueError("the design is not balanced")
    seeds = sorted(per.seed.dropna().astype(int).unique())
    rows = [
        ("Fig. 5d; Extended Data Fig. 5c; Methods",
         "Interneuron share of the comparison controls, % (printed: 35%)",
         100 * n_inter / len(ctrl)),
        ("Methods", "comparison control cells", len(ctrl)),
        ("Methods", "comparison control cells that are Interneurons", n_inter),
        ("Fig. 5d; Methods", "cells per pseudo-perturbation", int(size.iloc[0])),
        ("Methods", "Interneuron share of the pseudo-perturbations, lowest level, % (printed: 5%)",
         100 * arms.f_inter_target.min()),
        ("Methods", "Interneuron share of the pseudo-perturbations, highest level, % "
                    "(printed: 95%)", 100 * arms.f_inter_target.max()),
        ("Methods", "Interneuron levels", len(per_level)),
        ("Methods", "pseudo-perturbations per level without an effect",
         int(per_level["null"].iloc[0])),
        ("Methods", "pseudo-perturbations per level with the planted programme",
         int(per_level["prog"].iloc[0])),
        ("Fig. 5d; Methods", "genes of the planted programme", len(programme)),
        ("Methods", "|log2FC| of the planted programme", float(programme.log2fc.abs().max())),
        ("Methods", "share of a positive pseudo-perturbation's cells carrying the programme",
         int(pos.n_penetrant.iloc[0]) / int(size.iloc[0])),
        ("Extended Data Fig. 5c", "planted cells per positive pseudo-perturbation (dotted line)",
         int(pos.n_penetrant.iloc[0])),
        ("Fig. 5d; Methods", "training seeds of gpAE-Welch", len(seeds)),
    ]
    if programme.log2fc.abs().nunique() != 1:
        raise ValueError("the programme's genes differ in |log2FC|")
    return pd.DataFrame(rows, columns=["item", "quantity", "value"], dtype=object)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    per = read_tsv(inp.path(TESTS_TABLE))
    arms = read_tsv(inp.path(ARMS))
    cells = pd.read_csv(inp.path(CELLS), sep="\t")
    programme = pd.read_csv(inp.path(PROGRAMME), sep="\t")
    os.makedirs(a.out_dir, exist_ok=True)
    fig5d_table(per).to_csv(os.path.join(a.out_dir, "fig5d.tsv"), sep="\t", index=False)
    by_level(per).to_csv(os.path.join(a.out_dir, "ed_fig5c_without_mixscape.tsv"), sep="\t",
                         index=False)
    tn = design_numbers(arms, cells, programme, per)
    tn.to_csv(os.path.join(a.out_dir, "text_numbers.tsv"), sep="\t", index=False)
    print(tn.to_string(index=False))
    print(f"[composition_shift] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
