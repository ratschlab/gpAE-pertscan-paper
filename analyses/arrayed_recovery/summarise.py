#!/usr/bin/env python3
"""Recovery of Santinha's arrayed reference genes: the source data of Fig. 5b and Supplementary
Fig. 5a, 5b, and the gene counts and list depths printed in the main text and the caption.

The reference set of a combination (Dgcr14, Dgcr8, Gnb1l x three cell types; Ufd1l has no arrayed
data) holds the genes with edgeR FDR < 0.05 and |log2FC| > 0.5 in the arrayed experiments. Each
test's cutoff is a matched 10% empirical FDR per combination (recovery.py). gpAE-Welch uses
gpAE-NB (Fig. 5b, Supplementary Fig. 5a) or gpAE-CRPS (Supplementary Fig. 5b) with five training
seeds; Welch and Wilcoxon do not depend on the seed.

Outputs (--out-dir):
  fig5b.tsv           per combination and backbone: reference genes recovered at the matched
                      cutoff; gpAE-Welch as mean, min, max and per seed, Welch and Wilcoxon.
  supp_fig5a.tsv,     per combination and list depth N: the share (%) of a test's top N genes
  supp_fig5b.tsv      that are reference genes (gpAE-Welch: mean, min and max over the seeds).
  supp_fig5_depth.tsv per panel, combination and test: the list depth at the matched cutoff.
  text_numbers.tsv    the recovered genes summed over the nine combinations (main text), the
                      depths beyond 500 genes listed in the caption of Supplementary Fig. 5, and
                      the numbers of null pairs and combinations.

Inputs (inputs.tsv): per_combo.tsv and summary.tsv (recovery.py --tptn, run labels
<backbone>_s<seed>, nbvae = gpAE-NB, crps = gpAE-CRPS), curves.tsv and depth_10fdr.tsv
(precision_curves.py).

Example (from the repository root):
    python -m analyses.arrayed_recovery.summarise --inputs <deposit root> --out-dir arrayed_out
"""
import argparse
import os

import pandas as pd

from analyses.common.deposit import Inputs

FOLDER = os.path.dirname(os.path.abspath(__file__))
PER_COMBO = "analyses/arrayed_recovery/per_combo.tsv"
SUMMARY = "analyses/arrayed_recovery/summary.tsv"
CURVES = "analyses/arrayed_recovery/curves.tsv"
DEPTH = "analyses/arrayed_recovery/depth_10fdr.tsv"

CT_ORDER = ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"]
GENE_ORDER = ["Dgcr14", "Dgcr8", "Gnb1l"]
BACKBONES = {"nbvae": "gpAE-NB", "crps": "gpAE-CRPS"}
PANELS = {"nbvae": "a", "crps": "b"}
TESTS = {"ours": "gpAE-Welch", "welch": "Welch", "wilcox": "Wilcoxon"}
CT_SHORT = {"Deep_layer_neurons": "Deep", "Interneurons": "Inter", "Supp_layer_neurons": "Supp"}
AXIS_MAX = 500          # the precision panels show N <= 500


def recovered(per_combo, bb_code):
    """Fig. 5b: per combination, strong reference genes recovered at the combination's matched
    cutoff (rec_combo_threshold): gpAE-Welch over the five seeds, Welch and Wilcoxon (checked to
    be the same in every seed)"""
    p = per_combo[per_combo.truth == "strong"].copy()
    p["bb"] = p.run.str.split("_").str[0]
    p = p[p.bb == bb_code]
    assert p.run.nunique() == 5, p.run.unique()
    rows = []
    for ct in CT_ORDER:
        for g in GENE_ORDER:
            q = p[(p.cell_type == ct) & (p.perturbation == g)]
            o = q[q.method == "ours"].rec_combo_threshold
            assert len(o) == 5
            r = dict(cell_type=ct, perturbation=g, n_truth=int(q.n_truth.iloc[0]),
                     gpae_welch_mean=o.mean(), gpae_welch_min=o.min(), gpae_welch_max=o.max(),
                     gpae_welch_seeds=";".join(str(int(v)) for v in o))
            for m, name in (("welch", "welch"), ("wilcox", "wilcoxon")):
                v = q[q.method == m].rec_combo_threshold.unique()
                if len(v) != 1:
                    raise ValueError(f"{ct} {g} {m}: differs between seeds: {v}")
                r[name] = float(v[0])
            rows.append(r)
    return pd.DataFrame(rows).assign(backbone=BACKBONES[bb_code])


def precision_panel(curves, bb):
    """Supplementary Fig. 5a or b: precision at depth N per combination; gpAE-Welch as mean, min
    and max over the seeds, Welch and Wilcoxon once"""
    rows = []
    for ct in CT_ORDER:
        for g in GENE_ORDER:
            c = curves[(curves.cell_type == ct) & (curves.perturbation == g)]
            o = c[(c.method == "ours") & (c.backbone == bb)].pivot_table(
                index="N", columns="seed", values="precision")
            assert o.shape[1] == 5, (ct, g, o.shape)
            t = pd.DataFrame({"cell_type": ct, "perturbation": g, "n_truth": int(c.n_truth.iloc[0]),
                              "N": o.index, "gpae_welch_mean": o.mean(axis=1).values,
                              "gpae_welch_min": o.min(axis=1).values,
                              "gpae_welch_max": o.max(axis=1).values})
            for m, name in (("welch", "welch"), ("wilcox", "wilcoxon")):
                b = c[c.method == m].sort_values("N")
                assert len(b) == len(t) and (b.N.values == t.N.values).all(), (ct, g, m)
                t[name] = b.precision.values
            rows.append(t)
    return pd.concat(rows, ignore_index=True)


def depth_table(depth):
    """the dotted lines of Supplementary Fig. 5: depth at the matched cutoff (gpAE-Welch: mean
    over the seeds of the panel's backbone)"""
    rows = []
    for bb, panel in PANELS.items():
        for ct in CT_ORDER:
            for g in GENE_ORDER:
                d = depth[(depth.cell_type == ct) & (depth.perturbation == g)]
                for m, name in TESTS.items():
                    v = d[(d.method == m) & ((d.backbone == bb) if m == "ours" else True)]
                    rows.append(dict(panel=panel, backbone=BACKBONES[bb], cell_type=ct,
                                     perturbation=g, test=name, depth_10fdr=v.depth_10fdr.mean(),
                                     n_values=len(v)))
    return pd.DataFrame(rows)


def text_numbers(fig5b, depth, summary):
    rows = []
    nb, crps = (fig5b[fig5b.backbone == b] for b in ("gpAE-NB", "gpAE-CRPS"))
    for label, value, printed in (("gpAE-Welch (gpAE-NB), sum of the five-seed means",
                                   nb.gpae_welch_mean.sum(), 484),
                                  ("Welch", nb.welch.sum(), 350),
                                  ("Wilcoxon", nb.wilcoxon.sum(), 351),
                                  ("gpAE-Welch (gpAE-CRPS), sum of the five-seed means",
                                   crps.gpae_welch_mean.sum(), 510)):
        rows.append(dict(item="Main text; Fig. 5b" + ("" if "CRPS" not in label
                                                      else "; Supplementary Fig. 5b"),
                         quantity=f"reference genes recovered at matched 10% empirical FDR, "
                                  f"summed over the {len(nb)} combinations, {label} "
                                  f"(printed: {printed})", value=value))
    s = summary[(summary.truth == "strong") & (summary.method == "ours")]
    for col, label in (("n_neg", "pairs with no reported effect (the null of the empirical FDR)"),
                       ("n_combos", "perturbation x cell type combinations with arrayed data")):
        if s[col].nunique() != 1:
            raise ValueError(f"{col} differs between runs")
        rows.append(dict(item="Main text; Fig. 5b", quantity=label, value=int(s[col].iloc[0])))
    for _, r in depth[depth.depth_10fdr > AXIS_MAX].iterrows():
        rows.append(dict(item=f"Supplementary Fig. 5{r.panel} caption",
                         quantity=f"list depth beyond {AXIS_MAX} genes at matched 10% empirical "
                                  f"FDR, {r.test}, {r.perturbation}-{CT_SHORT[r.cell_type]}"
                                  + (" (mean over seeds)" if r.test == "gpAE-Welch" else ""),
                         value=r.depth_10fdr))
    return pd.DataFrame(rows, dtype=object)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    per_combo = pd.read_csv(inp.path(PER_COMBO), sep="\t")
    summary = pd.read_csv(inp.path(SUMMARY), sep="\t")
    curves = pd.read_csv(inp.path(CURVES), sep="\t", dtype={"seed": str})
    depth = pd.read_csv(inp.path(DEPTH), sep="\t", dtype={"seed": str})
    fig5b = pd.concat([recovered(per_combo, bb) for bb in BACKBONES])
    dep = depth_table(depth)
    os.makedirs(a.out_dir, exist_ok=True)
    fig5b.to_csv(os.path.join(a.out_dir, "fig5b.tsv"), sep="\t", index=False)
    for bb, panel in PANELS.items():
        precision_panel(curves, bb).to_csv(os.path.join(a.out_dir, f"supp_fig5{panel}.tsv"),
                                           sep="\t", index=False)
    dep.to_csv(os.path.join(a.out_dir, "supp_fig5_depth.tsv"), sep="\t", index=False)
    tn = text_numbers(fig5b, dep, summary)
    tn.to_csv(os.path.join(a.out_dir, "text_numbers.tsv"), sep="\t", index=False)
    print(tn.to_string(index=False))
    print(f"[arrayed_recovery] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
