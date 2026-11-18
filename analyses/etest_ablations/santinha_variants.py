"""The E-test on Santinha with four PCA settings (Extended Data Fig. 2a): validated pairs called, AP
and AUROC.

Variants (same runner, same cells, 10,000 permutations, seed 57; BH and Holm over the 28
perturbations of a cell type):
  hvg_50    the default PCA of scanpy, which on the Santinha file uses only its 2,000
            var['highly_variable'] genes (the E-test columns of the pair table)
  hvg_100   the same at 100 PCs (runs santinha_<cell type>_allgenes_100pc_10k)
  all_50    PCA of all genes, 50 PCs (santinha_<cell type>_allgenesPCA_50pc_10k; --pca-mask-var
  none)
  all_100   PCA of all genes, 100 PCs (santinha_<cell type>_allgenesPCA_100pc_10k)
Compared with pertscan (8 of 12) and the shared-space ablation (energy; 50 PCs 4 of 12, 100 PCs
with the own target excluded 7 of 12). Writes santinha_variants_summary.tsv and
santinha_variants_per_pair.tsv into --out.

    python -m analyses.etest_ablations.santinha_variants --runs etest \
        --pairs fig1e_santinha_pairs.tsv --out .
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

RES = SANT = OUTD = None      # set by main()
CTS = ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"]
RUNS = {"hvg_100": ("allgenes_100pc_10k", 100, "default"), "all_50": ("allgenesPCA_50pc_10k", 50,
        "none"),
        "all_100": ("allgenesPCA_100pc_10k", 100, "none")}


def load(tag):
    sub, npc, mask = RUNS[tag]
    parts = []
    for ct in CTS:
        d = os.path.join(RES, f"santinha_{ct}_{sub}")
        if not os.path.exists(os.path.join(d, "etest_results.tsv")):
            return None
        m = json.load(open(os.path.join(d, "meta.json")))
        assert m["n_pcs"] == npc and m["runs"] == 10000, m
        if mask == "none":
            assert m["pca_mask_var"] == "none" and m["hv_column_present"] and m[
                    "n_genes_pca"] > 2000, m
        r = pd.read_csv(os.path.join(d, "etest_results.tsv"), sep="\t")
        r = r[r.perturbation != m["control_condition"]]
        parts.append(r.assign(cell_type=ct)[["cell_type", "perturbation", "edist", "pvalue"]])
    return pd.concat(parts).rename(columns={"edist": f"edist_{tag}", "pvalue": f"p_{tag}"})


def main():
    global RES, SANT, OUTD
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True,
                    help="folder of the E-test runs santinha_<cell type>_<setting>/")
    ap.add_argument("--pairs", required=True,
                    help="the Santinha pair table (fig1e_santinha_pairs.tsv)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    RES, SANT, OUTD = a.runs, a.pairs, a.out
    os.makedirs(OUTD, exist_ok=True)
    d = pd.read_csv(SANT, sep="\t")
    d = d.rename(columns={"etest_p": "p_hvg_50", "etest_edist": "edist_hvg_50"})
    have = ["hvg_50"]
    for tag in RUNS:
        r = load(tag)
        if r is None:
            print(f"[{tag}] not complete")
            continue
        d = d.merge(r, on=["cell_type", "perturbation"], how="left")
        assert d[f"p_{tag}"].notna().all()
        have.append(tag)
    rows = []
    y = d.validated.values.astype(bool)
    for tag in have:
        d[f"q_bh_{tag}"] = np.nan
        d[f"q_holm_{tag}"] = np.nan
        for ct, idx in d.groupby("cell_type").groups.items():
            p = d.loc[idx, f"p_{tag}"].values
            d.loc[idx, f"q_bh_{tag}"] = multipletests(p, method="fdr_bh")[1]
            d.loc[idx, f"q_holm_{tag}"] = multipletests(p, method="holm")[1]
        bh, holm = d[f"q_bh_{tag}"] < 0.05, d[f"q_holm_{tag}"] < 0.05
        s = -np.log10(d[f"p_{tag}"].values)
        rows.append(dict(variant=tag, validated_bh=int((bh & y).sum()), nonvalidated_bh=int((bh
                & ~y).sum()),
                         validated_holm=int((holm & y).sum()), nonvalidated_holm=int((holm
                                 & ~y).sum()),
                         ap=average_precision_score(y, s), auroc=roc_auc_score(y, s),
                         ap_edist=average_precision_score(y, d[f"edist_{tag}"]),
                         calls_bh=", ".join(f"{c.split('_')[0]} {g}" for c, g in
                                            d.loc[bh & y, ["cell_type", "perturbation"]].values)))
    for name, col in [("sharedPCA_50", "sharedpca50_energy_q"), ("sharedPCA_100tx",
            "sharedpca100tx_energy_q"),
                      ("PertScan", "pertscan_q")]:
        c = d[col] < 0.05
        rows.append(dict(variant=name, validated_bh=int((c & y).sum()), nonvalidated_bh=int((c
                & ~y).sum())))
    out = pd.DataFrame(rows)
    # nesting of the all-gene E-test inside the PertScan family
    for tag in have:
        e = d[f"q_bh_{tag}"] < 0.05
        for name, col in [("sharedPCA_100tx", "sharedpca100tx_energy_q"), ("PertScan",
                "pertscan_q")]:
            c = d[col] < 0.05
            out.loc[out.variant == tag, f"outside_{name}"] = int((e & ~c).sum())
    out.to_csv(os.path.join(OUTD, "santinha_variants_summary.tsv"), sep="\t", index=False)
    keep = ["cell_type", "perturbation", "validated", "n_cells", "pertscan_q",
            "sharedpca100tx_energy_q"] + \
        [c for c in d.columns if c.startswith(("p_", "q_bh_", "q_holm_", "edist_"))]
    d[keep].to_csv(os.path.join(OUTD, "santinha_variants_per_pair.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False))
    v = d[d.validated].sort_values(["cell_type", "perturbation"])
    print(v[["cell_type", "perturbation"] + [f"p_{t}" for t in have] + [f"q_bh_{t}"
            for t in have]].round(4)
          .to_string(index=False))


if __name__ == "__main__":
    main()
