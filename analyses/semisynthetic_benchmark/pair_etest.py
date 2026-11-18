"""Pair pertscan and the scPerturb E-test on the same semi-synthetic screens (T22, T23).

Both tests analyse the same matrix: the E-test's screens are regenerated from the seed and
parameters of the pertscan screens, and generation is a pure function of those
(``check_screen_identity.py`` checks this), so the comparison carries no design variance.
Effects are planted on randomly chosen genes, which do not align with the leading principal
components of the controls. pertscan looks at each perturbation's top genes and the E-test at
shared principal components, so the interpretable quantity is the dependence on the number of
affected genes. Benjamini-Hochberg is the E-test's primary correction, as pertscan controls the
FDR; Holm-Sidak (scperturb's default, a family-wise error rate) is reported alongside.

Inputs:
- ``--etest-root``: per screen ``S<S>/seed<nnn>/``, with ``truth_perturbation.tsv`` (from
  ``pertscan simulate``), ``holm_sidak/etest_results.tsv`` (``baselines/etest/reference_etest.py``
  with ``--correction holm-sidak``) and ``bh/etest_results.tsv`` (``baselines/etest/
  reference_combine.py`` with ``--correction fdr_bh`` on the same p-values);
- ``--screens-root``: the set-A pertscan screens ``S<S>/seed<nnn>/sam_with_truth.tsv``.

Outputs (``--out``): ``T22_etest_vs_pertscan_per_dataset.tsv`` (one row per screen) and
``T23_etest_per_perturbation.tsv`` (one row per perturbation; pertscan at m = 100).

    python -m analyses.semisynthetic_benchmark.pair_etest --etest-root etest \\
        --screens-root screens/set_a --out tables
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="directory for the two output TSVs")
    ap.add_argument("--etest-root", required=True,
                    help="folder of the E-test screens, S<S>/seed<nnn>/{bh,holm_sidak}/")
    ap.add_argument("--screens-root", required=True,
                    help="folder of the set-A pertscan screens, S<S>/seed<nnn>/sam_with_truth.tsv")
    _a = ap.parse_args()
    OUT = _a.out
    os.makedirs(OUT, exist_ok=True)

    rows, per = [], []
    for d in sorted(glob.glob(f"{_a.etest_root}/S*/seed*")):
        S = int(os.path.basename(os.path.dirname(d)).lstrip("S"))
        seed = os.path.basename(d)
        bh = f"{d}/bh/etest_results.tsv"
        hs = f"{d}/holm_sidak/etest_results.tsv"
        truth = f"{d}/truth_perturbation.tsv"
        ps = f"{_a.screens_root}/S{S}/{seed}/sam_with_truth.tsv"
        if not all(os.path.exists(x) for x in (bh, truth, ps)):
            continue
        t = pd.read_csv(truth, sep="\t")[["perturbation", "is_planted", "n_cells",
                                          "lambda_log2fc"]]
        e = pd.read_csv(bh, sep="\t")[["perturbation", "edist", "pvalue", "pvalue_adj"]]
        h = pd.read_csv(hs, sep="\t")[["perturbation", "pvalue_adj"]].rename(
            columns={"pvalue_adj": "p_holm"})
        p = pd.read_csv(ps, sep="\t")
        qcol = "qval_l2_m100_sam"
        m = (t.merge(e, on="perturbation").merge(h, on="perturbation")
              .merge(p[["perturbation", qcol]], on="perturbation"))
        m["dataset"] = f"S{S}/{seed}"; m["sparsity"] = S
        per.append(m)
        pl = m.is_planted
        rows.append(dict(
            sparsity=S, seed=seed, K=len(m), n_planted=int(pl.sum()),
            etest_BH_calls=int((m.pvalue_adj < 0.05).sum()),
            etest_BH_TP=int(((m.pvalue_adj < 0.05) & pl).sum()),
            etest_BH_FP=int(((m.pvalue_adj < 0.05) & ~pl).sum()),
            etest_HS_calls=int((m.p_holm < 0.05).sum()),
            etest_HS_TP=int(((m.p_holm < 0.05) & pl).sum()),
            pertscan_calls=int((m[qcol] < 0.05).sum()),
            pertscan_TP=int(((m[qcol] < 0.05) & pl).sum()),
            pertscan_FP=int(((m[qcol] < 0.05) & ~pl).sum()),
            etest_power=float(((m.pvalue_adj < 0.05) & pl).sum() / max(pl.sum(), 1)),
            pertscan_power=float(((m[qcol] < 0.05) & pl).sum() / max(pl.sum(), 1)),
            etest_best_planted_rank=int(m.pvalue.rank(method="min")[pl].min()),
            etest_auc=float(
                (np.argsort(np.argsort(-m.edist.values))[pl.values].mean() < len(m)/2)),
        ))
    if not rows:
        sys.exit("no completed E-test datasets with matching pertscan output")
    df = pd.DataFrame(rows)
    pd.concat(per, ignore_index=True).to_csv(f"{OUT}/T23_etest_per_perturbation.tsv", sep="\t",
                                             index=False)
    df.to_csv(f"{OUT}/T22_etest_vs_pertscan_per_dataset.tsv", sep="\t", index=False)
    pd.set_option("display.width", 220)
    print("PER-DATASET (top-N=100 for pertscan; both at q/p_adj < 0.05)")
    print(df.drop(columns=["etest_auc"]).to_string(index=False))
    print()
    g = df.groupby("sparsity").agg(
        datasets=("seed", "size"), planted=("n_planted", "mean"),
        etest_BH_TP=("etest_BH_TP", "mean"), etest_BH_FP=("etest_BH_FP", "mean"),
        etest_power=("etest_power", "mean"),
        pertscan_TP=("pertscan_TP", "mean"), pertscan_FP=("pertscan_FP", "mean"),
        pertscan_power=("pertscan_power", "mean")).reset_index()
    print("MEAN BY SPARSITY")
    print(g.to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
