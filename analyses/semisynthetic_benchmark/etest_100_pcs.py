"""The E-test at 100 principal components against 50 and against pertscan, on the 15 set-A screens
of Fig. 1c (Supplementary Fig. 1e, 1f).

Calls as in Fig. 1c: Benjamini-Hochberg over the perturbations of each screen (planted and null; the
control row dropped), call at q < 0.05; pertscan at m = 100, SAM q < 0.05. Power is called planted
over planted perturbations (20 per screen, 100 per number of affected genes) with 95% Wilson
intervals over planted perturbations (slightly optimistic: the perturbations of a screen share one
control group). False calls are called null perturbations.

Inputs:
- ``--t23``: ``T23_etest_per_perturbation.tsv`` from ``pair_etest.py`` (per perturbation: planted
  flag, cells, |log2 FC|, E-test p at 50 PCs, pertscan ``qval_l2_m100_sam``; 15 screens);
- ``--screens``: per screen ``S<S>/seed<nnn>/etest_100pc/{etest_results.tsv, cell_counts.tsv,
  meta.json}`` from ``baselines/etest/reference_etest.py --n-pcs 100``, and for S200/seed000 also
  ``etest_50pc_anchor/`` (the 50-PC run repeated on the regenerated screen).

Outputs (``--out``): ``sim_per_arm.tsv`` (every perturbation with both E-test runs, their BH
q-values and the three calls; the input of Supplementary Fig. 1e, 1f), ``sim_per_screen.tsv``,
``sim_pooled.tsv``, ``sim_extremes.tsv``, ``sim_uncalled_planted_p.tsv`` and
``sim_anchor_S200_seed000.tsv``.

    python -m analyses.semisynthetic_benchmark.etest_100_pcs \\
        --t23 tables/T23_etest_per_perturbation.tsv --screens etest_100_pcs/screens \\
        --out etest_100_pcs
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from analyses.common.intervals import wilson


def bh(p):
    return multipletests(p, method="fdr_bh")[1]


def load_100(scr, tag, sub="etest_100pc", n_pcs=100):
    d = os.path.join(scr, tag, sub)
    if not os.path.exists(os.path.join(d, "etest_results.tsv")):
        return None
    m = json.load(open(os.path.join(d, "meta.json")))
    assert m["n_pcs"] == n_pcs and m["runs"] == 10000 and m["min_cells_per_perturbation"] == 25, m
    r = pd.read_csv(os.path.join(d, "etest_results.tsv"), sep="\t")
    r = r[r.perturbation != m["control_condition"]]
    c = pd.read_csv(os.path.join(d, "cell_counts.tsv"), sep="\t")
    r = r.merge(c[["perturbation", "n_cells"]].rename(columns={"n_cells": "n_cells_run"}),
                on="perturbation")
    return r[["perturbation", "edist", "pvalue", "n_cells_run"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t23", required=True, help="T23_etest_per_perturbation.tsv")
    ap.add_argument("--screens", required=True,
                    help="folder of S<S>/seed<nnn>/etest_100pc/ (and etest_50pc_anchor/)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    SCR, OUT = a.screens, a.out
    os.makedirs(OUT, exist_ok=True)

    t23 = pd.read_csv(a.t23, sep="\t")
    rows, arms = [], []
    for tag, g in t23.groupby("dataset"):
        r = load_100(SCR, tag)
        if r is None:
            print(f"[{tag}] 100-PC result missing")
            continue
        d = g.merge(r, on="perturbation", how="outer", suffixes=("_50", "_100"), indicator=True)
        assert (d._merge == "both").all(), (tag, d[d._merge != "both"].perturbation.tolist()[:5])
        assert (d.n_cells_run == d.n_cells).all(), f"{tag}: arm sizes differ from T23"
        d["q50"] = bh(d.pvalue_50.values)
        d["q100"] = bh(d.pvalue_100.values)
        d["e50"] = d.q50 < 0.05
        d["e100"] = d.q100 < 0.05
        d["ps"] = d.qval_l2_m100_sam < 0.05
        pl = d.is_planted.astype(bool)
        rows.append(dict(screen=tag, S=int(g.sparsity.iloc[0]), n_arms=len(d),
                         n_planted=int(pl.sum()), n_null=int((~pl).sum()),
                         **{f"tp_{k}": int((d[k] & pl).sum()) for k in ("e50", "e100", "ps")},
                         **{f"fp_{k}": int((d[k] & ~pl).sum()) for k in ("e50", "e100", "ps")},
                         **{f"calls_{k}": int(d[k].sum()) for k in ("e50", "e100", "ps")}))
        arms.append(d.drop(columns="_merge").assign(screen=tag))
    if not rows:
        print("no 100-PC screens yet")
        return
    per = pd.DataFrame(rows).sort_values(["S", "screen"])
    per.to_csv(os.path.join(OUT, "sim_per_screen.tsv"), sep="\t", index=False)
    A = pd.concat(arms)
    A.to_csv(os.path.join(OUT, "sim_per_arm.tsv"), sep="\t", index=False)
    print(per.to_string(index=False))

    # pooled by DE-gene level, Wilson CIs over planted arms
    pooled = []
    for S, g in per.groupby("S"):
        n = int(g.n_planted.sum())
        row = dict(S=S, screens=len(g), planted=n, nulls=int(g.n_null.sum()))
        for k, lab in (("e50", "E-test 50 PCs"), ("e100", "E-test 100 PCs"), ("ps", "pertscan")):
            tp = int(g[f"tp_{k}"].sum())
            lo, hi = wilson(tp, n)
            row.update({f"power_{k}": tp / n, f"power_{k}_lo": lo, f"power_{k}_hi": hi,
                        f"tp_{k}": tp, f"fp_{k}": int(g[f"fp_{k}"].sum()),
                        f"calls_{k}": int(g[f"calls_{k}"].sum())})
        pooled.append(row)
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(OUT, "sim_pooled.tsv"), sep="\t", index=False)
    print("\npooled by DE genes per perturbation (power [95% Wilson CI]; false calls / calls):")
    for _, r in pooled.iterrows():
        print(f"  S={int(r.S):4d}: " + "  |  ".join(
            f"{lab} {r[f'power_{k}']:.2f} [{r[f'power_{k}_lo']:.2f}, {r[f'power_{k}_hi']:.2f}] "
            f"FP {r[f'fp_{k}']}/{r[f'calls_{k}']}"
            for k, lab in (("ps", "pertscan"), ("e50", "E50"), ("e100", "E100"))))

    # extremes the pooled points average over (100 PCs, and 50 PCs for reference)
    pl = A[A.is_planted.astype(bool)]
    ext = []
    for var, levs in (("n_cells", (25, 500)), ("lambda_log2fc", (0.25, 2.0))):
        for lev in levs:
            for S, g in pl[np.isclose(pl[var], lev)].groupby("sparsity"):
                ext.append(dict(variable=var, level=lev, S=S, n=len(g), tp_e100=int(g.e100.sum()),
                                tp_e50=int(g.e50.sum()), tp_ps=int(g.ps.sum())))
    ext = pd.DataFrame(ext)
    ext.to_csv(os.path.join(OUT, "sim_extremes.tsv"), sep="\t", index=False)
    print("\nextreme levels (planted arms called / n):\n" + ext.to_string(index=False))

    # p distribution of planted arms the E-test does NOT call
    unc = []
    for k, pcol in (("e50", "pvalue_50"), ("e100", "pvalue_100")):
        for S, g in pl.groupby("sparsity"):
            u = g[~g[k]][pcol]
            unc.append(dict(pcs=k, S=S, n_uncalled=len(u),
                            median_p=float(u.median()) if len(u) else np.nan,
                            q10=float(u.quantile(0.1)) if len(u) else np.nan,
                            n_p_lt_0p01=int((u < 0.01).sum()), n_p_lt_0p05=int((u < 0.05).sum()),
                            min_p=float(u.min()) if len(u) else np.nan))
        u = pl[~pl[k]][pcol]
        floor = pl[pl[pcol] <= 1e-4]
        unc.append(dict(pcs=k, S="all", n_uncalled=len(u), median_p=float(u.median()),
                        q10=float(u.quantile(0.1)), n_p_lt_0p01=int((u < 0.01).sum()),
                        n_p_lt_0p05=int((u < 0.05).sum()), min_p=float(u.min()),
                        n_floor_planted=len(floor), n_floor_called=int(floor[k].sum())))
    unc = pd.DataFrame(unc)
    unc.to_csv(os.path.join(OUT, "sim_uncalled_planted_p.tsv"), sep="\t", index=False)
    print("\nuncalled planted arms, p distribution:\n" + unc.to_string(index=False))

    # agreement 50 vs 100 PCs
    rho = spearmanr(A.edist_50, A.edist_100).correlation
    rho_p = spearmanr(-np.log10(A.pvalue_50), -np.log10(A.pvalue_100)).correlation
    print(f"\nSpearman 50 vs 100 PCs over {len(A)} arms: E-distance {rho:.3f}, "
          f"-log10 p {rho_p:.3f}")

    # anchor: 50 PCs re-run on the regenerated S200/seed000 vs T23
    an = load_100(SCR, "S200/seed000", "etest_50pc_anchor", n_pcs=50)
    if an is not None:
        g = t23[t23.dataset == "S200/seed000"].merge(an, on="perturbation",
                                                     suffixes=("_t23", "_rerun"))
        q_t = bh(g.pvalue_t23.values) < 0.05
        q_r = bh(g.pvalue_rerun.values) < 0.05
        anchor = dict(n_arms=len(g), max_abs_dE=float((g.edist_t23 - g.edist_rerun).abs().max()),
                      max_rel_dE=float(((g.edist_t23 - g.edist_rerun).abs()
                                        / g.edist_t23.abs().clip(lower=1e-9)).median()),
                      max_abs_dp=float((g.pvalue_t23 - g.pvalue_rerun).abs().max()),
                      identical_p=int((g.pvalue_t23 == g.pvalue_rerun).sum()),
                      calls_t23=int(q_t.sum()), calls_rerun=int(q_r.sum()),
                      calls_identical=bool((q_t == q_r).all()))
        pd.DataFrame([anchor]).to_csv(os.path.join(OUT, "sim_anchor_S200_seed000.tsv"),
                                      sep="\t", index=False)
        print(f"\nanchor S200/seed000 (50 PCs re-run vs T23): {anchor}")


if __name__ == "__main__":
    main()
