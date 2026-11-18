"""Q3 and Q4 tables: realised FDR and power resolved over the design of the semi-synthetic
screens, and the E-test against pertscan by number of affected genes.

``Q4_etest_vs_pertscan_set_a_by_sparsity_EXACT.tsv`` (power, calls and false calls of both tests
per number of affected genes, on the 15 screens of the E-test comparison) cross-checks Fig. 1c
(left) in ``summarise.py``; the other tables are not in the paper.

FDR is a screen-level ratio V/R, so it can only be resolved along an axis that varies between
screens: a false call belongs to a null perturbation, which has no number of affected genes or
effect size of its own.

    set A: affected genes between screens, |log2 FC| within -> exact FDR by (genes, m)
    set B: |log2 FC| between screens, affected genes within -> exact FDR by (|log2 FC|, m)

These tables have an ``_EXACT`` suffix. The ``_CONDITIONAL`` tables restrict each design cell to
its planted perturbations plus all null perturbations and recompute V/R with the q-values and
thresholds of the full screen, so the same V appears in every cell of a screen and the
conditional FDR is 1.0 where power is 0.

Inputs: the set-A and set-B screens (``<root>/**/sam_with_truth.tsv`` with ``meta.json``) and
``T23_etest_per_perturbation.tsv`` from ``pair_etest.py``. Outputs (``--out``): ``Q3_*.tsv`` and
``Q4_*.tsv``.

    python -m analyses.semisynthetic_benchmark.tables_by_level --set-a-screens screens/set_a \\
        --set-b-screens screens/set_b --etest tables/T23_etest_per_perturbation.tsv --out tables
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

TOP_NS = [50, 100, 250, 500, 1000]
Q_LEVELS = [0.01, 0.05, 0.10, 0.20]


def load_truth(root):
    """Concatenate every screen's per-perturbation table, tagged with its dataset identity."""
    rows = []
    for tf in sorted(glob.glob(os.path.join(root, "**", "sam_with_truth.tsv"), recursive=True)):
        d = os.path.dirname(tf)
        meta_p = os.path.join(d, "meta.json")
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        if meta.get("pi0", False):
            continue
        df = pd.read_csv(tf, sep="\t")
        df["dataset"] = os.path.relpath(d, root)
        df["master_seed"] = meta.get("master_seed", -1)
        lam = meta.get("lambdas")
        df["screen_lambda"] = (float(lam[0]) if isinstance(lam, list) and len(lam) == 1
                               else np.nan)
        naf = meta.get("n_affected_genes")
        df["screen_sparsity"] = (float(naf) if isinstance(naf, (int, float))
                                 else (float(naf[0]) if isinstance(naf, list) and len(naf) == 1
                                       else np.nan))
        rows.append(df)
    if not rows:
        raise SystemExit(f"no sam_with_truth.tsv under {root}")
    out = pd.concat(rows, ignore_index=True)
    out["sparsity"] = out["n_affected_genes"]
    return out


def exact_fdr(df, axis, label):
    """Screen-level FDR resolved along an axis that varies BETWEEN screens."""
    rows = []
    for lvl, sub in df.groupby(axis):
        n_screens = sub.dataset.nunique()
        for m in TOP_NS:
            q = sub[f"qval_l2_m{m}_sam"]
            for ql in Q_LEVELS:
                called = (q < ql).values
                R = int(called.sum())
                V = int((called & ~sub.is_planted.values).sum())
                planted = sub.is_planted.values
                rows.append(dict(**{label: lvl}, top_n=m, q_level=ql, n_screens=n_screens,
                                 n_called=R, n_false=V,
                                 realised_fdr=(V / R if R else np.nan),
                                 fdr_minus_nominal=((V / R) - ql if R else np.nan),
                                 controlled=(V / R <= ql if R else np.nan),
                                 calls_per_screen=R / n_screens,
                                 n_planted=int(planted.sum()),
                                 power=float((called & planted).sum() / planted.sum())))
    return pd.DataFrame(rows)


def conditional_fdr(df, cell_cols, extra=()):
    """FDR attributed to a within-screen cell: (its planted probes) + (all nulls)."""
    rows = []
    nulls = df[~df.is_planted]
    planted = df[df.is_planted]
    keys = list(cell_cols)
    for lvl, sub in planted.groupby(keys):
        lvl = lvl if isinstance(lvl, tuple) else (lvl,)
        # the nulls that share these screens
        nl = nulls[nulls.dataset.isin(sub.dataset.unique())]
        n_screens = sub.dataset.nunique()
        for m in TOP_NS:
            for ql in Q_LEVELS:
                cp = (sub[f"qval_l2_m{m}_sam"] < ql).values
                cn = (nl[f"qval_l2_m{m}_sam"] < ql).values
                R = int(cp.sum() + cn.sum())
                V = int(cn.sum())
                rows.append(dict(**dict(zip(keys, lvl)), top_n=m, q_level=ql,
                                 n_screens=n_screens,
                                 n_planted=int(len(sub)), n_planted_called=int(cp.sum()),
                                 power=float(cp.mean()),
                                 n_nulls=int(len(nl)), n_false=V, n_called=R,
                                 conditional_fdr=(V / R if R else np.nan),
                                 power_is_zero=bool(cp.sum() == 0),
                                 **{k: v for k, v in extra}))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set-a-screens", required=True, help="folder of the set-A screens")
    ap.add_argument("--set-b-screens", required=True, help="folder of the set-B screens")
    ap.add_argument("--etest", required=True, help="T23_etest_per_perturbation.tsv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W = lambda df, n: (df.to_csv(os.path.join(a.out, n), sep="\t", index=False),  # noqa: E731
                       print(f"  {n:<62} {len(df):>5} rows"))

    g1 = load_truth(a.set_a_screens)
    g2 = load_truth(a.set_b_screens)
    print(f"set A: {g1.dataset.nunique()} screens, {len(g1)} perturbations")
    print(f"set B: {g2.dataset.nunique()} screens, {len(g2)} perturbations\n")

    print("Q3 -- FDR over sparsity x m (the power tables' FDR counterpart)")
    W(exact_fdr(g1, "screen_sparsity", "sparsity"),
      "Q3_highlight_fdr_set_a_sparsity_x_m_EXACT.tsv")
    W(exact_fdr(g2, "screen_lambda", "lambda_log2fc"),
      "Q3_highlight_fdr_set_b_lambda_x_m_EXACT.tsv")
    W(conditional_fdr(g1, ["sparsity", "lambda_log2fc"]),
      "Q3_highlight_fdr_set_a_sparsity_x_m_by_lambda_CONDITIONAL.tsv")
    W(conditional_fdr(g2, ["sparsity", "lambda_log2fc"]),
      "Q3_highlight_fdr_set_b_sparsity_x_m_by_lambda_CONDITIONAL.tsv")

    # readable wide views, one block per lambda, at the primary threshold
    for tag, src in [("set_a", "Q3_highlight_fdr_set_a_sparsity_x_m_by_lambda_CONDITIONAL.tsv"),
                     ("set_b", "Q3_highlight_fdr_set_b_sparsity_x_m_by_lambda_CONDITIONAL.tsv")]:
        d = pd.read_csv(os.path.join(a.out, src), sep="\t")
        d = d[d.q_level == 0.05]
        wide = d.pivot_table(index=["lambda_log2fc", "sparsity"], columns="top_n",
                             values="conditional_fdr").reset_index()
        wide.columns = ["lambda_log2fc", "sparsity"] + [f"fdr_m{c}" for c in TOP_NS]
        pw = d.pivot_table(index=["lambda_log2fc", "sparsity"], columns="top_n",
                           values="power").reset_index()
        for m in TOP_NS:
            wide[f"power_m{m}"] = pw[m].values
        W(wide, f"Q3_highlight_fdr_{tag}_WIDE_q05.tsv")

    print("\nQ4 -- E-test vs pertscan over sparsity x effect size")
    et = pd.read_csv(a.etest, sep="\t")
    rows = []
    for (s, lam), sub in et[et.is_planted].groupby(["sparsity", "lambda_log2fc"]):
        nl = et[(~et.is_planted) & (et.sparsity == s)]
        e_p = (sub.pvalue_adj < 0.05).values
        p_p = (sub.qval_l2_m100_sam < 0.05).values
        e_n = (nl.pvalue_adj < 0.05).values
        p_n = (nl.qval_l2_m100_sam < 0.05).values
        eR, pR = int(e_p.sum() + e_n.sum()), int(p_p.sum() + p_n.sum())
        rows.append(dict(
            sparsity=int(s), lambda_log2fc=lam, n_planted=len(sub), n_nulls=len(nl),
            etest_power=float(e_p.mean()), pertscan_power=float(p_p.mean()),
            power_difference=float(p_p.mean() - e_p.mean()),
            power_ratio=(float(p_p.mean() / e_p.mean()) if e_p.mean() > 0 else np.inf),
            etest_n_false=int(e_n.sum()), pertscan_n_false=int(p_n.sum()),
            etest_conditional_fdr=(float(e_n.sum() / eR) if eR else np.nan),
            pertscan_conditional_fdr=(float(p_n.sum() / pR) if pR else np.nan),
            etest_n_called=eR, pertscan_n_called=pR))
    q4 = pd.DataFrame(rows).sort_values(["sparsity", "lambda_log2fc"])
    W(q4, "Q4_etest_vs_pertscan_set_a_sparsity_x_lambda.tsv")

    # set-A marginals over sparsity, both methods, exact FDR for the E-test's own screens
    rows = []
    for s, sub in et.groupby("sparsity"):
        pl, nl = sub[sub.is_planted], sub[~sub.is_planted]
        for meth, pcol in [("etest", "pvalue_adj"), ("pertscan", "qval_l2_m100_sam")]:
            cp, cn = (pl[pcol] < 0.05).values, (nl[pcol] < 0.05).values
            R = int(cp.sum() + cn.sum())
            rows.append(dict(sparsity=int(s), method=meth, n_planted=len(pl), n_nulls=len(nl),
                             power=float(cp.mean()), n_called=R, n_false=int(cn.sum()),
                             realised_fdr=(float(cn.sum() / R) if R else np.nan),
                             n_screens=sub.dataset.nunique()))
    W(pd.DataFrame(rows), "Q4_etest_vs_pertscan_set_a_by_sparsity_EXACT.tsv")

    # set B: pertscan only -- the E-test was not run on these screens
    rows = []
    for (s, lam), sub in g2[g2.is_planted].groupby(["sparsity", "screen_lambda"]):
        nl = g2[(~g2.is_planted) & (g2.dataset.isin(sub.dataset.unique()))]
        cp = (sub.qval_l2_m100_sam < 0.05).values
        cn = (nl.qval_l2_m100_sam < 0.05).values
        R = int(cp.sum() + cn.sum())
        rows.append(dict(sparsity=int(s), lambda_log2fc=lam, method="pertscan",
                         n_planted=len(sub), n_nulls=len(nl), power=float(cp.mean()),
                         n_called=R, n_false=int(cn.sum()),
                         conditional_fdr=(float(cn.sum() / R) if R else np.nan),
                         etest_available=False))
    W(pd.DataFrame(rows).sort_values(["sparsity", "lambda_log2fc"]),
      "Q4_pertscan_set_b_sparsity_x_lambda_NO_ETEST.tsv")
    print("\ndone ->", a.out)


if __name__ == "__main__":
    main()
