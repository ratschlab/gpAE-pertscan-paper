"""Tables T26-T35 of the set-B (effect-breadth) screens, from the outputs of aggregate.py and the
per-screen tables.

Set B puts all four numbers of affected genes (10, 50, 200, 1,000) inside every screen, at one
sequencing depth and one |log2 FC| per screen, so it measures true discoveries per screen at a
matched realised FDR as a function of the single screen-level m.

| table | contents | paper item |
|---|---|---|
| T26_set_b_design_parameters.tsv | design parameters | none |
| T27_set_b_true_discoveries_by_topn.tsv | true calls per screen by m | none |
| T28_set_b_calibration.tsv | realised FDR per arm, m and q | Fig. 1c, Ext. Data Fig. 1a |
| T29_set_b_power_by_sparsity_topn.tsv | power by m and DE genes | none |
| T30_set_b_power_by_ncells_topn.tsv | power by m and cells | none |
| T31_set_b_best_topn_and_cost.tsv | best m per level | none |
| T33_set_b_power_surface_full.tsv | power per design cell, |log2 FC| 0.5, 1 | Supp. Fig. 1a |
| T34_set_b_per_screen_calls.tsv | R, V and true calls per screen and m | none |
| T35_set_b_paired_topn_contrasts.tsv | paired contrasts of m | Supp. Fig. 1d |

The arms are ``pooled`` (all 120 screens, aggregate folder ``set_b_all``), ``lambda_0.5``
(``set_b_L0p5``) and ``lambda_1.0`` (``set_b_L1``); ``--arm-map`` renames the folders of another
layout. T34 and T35 need ``--truth-root`` (``<root>/L*/seed*/{meta.json,sam_with_truth.tsv}``);
their bootstrap draws 20,000 resamples from ``numpy.random.default_rng(0)``.

    python -m analyses.semisynthetic_benchmark.tables_set_b --aggregate-root aggregate \\
        --report-dir tables --truth-root screens/set_b
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

Q = 0.05
TOP_NS = [50, 100, 250, 500, 1000]
ARMS = [("set_b_all", "pooled"), ("set_b_L0p5", "lambda_0.5"), ("set_b_L1", "lambda_1.0")]


# folder names of another layout, translated at load time (--arm-map)
ARM_ALIAS = {}


def _load(root, arm, name):
    p = os.path.join(root, ARM_ALIAS.get(arm, arm), name)
    return pd.read_csv(p, sep="\t") if os.path.exists(p) else None


def t26_design(root, out):
    d = _load(root, "set_b_all", "datasets.tsv")
    if d is None:
        raise SystemExit(
            f"no datasets.tsv for arm '{ARM_ALIAS.get('set_b_all', 'set_b_all')}' under {root}. "
            f"Arms present: {sorted(os.listdir(root)) if os.path.isdir(root) else 'none'}. "
            f"Pass --arm-map if this tree uses different arm names.")
    lam = d.lambdas.map(lambda s: float(s.strip("[]")))
    rows = [
        ("benchmark_set", "set B (mixed sparsity)"),
        ("question", "which SINGLE screen-level top-N maximises true discoveries"),
        ("crossing", d.crossing.iloc[0]),
        ("within_screen_axes", "sparsity {10,50,200,1000} x cells {25,50,100,250,500} = 20 probes"),
        ("dataset_axis", "magnitude lambda in {0.5, 1.0}"),
        ("n_datasets", f"{len(d)} ({(lam == 0.5).sum()} at lambda=0.5, "
                       f"{(lam == 1.0).sum()} at lambda=1.0)"),
        ("seeds_per_lambda", int(d.master_seed.nunique())),
        ("K_perturbations_per_screen", f"{d.K.min()}-{d.K.max()} (median {int(d.K.median())})"),
        ("pi1_planted_fraction", f"{d.pi1.mean():.4f} (sd {d.pi1.std():.4f})"),
        ("penetrance", 0.7),
        ("n_control_cells", 773),
        ("null_probe_reps", 6),
        ("top_n_swept", "50, 100, 250, 500, 1000 (paired within a run)"),
        ("n_reps", 1001),
        ("target_library_loss", f"{d.target_library_loss.iloc[0]:.2f}"),
        ("realised_library_loss", f"{d.predicted_library_loss.mean():.4f} "
                                  f"(sd {d.predicted_library_loss.std():.2e})"),
        ("ballast_factor", f"{d.ballast_factor.min():.4f}-{d.ballast_factor.max():.4f}"),
        ("median_library_after", f"{d.median_library_after.median():.0f}"),
        ("depth_is_common_to_all_sparsities", "yes -- by construction, all four sparsities share "
                                              "one screen and one ballasted depth"),
    ]
    df = pd.DataFrame(rows, columns=["parameter", "value"])
    df.to_csv(os.path.join(out, "T26_set_b_design_parameters.tsv"), sep="\t", index=False)
    return df


def t27_estimand(root, out):
    """True discoveries per screen at matched realised FDR, by top-N."""
    frames = []
    for arm, lab in ARMS:
        c = _load(root, arm, "calibration.tsv")
        if c is None:
            continue
        c = c[c.q_level == Q].copy()
        c["arm"] = lab
        c["n_screens"] = c.n_screens
        c["true_calls"] = c.total_calls - c.total_false
        c["true_calls_per_screen"] = c.true_calls / c.n_screens
        c["rel_to_best"] = c.true_calls / c.true_calls.max()
        frames.append(c[["arm", "top_n", "n_screens", "total_calls", "total_false", "true_calls",
                         "true_calls_per_screen", "rel_to_best", "realised_fdr", "ci_lo", "ci_hi"]])
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(out, "T27_set_b_true_discoveries_by_topn.tsv"), sep="\t", index=False)
    return df


def t28_calibration(root, out):
    frames = []
    for arm, lab in ARMS:
        c = _load(root, arm, "calibration.tsv")
        if c is None:
            continue
        c = c.copy()
        c["arm"] = lab
        c["fdr_minus_nominal"] = c.realised_fdr - c.q_level
        c["controlled"] = c.realised_fdr <= c.q_level
        frames.append(c)
    df = pd.concat(frames, ignore_index=True)
    cols = ["arm", "metric", "top_n", "q_level", "n_screens", "total_calls", "total_false",
            "realised_fdr", "ci_lo", "ci_hi", "fdr_minus_nominal", "controlled",
            "p_any_false", "mean_V", "max_V"]
    df[cols].to_csv(os.path.join(out, "T28_set_b_calibration.tsv"), sep="\t", index=False)
    return df


def _power_pivot(root, arm, index):
    p = _load(root, arm, "power_cells.tsv")
    p = p[p.q_level == Q]
    return p.pivot_table(index=index, columns="top_n", values="power", aggfunc="mean")


def t29_t30_power(root, out):
    outs = {}
    for tag, index, fname in [
        ("sparsity", "sparsity", "T29_set_b_power_by_sparsity_topn.tsv"),
        ("n_cells", "n_cells", "T30_set_b_power_by_ncells_topn.tsv"),
    ]:
        frames = []
        for arm, lab in ARMS:
            piv = _power_pivot(root, arm, index)
            piv = piv.rename(columns=lambda c: f"power_m{int(c)}").reset_index()
            piv.insert(0, "arm", lab)
            pw = piv[[c for c in piv.columns if c.startswith("power_m")]]
            piv["best_top_n"] = [int(pw.columns[i].removeprefix("power_m"))
                                 for i in np.argmax(pw.values, axis=1)]
            piv["best_power"] = pw.max(axis=1).values
            piv["cost_of_top_n_50"] = piv.best_power - piv.power_m50
            frames.append(piv)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(os.path.join(out, fname), sep="\t", index=False)
        outs[tag] = df
    return outs


def t31_best_and_cost(root, out):
    rows = []
    for arm, lab in ARMS:
        for index in ["sparsity", "n_cells"]:
            piv = _power_pivot(root, arm, index)
            for lvl in piv.index:
                v = piv.loc[lvl]
                rows.append(dict(arm=lab, axis=index, level=int(lvl),
                                 best_top_n=int(v.idxmax()), best_power=float(v.max()),
                                 power_m50=float(v[50]),
                                 cost_of_committing_to_50=float(v.max() - v[50]),
                                 worst_top_n=int(v.idxmin()), worst_power=float(v.min()),
                                 spread_best_minus_worst=float(v.max() - v.min())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "T31_set_b_best_topn_and_cost.tsv"), sep="\t", index=False)
    return df


def t34_per_screen_and_paired(truth_root, out):
    """Per-screen R/V/TP for every top-N, and the paired top-N contrast built from it.

    The top-N sweep is computed on ONE pertscan run per screen, so the five metrics see the same
    data and differ only in how many genes the distance is taken over. The comparison between
    top-N values is therefore exactly paired, and a paired test over the screens is the right
    one; the pooled V/R in T27 cannot express that pairing.
    """
    rows = []
    for d in sorted(glob.glob(os.path.join(truth_root, "L*", "seed*"))):
        mf = os.path.join(d, "meta.json")
        tf = os.path.join(d, "sam_with_truth.tsv")
        if not (os.path.exists(mf) and os.path.exists(tf)):
            continue
        meta = json.load(open(mf))
        # the matched pi1=0 twins (same design, no penetrant cell) are not screens under test
        if meta.get("pi0", False):
            continue
        df = pd.read_csv(tf, sep="\t")
        lam = meta["lambdas"]
        rec = dict(dataset=os.path.basename(d), arm=os.path.basename(os.path.dirname(d)),
                   lambda_log2fc=float(lam[0] if isinstance(lam, list) else lam),
                   K=len(df), n_planted=int(df.is_planted.sum()))
        for m in TOP_NS:
            called = (df[f"qval_l2_m{m}_sam"] < Q).values
            R = int(called.sum())
            V = int((called & ~df.is_planted.values).sum())
            rec[f"R{m}"], rec[f"V{m}"], rec[f"TP{m}"] = R, V, R - V
        rows.append(rec)
    per = pd.DataFrame(rows)
    if per.empty:
        print("  (no truth tables found -- skipping T34/T35)")
        return None, None
    per.to_csv(os.path.join(out, "T34_set_b_per_screen_calls.tsv"), sep="\t", index=False)

    rng = np.random.default_rng(0)
    prs = []
    for arm_lab, sub in [("pooled", per)] + [(f"lambda_{l}", per[per.lambda_log2fc == l])
                                             for l in sorted(per.lambda_log2fc.unique())]:
        for ref in TOP_NS:
            for alt in TOP_NS:
                if alt == ref:
                    continue
                a, b = sub[f"TP{ref}"].values, sub[f"TP{alt}"].values
                d = a - b
                pval = (stats.wilcoxon(a, b, zero_method="wilcox").pvalue
                        if np.any(d != 0) else 1.0)
                idx = rng.integers(0, len(d), size=(20000, len(d)))
                bs = d[idx].mean(1)
                prs.append(dict(arm=arm_lab, ref_top_n=ref, alt_top_n=alt, n_screens=len(sub),
                                mean_tp_ref=a.mean(), mean_tp_alt=b.mean(), mean_diff=d.mean(),
                                wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                                losses=int((d < 0).sum()), wilcoxon_p=pval,
                                boot_ci_lo=float(np.percentile(bs, 2.5)),
                                boot_ci_hi=float(np.percentile(bs, 97.5))))
    pair = pd.DataFrame(prs)
    pair.to_csv(os.path.join(out, "T35_set_b_paired_topn_contrasts.tsv"), sep="\t", index=False)
    return per, pair


def t33_full_surface(root, out):
    frames = []
    for arm, lab in ARMS[1:]:          # the pooled arm is the concatenation of these two
        p = _load(root, arm, "power_cells.tsv").copy()
        p["arm"] = lab
        frames.append(p)
    df = pd.concat(frames, ignore_index=True)
    cols = ["arm", "sparsity", "lambda_log2fc", "n_cells", "metric", "top_n", "q_level",
            "n_trials", "n_hits", "power", "ci_lo", "ci_hi"]
    df[cols].sort_values(["arm", "sparsity", "n_cells", "top_n", "q_level"]) \
        .to_csv(os.path.join(out, "T33_set_b_power_surface_full.tsv"), sep="\t", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate-root", required=True)
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--truth-root", default=None,
                    help="tree of <arm>/<seed>/sam_with_truth.tsv; enables T34/T35")
    ap.add_argument("--arm-map", default=None,
                    help="comma-separated old=new arm renames, e.g. "
                         "set_b_all=all_screens,set_b_L0p5=lambda_0p5,set_b_L1=lambda_1")
    a = ap.parse_args()
    if a.arm_map:
        ARM_ALIAS.update(kv.split("=", 1) for kv in a.arm_map.split(","))
    os.makedirs(a.report_dir, exist_ok=True)

    t26_design(a.aggregate_root, a.report_dir)
    t27 = t27_estimand(a.aggregate_root, a.report_dir)
    t28_calibration(a.aggregate_root, a.report_dir)
    t29_t30_power(a.aggregate_root, a.report_dir)
    t31_best_and_cost(a.aggregate_root, a.report_dir)
    t33_full_surface(a.aggregate_root, a.report_dir)
    pair = None
    if a.truth_root:
        _, pair = t34_per_screen_and_paired(a.truth_root, a.report_dir)

    print("wrote tables to", a.report_dir)
    pooled = t27[t27.arm == "pooled"]
    print("\nheadline (T27, pooled, q<0.05):")
    print(pooled[["top_n", "true_calls", "rel_to_best", "realised_fdr"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if pair is not None:
        best = int(pooled.sort_values("true_calls").top_n.iloc[-1])
        print(f"\npaired contrasts (T35, pooled, ref top-N {best}):")
        print(pair[(pair.arm == "pooled") & (pair.ref_top_n == best)]
              [["alt_top_n", "mean_diff", "wins", "ties", "losses", "wilcoxon_p"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
