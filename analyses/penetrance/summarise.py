#!/usr/bin/env python3
"""Penetrance of the strong perturbations, measured without gpAE: the source data of Extended Data
Fig. 5b, of the x axis of Fig. 5a and of the main text's Mixscape shares.

For each dataset's strong perturbations (at least 50 Wilcoxon DEGs; Santinha: its 4 strong pairs
among the 12 arrayed-validated ones, by the tier rule of labels/tiers/), non-targeting ones left
out, the medians over pairs of three estimators from the per-pair table of penetrance_table.py:
  - frac_ko: the share of a pair's guide-labelled cells that Mixscape classifies as knocked out,
    over the pairs where Mixscape does not abstain (the x axis of Fig. 5a and the main text);
  - pi_mom_rel: response homogeneity, 1 when every guide-labelled cell shifts by the same amount,
    over the pairs whose cross-fitted shift is identifiable (t >= 5);
  - ot_pi_S50_wm: the share of cells whose own target lies below the controls' median, where the
    controls' expected count is at least 1 (not measurable in Santinha).
The medians are checked against penetrance_by_dataset_tier.csv of penetrance_table.py.
Santinha's per-tier table also has 95% percentile bootstrap intervals over pairs (B = 2,000,
default_rng(20261030), drawn in the order of the table); no printed number uses them.

Inputs (inputs.tsv): per_pair_penetrance_weighting.csv and penetrance_by_dataset_tier.csv
(penetrance_table.py), labels/tables/santinha/tiers.csv.
Outputs (--out-dir): ed_fig5b.tsv, santinha_tiers.tsv, text_numbers.tsv.

Example (from the repository root):
    python -m analyses.penetrance.summarise --inputs <deposit root> --out-dir penetrance_out
"""
import argparse
import os

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

FOLDER = os.path.dirname(os.path.abspath(__file__))
PER_PAIR = "analyses/penetrance/per_pair_penetrance_weighting.csv"
LINE_TABLE = "analyses/penetrance/penetrance_by_dataset_tier.csv"
SANTINHA_TIERS = "labels/tables/santinha/tiers.csv"

# (key in the per-pair table, label in penetrance_by_dataset_tier.csv, dataset), in the row order
# of Extended Data Fig. 5b's table
DATASETS = [("santinha", "Santinha", "Santinha"), ("shiD", "Shi-D", "Shi"),
            ("k562", "K562", "Replogle essential"), ("frangiehD", "Frangieh-D", "Frangieh")]
B = 2000
SEED = 20261030
SANTINHA_TIER_ORDER = ["STRONG", "MID", "WEAK", "VALIDATED"]


def med_ci(x, rng, B=B):
    """Median over the finite values with a 95% percentile bootstrap interval over them (the
    estimator of the penetrance analysis): (median, lo, hi, n). No interval below 3 values."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan, 0
    if x.size < 3:
        return float(np.median(x)), np.nan, np.nan, int(x.size)
    bs = np.median(x[rng.integers(0, x.size, (B, x.size))], axis=1)
    return (float(np.median(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)),
            int(x.size))


def median_finite(x):
    """(median of the finite values, their number); NaN when there are none."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.median(x)) if x.size else np.nan), int(x.size)


def with_santinha_tiers(per_pair, tiers):
    """Santinha's 84 pairs of the per-pair table with the tier of labels/tables/santinha/tiers.csv
    (tier_deg: STRONG, MID, WEAK for the 12 validated pairs, ND for the 72 others)."""
    s = per_pair[per_pair.dataset == "santinha"].copy()
    s = s.merge(tiers[["ct", "pert", "tier", "n_deg"]].rename(columns={"tier": "tier_deg"}),
                on=["ct", "pert"], how="left", validate="1:1")
    if s.tier_deg.isna().any() or len(s) != 84:
        raise ValueError("Santinha: every one of the 84 pairs needs a tier")
    if not ((s.tier == "VALIDATED") == (s.tier_deg != "ND")).all():
        raise ValueError("Santinha: the validated pairs are not the tiered pairs")
    return s


def santinha_tier_table(per_pair, tiers):
    """Santinha per tier (STRONG, MID, WEAK and all 12 VALIDATED pairs): medians of the three
    estimators with bootstrap intervals, from one fresh default_rng(20261030)."""
    rng = np.random.default_rng(SEED)
    s = with_santinha_tiers(per_pair, tiers)
    rows = []
    for tier in SANTINHA_TIER_ORDER:
        g = s[s.tier_deg != "ND"] if tier == "VALIDATED" else s[s.tier_deg == tier]
        hm, hlo, hhi, hn = med_ci(g.pi_mom_rel, rng)
        km, klo, khi, kn = med_ci(g.loc[~g.abstained.astype(bool), "frac_ko"], rng)
        om, olo, ohi, on = med_ci(g.ot_pi_S50_wm, rng)
        rows.append(dict(
            dataset="Santinha", tier=tier, n_pairs=len(g), n_pimom=hn, pimom_rel_med=hm,
            pimom_rel_lo=hlo, pimom_rel_hi=hhi, n_detected=kn, fracKO_detected_med=km,
            fracKO_detected_lo=klo, fracKO_detected_hi=khi, otS50_wm_med=om, otS50_wm_n=on,
            pairs="; ".join(f"{c.replace('_neurons', '')}:{p}" for c, p in zip(g.ct, g.pert)),
            pi_mom_rel_values="; ".join("nan" if not np.isfinite(v) else f"{v:.4f}"
                                        for v in g.pi_mom_rel)))
    return pd.DataFrame(rows)


def strong_pairs(per_pair, tiers, key):
    """The strong, non-targeting-excluded pairs of one dataset (Santinha: by its DEG tiers)."""
    if key == "santinha":
        s = with_santinha_tiers(per_pair, tiers)
        return s[s.tier_deg == "STRONG"]
    d = per_pair[per_pair.dataset == key]
    return d[(d.tier == "STRONG") & ~d.is_null_arm.astype(bool)]


def strong_tier_table(per_pair, tiers):
    """Extended Data Fig. 5b: per dataset, the medians of the three estimators over its strong
    pairs, with the number of pairs behind each median."""
    rows = []
    for key, _, name in DATASETS:
        d = strong_pairs(per_pair, tiers, key)
        km, kn = median_finite(d.loc[~d.abstained.astype(bool), "frac_ko"])
        hm, hn = median_finite(d.pi_mom_rel)
        om, on = median_finite(d.ot_pi_S50_wm)
        rows.append(dict(dataset=name, tier="STRONG", n_pairs=len(d), mixscape_ko=km,
                         n_mixscape=kn, homogeneity=hm, n_homogeneity=hn, own_target_kd=om,
                         n_own_target=on))
    return pd.DataFrame(rows)


def check_line_table(fig, santinha, line):
    """The medians equal those of the penetrance analysis's own summary table (strong rows of Shi,
    Frangieh and Replogle essential; Santinha over its 12 validated pairs)."""
    def same(a, b):
        return (np.isnan(a) and np.isnan(b)) or a == b
    for key, label, name in DATASETS:
        if key == "santinha":
            r = line[(line.dataset == label) & (line.tier == "VALIDATED")].iloc[0]
            v = santinha[santinha.tier == "VALIDATED"].iloc[0]
            pairs = [(v.pimom_rel_med, r.pimom_rel_med), (v.fracKO_detected_med,
                                                          r.fracKO_detected_med),
                     (v.n_pairs, r.n_pairs), (v.n_detected, r.n_detected),
                     (v.n_pimom, r.n_pimom_ident)]
        else:
            r = line[(line.dataset == label) & (line.tier == "STRONG")].iloc[0]
            v = fig[fig.dataset == name].iloc[0]
            pairs = [(v.mixscape_ko, r.fracKO_detected_med), (v.homogeneity, r.pimom_rel_med),
                     (v.own_target_kd, r.otS50_wm_med), (v.n_pairs, r.n_pairs),
                     (v.n_mixscape, r.n_detected), (v.n_homogeneity, r.n_pimom_ident),
                     (v.n_own_target, r.otS50_wm_n)]
        bad = [(a, b) for a, b in pairs if not same(float(a), float(b))]
        if bad:
            raise ValueError(f"{name}: medians differ from penetrance_by_dataset_tier.csv: {bad}")


def text_numbers(fig):
    printed = {"Shi": "about half", "Santinha": "about half", "Replogle essential": "75%",
               "Frangieh": "81%"}
    rows = []
    for _, r in fig.iterrows():
        rows.append(dict(item="Main text; Fig. 5a; Extended Data Fig. 5b",
                         quantity=f"Mixscape knockout fraction of strong perturbations, median, "
                                  f"{r.dataset} (printed: {printed[r.dataset]})",
                         value=r.mixscape_ko))
    for _, r in fig.iterrows():
        rows.append(dict(item="Extended Data Fig. 5b",
                         quantity=f"strong pairs behind the medians, {r.dataset}",
                         value=int(r.n_pairs)))
    return pd.DataFrame(rows, dtype=object)      # keeps counts as integers


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    per_pair = pd.read_csv(inp.path(PER_PAIR), low_memory=False)
    tiers = pd.read_csv(inp.path(SANTINHA_TIERS))
    line = pd.read_csv(inp.path(LINE_TABLE))
    santinha = santinha_tier_table(per_pair, tiers)
    fig = strong_tier_table(per_pair, tiers)
    check_line_table(fig, santinha, line)
    v = santinha[santinha.tier == "STRONG"].iloc[0]
    s = fig[fig.dataset == "Santinha"].iloc[0]
    assert (v.fracKO_detected_med, v.pimom_rel_med) == (s.mixscape_ko, s.homogeneity)
    os.makedirs(a.out_dir, exist_ok=True)
    fig.to_csv(os.path.join(a.out_dir, "ed_fig5b.tsv"), sep="\t", index=False)
    santinha.to_csv(os.path.join(a.out_dir, "santinha_tiers.tsv"), sep="\t", index=False)
    text_numbers(fig).to_csv(os.path.join(a.out_dir, "text_numbers.tsv"), sep="\t", index=False)
    print(fig.to_string(index=False))
    print(f"[penetrance] medians equal penetrance_by_dataset_tier.csv; wrote {a.out_dir}")


if __name__ == "__main__":
    main()
