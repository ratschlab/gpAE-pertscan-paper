"""Source data of Fig. 3b and 3c: l2 AUPRC of gpAE and the comparators on the simulated screens.

Per screen, arm and tier, the AUPRC of the planted against the 117 null perturbations
(`analyses/common/simulated_screens.py`), from the scorer's per-pair z of the l2 statistic
(guide-pool
null). Fig. 3b: series A, tiers |log2 FC| 0.25, 0.5, 1, 2 (150 cells per perturbation). Fig. 3c:
series B at |log2 FC| 0.5, tiers 100, 200 and 400 cells. Mean, s.d., count, minimum and maximum over
the five screens of a series; the chance line is the mean prevalence of a tier. The effect of the
gene weighting: gpAE minus its unweighted backbone per screen, pooled tiers (series A: all 20
planted perturbations; series B: those with at least 100 cells), mean and 95% t interval over the
five screens.

The AUPRC values are rounded to 10 significant digits before they are summarised, as the per-screen
tables the figure was drawn from stored them.

Reads only the files listed in inputs.tsv, from a data-deposit root, and writes:
  fig3bc_plotted_mean_sd.tsv   Fig. 3b, 3c: per arm, backbone and tier, mean, s.d., count, minimum
                               and maximum over screens (column panel: b or c)
  fig3bc_per_screen_auprc.tsv  Fig. 3b, 3c: the per-screen values behind those summaries
  fig3bc_weighting_effect.tsv  Fig. 3b, 3c and the main text: gpAE minus the unweighted backbone
  text_numbers.tsv             the numbers the main text reads off the panels

Example (from the repository root):
  python -m analyses.sim_ladders.summarise --inputs <deposit root> --out-dir <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyses.common.deposit import Inputs
from analyses.common.simulated_screens import SCREENS, as_stored, screen_auprc

HERE = Path(__file__).resolve().parent
SCORES = "scores/simulated_screens/{screen}/l2/per_pert_z.csv"
TIERS = "analyses/sim_ladders/screens/{screen}/{tiers}"
# arms in the table of the panels: drawn (L3_100 = gpAE, unw_38k = NB-VAE / CRPS, scvi_matched =
# scVI-NB, oracle_pp, chance) and three checks that are not drawn (wt1_38k, R50off_38k, R100_38k)
PANEL_ARMS = ["L3_100", "wt1_38k", "R50off_38k", "R100_38k", "scvi_matched", "oracle_pp"]
PLAIN = "unw_38k"
PANEL_TIERS = {"A": ["L0.25", "L0.50", "L1.00", "L2.00"], "B": ["n0100", "n0200", "n0400"]}
PANEL = {"A": "b", "B": "c"}
POOLED = {"A": "ALL_ED", "B": "N100PLUS"}      # pooled tiers of the weighting effect
DRAWN = {("L3_100", "NB"): "gpAE-NB", ("L3_100", "CRPS"): "gpAE-CRPS", (PLAIN, "NB"): "NB-VAE",
         (PLAIN, "CRPS"): "CRPS", ("scvi_matched", "scVI"): "scVI-NB (budget-matched)"}


def per_screen(inp):
    """The l2 AUPRC of every scored latent, screen and tier (rounded to 10 significant digits)."""
    out = []
    for tag, (series, seed, screen, tiers_file) in SCREENS.items():
        pp = pd.read_csv(inp.path(SCORES.format(screen=screen)))
        tiers = pd.read_csv(inp.path(TIERS.format(screen=screen, tiers=tiers_file)))
        assert len(tiers) == 137 and (tiers.tier == "ND").sum() == 117, tag
        assert pp.in_eval.all() and (pp.groupby("method").size() == 137).all(), tag
        a = screen_auprc(pp, tiers, tag, series)
        a.insert(0, "screen_seed", seed)
        a.insert(0, "ladder", series)
        out.append(a)
    d = pd.concat(out, ignore_index=True)
    for c in ("ap", "auroc", "chance"):
        d[c] = as_stored(d[c].values)
    return d


def panel_rows(d, ladder):
    """The values one panel summarises: the panel arms and the unweighted backbones on the panel's
    tiers, and the chance rows (prevalence per screen and tier)."""
    tiers = PANEL_TIERS[ladder]
    x = d[(d.ladder == ladder) & d.tier.isin(tiers)]
    arms = x[x.arm_code.isin(PANEL_ARMS + [PLAIN])]
    ch = x.drop_duplicates(["screen_tag", "tier"]).copy()
    ch["arm_code"], ch["backbone"], ch["ap"] = "chance", "-", ch["chance"]
    cols = ["ladder", "screen_tag", "screen_seed", "arm_code", "backbone", "tier", "n_pos", "n_neg",
            "ap"]
    return pd.concat([arms[cols], ch[cols]], ignore_index=True).sort_values(
        ["arm_code", "backbone", "tier", "screen_seed"], kind="stable").reset_index(drop=True)


def summarise(rows):
    g = rows.groupby(["arm_code", "backbone", "tier"]).ap
    return g.agg(["mean", "std", "count", "min", "max"]).reset_index()


def weighting_effect(d):
    """gpAE minus the plain backbone on the pooled tiers, paired by screen: mean and 95% t interval
    over the five screens."""
    rows = []
    for ladder, tier in POOLED.items():
        x = d[(d.ladder == ladder) & (d.tier == tier)]
        for bb in ("NB", "CRPS"):
            a = x[(x.arm_code == "L3_100") & (x.backbone == bb)].set_index("screen_seed").ap
            b = x[(x.arm_code == PLAIN) & (x.backbone == bb)].set_index("screen_seed").ap
            dd = (a - b).dropna()
            assert len(dd) == 5, (ladder, bb, len(dd))
            h = stats.t.ppf(0.975, len(dd) - 1) * dd.std(ddof=1) / np.sqrt(len(dd))
            rows.append(dict(ladder=ladder, tier=tier, backbone=bb, gpae=a.mean(), plain=b.mean(),
                             diff=dd.mean(), ci_lo=dd.mean() - h, ci_hi=dd.mean() + h,
                             n_screens=len(dd), all_positive=bool((dd > 0).all())))
    return pd.DataFrame(rows)


def text_numbers(s, w):
    """The numbers the main text reads off Fig. 3b,c."""
    rows = []
    for _, r in w[w.ladder == "A"].iterrows():
        name = {"NB": "gpAE-NB", "CRPS": "gpAE-CRPS"}[r.backbone]
        rows.append(("Fig. 3b (main text)",
                     f"l2 AUPRC gain of {name} over its unweighted backbone, "
                     "pooled over effect sizes, mean over 5 screens", r["diff"]))
    m = s.set_index(["panel", "arm_code", "backbone", "tier"])["mean"]
    for ladder in ("A", "B"):
        for t in PANEL_TIERS[ladder]:
            base = max(m[(PANEL[ladder], a, b, t)] for (a, b) in DRAWN if a != "L3_100")
            for bb, name in (("NB", "gpAE-NB"), ("CRPS", "gpAE-CRPS")):
                v = m[(PANEL[ladder], "L3_100", bb, t)]
                rows.append((f"Fig. 3{PANEL[ladder]} (main text)",
                             f"{name} mean l2 AUPRC, tier {t}", v))
                rows.append((f"Fig. 3{PANEL[ladder]} (main text)",
                             f"{name} minus the best of NB-VAE, CRPS, scVI-NB, tier {t}", v - base))
            rows.append((f"Fig. 3{PANEL[ladder]} (main text)",
                         f"best mean l2 AUPRC of NB-VAE, CRPS, scVI-NB, tier {t}", base))
            rows.append((f"Fig. 3{PANEL[ladder]}", f"chance (mean prevalence), tier {t}",
                         m[(PANEL[ladder], "chance", "-", t)]))
    return pd.DataFrame(rows, columns=["item", "quantity", "value"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="the data-deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check", action="store_true",
                    help="compare sizes and md5s with inputs.tsv first")
    a = ap.parse_args(argv)
    inp = Inputs(HERE, a.inputs, check=a.check)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = per_screen(inp)
    rows = {lad: panel_rows(d, lad) for lad in ("A", "B")}
    s = pd.concat([summarise(rows[lad]).assign(panel=PANEL[lad]) for lad in ("A", "B")])
    s.to_csv(out / "fig3bc_plotted_mean_sd.tsv", sep="\t", index=False)
    pd.concat([rows[lad].assign(panel=PANEL[lad]) for lad in ("A", "B")]).to_csv(
        out / "fig3bc_per_screen_auprc.tsv", sep="\t", index=False, float_format="%.10g")
    w = weighting_effect(d)
    w.to_csv(out / "fig3bc_weighting_effect.tsv", sep="\t", index=False, float_format="%.4f")
    text_numbers(s, w).to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print(f"wrote 4 tables to {out}")


if __name__ == "__main__":
    main()
