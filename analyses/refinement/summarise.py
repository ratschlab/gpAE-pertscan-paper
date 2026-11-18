"""Source data of Supplementary Fig. 3: the optional refinement loop of gpAE.

Every contrast is refined minus single stage at the same number of training steps (positive:
refinement helps), l2 AUPRC of the permutation-calibrated z.
- a, simulations with 70% responding cells: the ten screens of Fig. 3b,c, cap 100, 54,000 steps,
  against the planted labels; mean over the ten screens and a t interval.
- a, simulations with 40% responding cells: three pre-registered screens; mean over screens and a
  paired perturbation bootstrap (10,000 resamples).
- a, Shi: one seed, 27,000 steps, cap 15; paired pair bootstrap (2,000 resamples) on the stored
  per-pair z of the two runs.
- a, Frangieh: the stored contrast of the refinement analysis (refined = mean of seeds 42 and 1),
  sign flipped to refined minus single stage.
- b, Frangieh: the readout of the frozen-weights runs.
- c: the share of the excess gene weight held by the top 1% of genes.

Reads only the files listed in inputs.tsv, from a data-deposit root, and writes:
  supp_fig3a_refinement_effect.tsv    Supplementary Fig. 3a
  supp_fig3b_frozen_weights.tsv       Supplementary Fig. 3b
  supp_fig3c_weight_concentration.tsv Supplementary Fig. 3c
  text_numbers.tsv                    numbers printed in the caption

Example (from the repository root, about 6 seconds):
  python -m analyses.refinement.summarise --inputs <deposit root> --out-dir <dir>
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analyses.common.deposit import Inputs
from analyses.common.simulated_screens import LOW_PENETRANCE, SCREENS, arm_of, tier_auprc
from analyses.refinement import contrasts as K

HERE = Path(__file__).resolve().parent
SCORES = "scores/simulated_screens/{screen}/l2/per_pert_z.csv"
TIERS = "analyses/sim_ladders/screens/{screen}/{tiers}"
SHI_Z = "analyses/refinement/shi_refinement_l2_per_pert_z.csv"
FRANGIEH = "analyses/refinement/frangieh_refinement_contrasts.csv"
FROZEN = "analyses/refinement/frangieh_frozen_weights_readout.txt"
WEIGHTS = "analyses/refinement/gene_weight_concentration.csv"
FRANGIEH_TIERS = "labels/tables/frangieh/tiers.csv"
BB = {"nb": "gpAE-NB", "nbvae": "gpAE-NB", "NB": "gpAE-NB", "cr": "gpAE-CRPS", "crps": "gpAE-CRPS",
      "CRPS": "gpAE-CRPS"}
REFINED, SINGLE = "R100_54k", "L3_100"       # the arms of the simulated screens
PAIR_BOOT = "paired label-stratified pair bootstrap, B 2000 (pair sampling only)"


def screen_ap(inp, screens, method_arms):
    """{(tag, backbone, arm): AUPRC of all planted perturbations} for the l2 statistic, full
    precision."""
    out, cache = {}, {}
    for tag, (series, seed, screen, tiers_file) in screens.items():
        pp = pd.read_csv(inp.path(SCORES.format(screen=screen)))
        tiers = pd.read_csv(inp.path(TIERS.format(screen=screen, tiers=tiers_file)))
        cache[tag] = (pp, tiers)
        for m, g in pp.groupby("method"):
            arm, bb = arm_of(m, tag)
            if arm in method_arms:
                out[(tag, bb, arm)] = (tier_auprc(g, tiers, ["ALL_ED"])["ALL_ED"][0], m)
    return out, cache


def sim70(inp):
    """Ten screens (series A and B, 70% responding cells): per screen refined - single stage; mean,
    s.d. and t interval over the screens, in the screens' sorted order."""
    ap, _ = screen_ap(inp, SCREENS, (REFINED, SINGLE))
    rows = []
    for bb in ("NB", "CRPS"):
        d = [ap[(t, bb, REFINED)][0] - ap[(t, bb, SINGLE)][0] for t in sorted(SCREENS)]
        v = np.asarray(d, float)
        mean, sd, n = float(v.mean()), float(v.std(ddof=1)), len(v)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        rows.append(dict(setting="simulation, 70% responders", backbone=BB[bb], stat="l2",
                         diff=mean,
                         ci_lo=mean - half, ci_hi=mean + half,
                         ci_method="t interval over 10 screens",
                         n="10 screens (5 seeds x 2 ladders)",
                         per_unit=";".join(f"{x:+.4f}" for x in d)))
    return rows


def sim40(inp):
    """Three pre-registered screens (40% responding cells): mean over screens of refined - single
    stage, 95% CI of the paired perturbation bootstrap."""
    ap, cache = screen_ap(inp, LOW_PENETRANCE, (REFINED, SINGLE))
    rows = []
    for bb in ("NB", "CRPS"):
        tags = list(LOW_PENETRANCE)
        ds = [ap[(t, bb, REFINED)][0] - ap[(t, bb, SINGLE)][0] for t in tags]
        scr = [(cache[t][0], cache[t][1], ap[(t, bb, REFINED)][1], ap[(t, bb,
                                                                       SINGLE)][1]) for t in tags]
        bd = K.boot_diff(scr)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        rows.append(dict(setting="simulation, 40% responders", backbone=BB[bb], stat="l2",
                         diff=float(np.mean(ds)), ci_lo=float(lo), ci_hi=float(hi),
                         ci_method="paired arm bootstrap (pre-registered)", n="3 screens",
                         per_unit=";".join(f"{x:+.4f}" for x in ds)))
    return rows


def shi(inp):
    """Shi, seed 42: refined (three refined continuations, final model) - single stage, both 27,000
    steps, gene-weight cap 15; pair bootstrap."""
    d, _ = K.read_z(inp.path(SHI_Z))
    rows = []
    for bb in ("nbvae", "crps"):
        # row keys of the deposited table: R0 = the refined run (final model), L3 = the single stage
        ref, one = f"{bb}_R0_final_tgimp", f"{bb}_L3_final_tgimp"
        a = d[d.method == ref].set_index(["cell_type", "perturbation"])
        b = d[d.method == one].set_index(["cell_type", "perturbation"])
        idx = a.index.intersection(b.index)
        assert len(idx) == len(a) == len(b), bb
        y = a.loc[idx, "is_tp"].astype(str).str.lower().isin(["true", "1", "1.0"]).to_numpy()
        za, zb = a.loc[idx, "z"].to_numpy(float), b.loc[idx, "z"].to_numpy(float)
        pa, pb = K.ap_fast(y, za), K.ap_fast(y, zb)
        bt = K.paired_boot(y, {"r": za, "s": zb})
        lo, hi, _ = K.ci(bt["r"] - bt["s"])
        rows.append(dict(setting="Shi", backbone=BB[bb], stat="l2", diff=pa - pb, ci_lo=lo,
                         ci_hi=hi,
                         ci_method=PAIR_BOOT, n=f"{len(y)} pairs, {int(y.sum())} positives",
                         refined=pa, single=pb))
    return rows


def frangieh(inp):
    """Frangieh: the stored contrast single stage - refined (refined = mean of two seeds),
    flipped."""
    c = pd.read_csv(inp.path(FRANGIEH))
    # contrast key of the stored table: L3 = single stage, R-base = refined (mean of two seeds)
    c = c[(c.contrast == "L3 - R-base seed mean (54k vs 54k)") & (c.partition == "ALL") &
          (c.stat == "l2")]
    return [dict(setting="Frangieh", backbone=BB[r.backbone], stat=r.stat, diff=-r.diff,
                 ci_lo=-r.hi, ci_hi=-r.lo, ci_method=PAIR_BOOT, n=f"{int(r.n_pos)} positives")
            for r in c.itertuples(index=False)]


def frozen(inp):
    """Frangieh, seed 42: refined, refined with the weights frozen at their first estimate, and
    single stage, from the readout of the frozen-weights runs (3 decimals). Refined = frozen -
    (frozen - refined)."""
    t = open(inp.path(FROZEN)).read()
    rows = []
    for lab in ("gpAE-NB", "gpAE-CRPS"):
        # readout labels: FROZEN = weights frozen, L3 = single stage, R0 = refined (seed 42)
        f54 = float(re.search(rf"{lab} FROZEN weights\s+54k\s+([0-9.]+)", t).group(1))
        l3 = float(re.search(rf"{lab} L3 one stage\s+54k\s+([0-9.]+)", t).group(1))
        blk = t[t.index(f"contrasts [l2, {lab}]"):]
        fr0 = re.search(r"F - R0 .*?pooled ([+-][0-9.]+) \[([+-][0-9.]+), ([+-][0-9.]+)\]", blk)
        rows += [dict(backbone=lab, arm="refined (weights re-estimated)",
                      l2_auprc=f54 - float(fr0.group(1))),
                 dict(backbone=lab, arm="refined schedule, weights frozen", l2_auprc=f54),
                 dict(backbone=lab, arm="single stage", l2_auprc=l3)]
    return pd.DataFrame(rows)


def weights(inp):
    """Share of the excess gene weight in the top 1% of genes: single stage and refined round 3."""
    w = pd.read_csv(inp.path(WEIGHTS))
    keep = {("Shi-D", "nbvae"): ("Shi", "gpAE-NB"), ("Shi-D", "crps"): ("Shi", "gpAE-CRPS"),
            ("Frangieh-D", "nb42"): ("Frangieh", "gpAE-NB"),
            ("Frangieh-D", "crps42"): ("Frangieh", "gpAE-CRPS")}
    rows = []
    for (ds, run), (name, bb) in keep.items():
        s = w[(w.dataset == ds) & (w.run == run)].set_index("tag")
        rows.append(dict(dataset=name, backbone=bb, single_stage=s.loc["u", "share_top1pct"],
                         refined_round3=s.loc["r3", "share_top1pct"]))
    return pd.DataFrame(rows)


def text_numbers(inp, a):
    """The counts and settings the caption prints."""
    sh = [r for r in a if r["setting"] == "Shi"][0]
    fr = [r for r in a if r["setting"] == "Frangieh"][0]
    ft = pd.read_csv(inp.path(FRANGIEH_TIERS))
    assert int(ft.ed.sum()) == int(fr["n"].split()[0])
    lam = []
    for tag, (series, seed, screen, tiers_file) in LOW_PENETRANCE.items():
        t = pd.read_csv(inp.path(TIERS.format(screen=screen, tiers=tiers_file)))
        lam += list(t.loc[t.tier != "ND", "lambda_log2fc"])
    item = "Supplementary Fig. 3a"
    rows = [(item, "simulations, 70% responding cells: screens", len(SCREENS)),
            (item, "simulations, 40% responding cells: screens", len(LOW_PENETRANCE)),
            (item, "40% responding cells: smallest |log2 FC| in responding cells", min(lam)),
            (item, "40% responding cells: largest |log2 FC| in responding cells", max(lam)),
            (item, "40% responding cells: bootstrap resamples", K.BOOT_SIM_N),
            (item, "Shi and Frangieh: bootstrap resamples", K.BOOT_SHI_B),
            (item, "Shi: pairs", int(sh["n"].split()[0])),
            (item, "Shi: positive pairs", int(sh["n"].split()[2])),
            (item, "Frangieh: pairs", len(ft)),
            (item, "Frangieh: positive pairs", int(fr["n"].split()[0]))]
    return pd.DataFrame({"item": [r[0] for r in rows], "quantity": [r[1] for r in rows],
                         "value": pd.Series([r[2] for r in rows], dtype=object)})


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
    rows = sim70(inp) + sim40(inp) + shi(inp) + frangieh(inp)
    cols = ["setting", "backbone", "stat", "diff", "ci_lo", "ci_hi", "ci_method", "n"]
    pd.DataFrame(rows)[cols].to_csv(out / "supp_fig3a_refinement_effect.tsv", sep="\t", index=False,
                                    float_format="%.10g")
    frozen(inp).to_csv(out / "supp_fig3b_frozen_weights.tsv", sep="\t", index=False,
                       float_format="%.10g")
    weights(inp).to_csv(out / "supp_fig3c_weight_concentration.tsv", sep="\t", index=False,
                        float_format="%.10g")
    text_numbers(inp, rows).to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print(f"wrote 4 tables to {out}")


if __name__ == "__main__":
    main()
