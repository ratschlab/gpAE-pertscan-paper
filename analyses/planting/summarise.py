#!/usr/bin/env python3
"""Planting non-responders into real perturbations: the source data of Fig. 5c.

For 30 detected perturbations each of Replogle essential and Frangieh (10 per tier), control cells
were planted as non-responders at 0, 25, 50 and 75% of the perturbed group (prepare_arms.py), and
recovery.py measured, per arm and test, the overlap of the arm's top 50 genes with the top 50
Wilcoxon genes of the pair's held-out half (overlap50). This script turns those measurements into
gpAE-Welch's gain over Welch, at each of the five training seeds and across them:
  - per pair, overlap50 is averaged over the two cross-fitted halves and, for gpAE-Welch, over the
    two classifier seeds; the gain is the per-pair difference gpAE-Welch minus Welch;
  - per seed, the mean gain over the 30 pairs (the faint markers of Fig. 5c);
  - across seeds, the mean of the five per-seed means, with a seed x pair bootstrap 95% CI: per
    replicate the pairs are resampled within tier (the same draw for every seed) and the seeds with
    replacement; B = 4,000, a fresh numpy default_rng(20261101) for each dataset, backbone and
    fraction.
Welch and Wilcoxon do not depend on the training seed; the script checks that their overlaps are
the same in every seed. Main panel: gpAE-NB; the table also has gpAE-CRPS (not drawn).

Inputs (inputs.tsv), per dataset (replogle_essential, frangieh): design_arms.tsv (prepare_arms.py)
and seed<s>/recovery_long.tsv for the seeds 42, 1, 2, 3, 4 (recovery.py). The tables keep the
design's dataset keys k562 (Replogle essential) and frangiehD (Frangieh).
Outputs (--out-dir): fig5c.tsv.

Example (from the repository root):
    python -m analyses.planting.summarise --inputs <deposit root> --out-dir planting_out
"""
import argparse
import os

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

FOLDER = os.path.dirname(os.path.abspath(__file__))
FRACS = [0.0, 0.25, 0.5, 0.75]
SEEDS = ["42", "1", "2", "3", "4"]
# deposit folder -> (key in the design tables, dataset)
DATASETS = {"replogle_essential": ("k562", "Replogle essential"),
            "frangieh": ("frangiehD", "Frangieh")}
BACKBONES = {"rw_nb": "gpAE-NB", "rw_crps": "gpAE-CRPS"}   # gpAE-Welch of each backbone
REFERENCE = "welch_unw"                                       # unweighted Welch
YARDSTICK = "wilcoxon50"                                      # top-50 Wilcoxon genes, held-out half
B, RNG_FIVE_SEEDS = 4000, 20261101


def family(m):
    """the test of a method name; gpAE-Welch's two classifier seeds (rw_nb_s1, rw_nb_s2) are one"""
    return m.rsplit("_s", 1)[0] if (m.startswith("rw_") or m.startswith("rwpos_")) else m


def per_pair(rec, arms):
    """per pair, planted fraction, test and yardstick: overlap50 and AP averaged over the two halves
    (and the classifier seeds); wide, one column per measure and test"""
    rec = rec.merge(arms, on="arm_id")      # arms without a half (anchor arms) drop out
    rec["family"] = rec["method"].map(family)
    pp = (rec.groupby(["dataset", "pair_key", "tier", "f", "family", "yardstick"], as_index=False)
          .agg(overlap50=("overlap50", "mean"), ap=("ap", "mean")))
    w = pp.pivot_table(index=["dataset", "yardstick", "pair_key", "tier", "f"], columns="family",
                       values=["overlap50", "ap"])
    w.columns = [f"{v}|{fm}" for v, fm in w.columns]
    return w.reset_index()


def boot_five_seeds(mat, tiers):
    """mat: pairs x seeds (per-pair gains). Seed x pair bootstrap of the mean over seeds of the
    pair means: (mean, lo, hi)."""
    rng = np.random.default_rng(RNG_FIVE_SEEDS)
    idx_by_tier = [np.where(tiers == t)[0] for t in sorted(set(tiers))]
    n_s = mat.shape[1]
    bs = np.empty(B)
    for i in range(B):
        rows = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in idx_by_tier])
        cols = rng.integers(0, n_s, n_s)
        bs[i] = mat[np.ix_(rows, cols)].mean()
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(mat.mean()), float(lo), float(hi)


def gains(wides, method, f):
    """pairs x seeds matrix of the per-pair gain of `method` over Welch, and the pairs' tiers"""
    cols, tiers = [], None
    for s in SEEDS:
        g = wides[s]
        x = g[(g.yardstick == YARDSTICK) & (g.f == f)].set_index("pair_key").sort_index()
        cols.append((x[f"overlap50|{method}"] - x[f"overlap50|{REFERENCE}"]).rename(s))
        tiers = x["tier"]
    mat = pd.concat(cols, axis=1).dropna()
    return mat, tiers.reindex(mat.index).values


def check_baselines(wides, key):
    """unweighted Welch and Wilcoxon are the same in every training seed"""
    base = wides[SEEDS[0]].set_index(["yardstick", "pair_key", "f"])
    for s in SEEDS[1:]:
        o = wides[s].set_index(["yardstick", "pair_key", "f"])
        for c in ("overlap50|welch_unw", "overlap50|wilcoxon"):
            if not np.allclose(base[c].sort_index(), o[c].sort_index()):
                raise ValueError(f"{key} seed {s}: {c} differs from seed {SEEDS[0]}")


def fig5c_table(inp):
    rows = []
    for method, backbone in BACKBONES.items():
        for folder, (key, name) in DATASETS.items():
            arms = pd.read_csv(inp.path(f"analyses/planting/{folder}/design_arms.tsv"), sep="\t")
            wides = {s: per_pair(pd.read_csv(inp.path(
                f"analyses/planting/{folder}/seed{s}/recovery_long.tsv"), sep="\t"), arms)
                for s in SEEDS}
            check_baselines(wides, key)
            for f in FRACS:
                mat, tiers = gains(wides, method, f)
                est, lo, hi = boot_five_seeds(mat.values, tiers)
                r = dict(dataset=name, backbone=backbone, planted_fraction=f, gain=est, ci_lo=lo,
                         ci_hi=hi, n_seeds=mat.shape[1], n_pairs=mat.shape[0])
                r.update({f"seed{s}": v for s, v in zip(mat.columns, mat.mean(axis=0).values)})
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    t = fig5c_table(inp)
    os.makedirs(a.out_dir, exist_ok=True)
    t.to_csv(os.path.join(a.out_dir, "fig5c.tsv"), sep="\t", index=False)
    print(t.round(4).to_string(index=False))
    print(f"[planting] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
