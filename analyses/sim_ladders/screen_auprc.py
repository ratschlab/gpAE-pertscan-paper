"""Per-screen AUPRC of every scored latent on the simulated screens.

For each screen and statistic, reads the scorer's per-pair z (`metrics/per_pert_z.csv` of
`scoring/benchmark_permutation_null.py`, guide-pool null) and the screen's tier table, and writes
one row per latent and tier: the arm and backbone the latent belongs to, the AUPRC of the tier's
planted perturbations against all 117 null perturbations, the AUROC, positives, negatives and the
prevalence (`analyses/common/simulated_screens.py`). summarise.py computes the same values for the
l2 statistic from the deposit; this script writes them for any set of screens and statistics.

Inputs:
  --scores  folder holding <screen>/<statistic>/per_pert_z.csv
  --screens folder holding <screen>/pair_tiers_lambda.csv (series A, P) or pair_tiers_size.csv (B)
Output: --out, a TSV with columns ladder, screen_tag, screen_seed, statistic, method, arm_code,
backbone, tier, n_pos, n_neg, ap, auroc, chance (10 significant digits).

Example (from the repository root):
  python -m analyses.sim_ladders.screen_auprc --scores <deposit>/scores/simulated_screens \\
      --screens <deposit>/analyses/sim_ladders/screens --statistics l2 --out screen_auprc.tsv
"""
import argparse
import os

import pandas as pd

from analyses.common.simulated_screens import LOW_PENETRANCE, SCREENS, screen_auprc

STATISTICS = ("l2", "energy", "silhouette")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True, help="folder of <screen>/<statistic>/per_pert_z.csv")
    ap.add_argument("--screens", required=True, help="folder of <screen>/<tier table>")
    ap.add_argument("--statistics", default=",".join(STATISTICS))
    ap.add_argument("--series", default="A,B", help="screen series: A, B and/or P")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    series = set(a.series.split(","))
    screens = {t: v for t, v in {**SCREENS, **LOW_PENETRANCE}.items() if v[0] in series}
    out = []
    for tag, (ser, seed, screen, tiers_file) in screens.items():
        tiers = pd.read_csv(os.path.join(a.screens, screen, tiers_file))
        for stat in a.statistics.split(","):
            f = os.path.join(a.scores, screen, stat, "per_pert_z.csv")
            if not os.path.exists(f):
                print(f"[screen_auprc] {screen} {stat}: no per-pair table, skipped")
                continue
            pp = pd.read_csv(f)
            d = screen_auprc(pp, tiers, tag, ser)
            d.insert(0, "statistic", stat)
            d.insert(0, "screen_seed", seed)
            d.insert(0, "ladder", ser)
            out.append(d)
    d = pd.concat(out, ignore_index=True)
    cols = ["ladder", "screen_tag", "screen_seed", "statistic", "method", "arm_code", "backbone",
            "tier", "n_pos", "n_neg", "ap", "auroc", "chance"]
    d[cols].to_csv(a.out, sep="\t", index=False, float_format="%.10g")
    print(f"[screen_auprc] {len(d)} rows -> {a.out}")


if __name__ == "__main__":
    main()
