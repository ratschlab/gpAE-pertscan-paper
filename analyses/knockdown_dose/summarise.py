#!/usr/bin/env python3
"""Replogle essential: gpAE-Welch's gain over Welch by the fraction of cells with the target knocked
down, five training seeds: the source data of Extended Data Fig. 5c.

Per seed and backbone, knockdown_bins.py takes the median over detected (ED) perturbations of
LR10 = ln(gpAE-Welch top-10 signal / Welch top-10 signal) in four bins of the fraction of a
perturbation's cells whose own target is knocked down (<= 0.6, 0.6-0.8, 0.8-0.9, > 0.9; own-target
mixture estimate of analyses/penetrance/). This script summarises those medians over the five
seeds: mean, min and max per tier and bin, for gpAE-NB (nb_*) and gpAE-CRPS (crps_*). The figure
shows tier ALL (all ED perturbations); n is the number of perturbations in a bin, the same in
every seed (checked).

Inputs (inputs.tsv): bins_by_seed.csv (knockdown_bins.py).
Outputs (--out-dir): ed_fig5c.tsv.

Example (from the repository root):
    python -m analyses.knockdown_dose.summarise --inputs <deposit root> --out-dir knockdown_out
"""
import argparse
import os

import pandas as pd

from analyses.common.deposit import Inputs

FOLDER = os.path.dirname(os.path.abspath(__file__))
BINS = "analyses/knockdown_dose/bins_by_seed.csv"


def five_seed_bins(d):
    """mean, min and max over the seeds of the per-seed median LR10, per tier and bin"""
    if (d.groupby(["tier", "bin"]).n.nunique() != 1).any():
        raise ValueError("the number of perturbations in a bin differs between seeds")
    return d.groupby(["tier", "bin"]).agg(
        n=("n", "first"), nb_mean=("med_LR10_nb", "mean"), nb_min=("med_LR10_nb", "min"),
        nb_max=("med_LR10_nb", "max"), crps_mean=("med_LR10_crps", "mean"),
        crps_min=("med_LR10_crps", "min"), crps_max=("med_LR10_crps", "max"),
        n_seeds=("seed", "nunique")).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    g = five_seed_bins(pd.read_csv(inp.path(BINS)))
    os.makedirs(a.out_dir, exist_ok=True)
    g.to_csv(os.path.join(a.out_dir, "ed_fig5c.tsv"), sep="\t", index=False)
    print(g[g.tier == "ALL"].round(4).to_string(index=False))
    print(f"[knockdown_dose] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
