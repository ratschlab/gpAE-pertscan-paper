"""The three pair lists that the replication jobs of Fig. 2c score, from the master tables.

A pair is a (cell type or condition, perturbation) with at least 76 cells. Groups come from the
calls
on all cells: both tests (pertscan SAM q < 0.05 and E-test BH q < 0.05), pertscan only, E-test only,
not detected, and the true-negative perturbations ("control arm").
  guide_split_pairs.tsv          Shi: every called and true-negative pair, plus 300 not-detected
  pairs
                                 per cell type drawn at random (numpy.random.default_rng(20261105));
                                 read by guide_split.py and half_agreement.py
  half_agreement_pairs_k562.tsv  Replogle essential: every pair
  frangieh_pairs.tsv             Frangieh: every pair
With --check-dir the lists are compared with the copies there (exit 1 on any difference).

    python -m analyses.call_evidence.make_pair_lists --master-dir master --out-dir pairs
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

MAS = None          # the master tables' folder, set by main()


def groups(ds):
    m = pd.read_csv(os.path.join(MAS, f"master_{ds}.tsv"), sep="\t", low_memory=False)
    m = m[m.retained_ge76.astype(bool)].copy()
    ps, et = m.pertscan_call.astype(bool), m.etest_call_bh.astype(bool)
    nul = m.nontargeting.astype(bool)
    m["grp"] = np.select([nul, ps & et, ps & ~et, ~ps & et], ["control arm", "both", "PS_only",
                                                              "ET_only"], "neither")
    return m


def shi():
    m = groups("shi")
    rng = np.random.default_rng(20261105)
    keep = m[m.grp.isin(["control arm", "both", "PS_only", "ET_only"])]
    nd = m[m.grp == "neither"]
    samp = pd.concat([g.iloc[rng.choice(len(g), size=min(300, len(g)), replace=False)]
                      for _, g in nd.groupby("partition_label")])
    return pd.concat([keep, samp])[["partition_label", "arm", "grp", "n_cells", "deg_n",
                                    "pertscan_z"]].rename(
        columns={"partition_label": "cell_type", "arm": "perturbation"})


def full(ds, cols=("partition", "arm", "grp", "n_cells")):
    return groups(ds)[list(cols)].rename(columns={"partition": "cell_type", "arm": "perturbation"})


def main():
    global MAS
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--master-dir", required=True, help="folder of master_<dataset>.tsv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-dir", help="compare with the lists in this folder")
    a = ap.parse_args()
    MAS = a.master_dir
    os.makedirs(a.out_dir, exist_ok=True)
    bad = 0
    for name, df in (("guide_split_pairs.tsv", shi()), ("half_agreement_pairs_k562.tsv",
                                                        full("k562")),
                     ("frangieh_pairs.tsv", full("frangieh"))):
        df.to_csv(os.path.join(a.out_dir, name), sep="\t", index=False)
        if not a.check_dir:
            print(f"{name}: {len(df)} pairs, {df.grp.value_counts().to_dict()}")
            continue
        new = pd.read_csv(io.StringIO(df.to_csv(sep="\t", index=False)), sep="\t", dtype=str)
        old = pd.read_csv(os.path.join(a.check_dir, name), sep="\t", dtype=str)
        same = new.shape == old.shape and bool((new.fillna("") == old.fillna("")).all().all())
        print(f"{name}: {len(new)} pairs, {new.grp.value_counts().to_dict()}, identical: {same}")
        bad += not same
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
