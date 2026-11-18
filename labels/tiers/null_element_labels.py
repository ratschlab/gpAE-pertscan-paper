#!/usr/bin/env python3
"""Label sets of a Replogle tier table with the non-targeting elements counted or forced negative.

Rule: a non-targeting element that pertscan calls ED counts as a positive in the labels the paper
uses (its tier follows the tier rule like any pair). A sensitivity label set forces every
non-targeting element negative (ed = False, tier = ND). This script does not change the inputs of
the rule. It reads the tier table of tier_rule.py (columns pair_key, ct, pert, ed, n_deg,
qval_l2_sam, tier, n_cells, intergenic; intergenic = the --null-prefix elements) and writes
  <tiers>_armsneg.csv            the sensitivity label set (same columns, same rows, every
                                 non-targeting element negative)
  <tiers>_nullarm_readout.txt    the non-targeting elements in the universe, which of them are ED
                                 (q, n_deg, tier), and the positives, negatives and tier counts of
                                 both label sets

Example:
  python -m labels.tiers.null_element_labels --tiers tiers.csv --null-prefix NTCelem_
"""
import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

SCHEMA = ["pair_key", "ct", "pert", "ed", "n_deg", "qval_l2_sam", "tier", "n_cells", "intergenic"]
ORDER = ["WEAK", "MID", "STRONG", "ND"]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def tally(t):
    c = t.tier.value_counts().reindex(ORDER, fill_value=0)
    return (f"positives (ED) {int(t.ed.sum()):,}, negatives {int((~t.ed).sum()):,}; "
            + ", ".join(f"{k} {int(v):,}" for k, v in c.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tiers", required=True)
    ap.add_argument("--null-prefix", default="NTCelem_")
    a = ap.parse_args()
    src = Path(a.tiers)
    neg = src.with_name(src.stem + "_armsneg.csv")
    txt = src.with_name(src.stem + "_nullarm_readout.txt")
    for p in (neg, txt):
        if p.exists():
            sys.exit(f"FATAL: {p} exists -- refusing to overwrite")
    t = pd.read_csv(src)
    if list(t.columns) != SCHEMA:
        sys.exit(f"FATAL: {src} does not have the tier-table columns {SCHEMA}")
    t["ed"] = t.ed.astype(str).str.lower().map({"true": True, "false": False})
    t["intergenic"] = t.intergenic.astype(str).str.lower().map({"true": True, "false": False})
    if t[["ed", "intergenic"]].isna().any().any():
        sys.exit("FATAL: non-boolean ed / intergenic values")
    arm = t.pert.astype(str).str.startswith(a.null_prefix)
    if not (arm == t.intergenic).all():
        sys.exit(f"FATAL: the intergenic flag != the {a.null_prefix} prefix (was the builder run "
                 f"with --null-prefix {a.null_prefix}?)")
    s = t.copy()
    s.loc[arm, "ed"] = False
    s.loc[arm, "tier"] = "ND"
    s[SCHEMA].to_csv(neg, index=False)
    ed_arms = t[arm & t.ed].sort_values("qval_l2_sam")
    L = [f"Non-targeting elements in the tier table -- {src.name} (md5 {md5(src)})",
         f"universe: {len(t):,} pairs = {int((~arm).sum()):,} targets + {int(arm.sum())} "
         f"non-targeting elements ({a.null_prefix}*, >= 76 cells; elements of 40-75 cells are "
         f"tested by pertscan and enter the calibration gate, but are not benchmark pairs)",
         f"non-targeting elements called ED: {len(ed_arms)}/{int(arm.sum())}"]
    L += [f"    {r.pert}  q={r.qval_l2_sam:.4g}  n_deg={r.n_deg}  tier={r.tier}  "
          f"n_cells={r.n_cells}" for r in ed_arms.itertuples()]
    L += [f"LABELS OF THE PAPER (an ED non-targeting element counts as positive): {tally(t)}",
          f"SENSITIVITY label set (non-targeting elements forced negative) -> {neg.name} "
          f"(md5 {md5(neg)}): {tally(s)}",
          f"targets only: {tally(t[~arm])}"]
    txt.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[nullarm] DONE: non-targeting elements ED {len(ed_arms)}/{int(arm.sum())}", flush=True)


if __name__ == "__main__":
    main()
