#!/usr/bin/env python3
"""ED / ND labels and WEAK / MID / STRONG tiers of the 8,916 Replogle genome-wide benchmark pairs.

The rule of tier_rule.py (tier(), Q_ED, MIN_PAIR, SCHEMA), imported:
  universe    the non-control pairs of the model input (--pairs; at least 76 cells each)
  ed          pertscan qval_l2_sam < 0.05 of the label run (own target and the 978 listed genes
              excluded; the same 1,000 controls)
  n_deg       Wilcoxon DEGs with the target counted, from the streamed Wilcoxon test of every pair
              against the same controls (labels/deg_counts/streaming_deg_counts.py)
  tier        ND if not ed; WEAK if n_deg <= 5; MID if 6-49; STRONG if >= 50
  intergenic  a non-targeting element tested as a perturbation (NTCelem_*); one that pertscan
              calls ED stays a positive, as in Replogle essential
Labels and DEG counts come from the label input, whose own-target expression is not redrawn.

Inputs: --pairs (perturbation, n_cells), --labels (pertscan pval_df_K562.tsv), --deg-counts
(columns arm, n_deg, n_deg_excl_target) and --deg-counts-listed (columns arm,
n_deg_excl_target_list: without the target and the listed neighbour genes). Writes --out,
<out>_detail.csv and <out>.md5, and refuses to overwrite. Every universe pair must have a label
and a DEG count, or the script stops.

Example:
  python -m labels.tiers.build_tiers_replogle_genome_wide \\
      --pairs labels/tables/replogle_genome_wide/benchmark_pairs.tsv \\
      --labels labels/tables/replogle_genome_wide/significance/pval_df_K562.tsv \\
      --deg-counts labels/tables/replogle_genome_wide/deg_counts.tsv \\
      --deg-counts-listed labels/tables/replogle_genome_wide/deg_counts.tsv \\
      --out tiers.csv
"""
import argparse
import hashlib
import os
import sys

import pandas as pd

from labels.tiers import tier_rule as R

CT, NULL_PREFIX, CONTROL = "K562", "NTCelem_", "control"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--deg-counts", required=True)
    ap.add_argument("--deg-counts-listed", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ARMS, PVAL, DEG, DEGX, OUT = a.pairs, a.labels, a.deg_counts, a.deg_counts_listed, a.out
    detail = OUT.replace(".csv", "_detail.csv")
    for p in (OUT, detail, OUT + ".md5"):
        if os.path.exists(p):
            sys.exit(f"STOP: {p} exists (refusing to overwrite)")

    arms = pd.read_csv(ARMS, sep="\t")
    u = arms[arms.perturbation.astype(str) != CONTROL].copy()
    if (u.n_cells < R.MIN_PAIR).any():
        sys.exit("STOP: a universe pair has < 76 cells")
    if u.perturbation.duplicated().any():
        sys.exit("STOP: duplicate pair in the universe")

    p = pd.read_csv(PVAL, sep="\t")
    p = p[p.cell_type.astype(str) == CT]
    if p.perturbation.duplicated().any():
        sys.exit("STOP: duplicate perturbation in pval_df")
    d = pd.read_csv(DEG, sep="\t", usecols=["arm", "n_deg", "n_deg_excl_target"])
    x = pd.read_csv(DEGX, sep="\t", usecols=["arm", "n_deg_excl_target_list"])

    m = (u.merge(p[["perturbation", "qval_l2_sam"]], on="perturbation", how="left", validate="1:1")
          .merge(d.rename(columns={"arm": "perturbation"}), on="perturbation", how="left",
                 validate="1:1")
          .merge(x.rename(columns={"arm": "perturbation"}), on="perturbation", how="left",
                 validate="1:1"))
    miss = m[m.qval_l2_sam.isna() | m.n_deg.isna()]
    if len(miss):
        sys.exit(f"STOP: {len(miss)} universe pairs lack a label or a DEG count, "
                 f"e.g. {miss.perturbation.head(5).tolist()}")

    m["ct"], m["pert"] = CT, m.perturbation.astype(str)
    m["pair_key"] = m.ct + "|" + m.pert
    m["ed"] = m.qval_l2_sam.astype(float) < R.Q_ED
    m["n_deg"] = m.n_deg.astype(int)
    m["tier"] = [R.tier(e, n) for e, n in zip(m.ed, m.n_deg)]
    m["intergenic"] = m.pert.str.startswith(NULL_PREFIX)
    m = m.sort_values("pair_key").reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    m[R.SCHEMA].to_csv(OUT, index=False)
    m[R.SCHEMA + ["n_deg_excl_target", "n_deg_excl_target_list"]].to_csv(detail, index=False)
    with open(OUT + ".md5", "w") as f:
        for q in (OUT, detail):
            f.write(f"{md5(q)}  {os.path.basename(q)}\n")

    nul = m[m.intergenic]
    print(f"pairs {len(m):,} (non-targeting elements {len(nul)}); ED {int(m.ed.sum()):,} "
          f"({m.ed.mean():.3f} = pooled AUPRC baseline)")
    print("tiers:", m.tier.value_counts().reindex(["ND", "WEAK", "MID", "STRONG"]).to_dict())
    print(f"non-targeting elements called ED: {int(nul.ed.sum())}",
          nul[nul.ed][["pert", "tier"]].values.tolist())
    print("wrote", OUT, "and", detail)
    print(open(OUT + ".md5").read(), end="")


if __name__ == "__main__":
    main()
