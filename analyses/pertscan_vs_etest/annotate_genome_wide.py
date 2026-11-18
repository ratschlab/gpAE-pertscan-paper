"""The annotated per-perturbation table of Replogle genome-wide (Fig. 2a, 2b, 2d, Extended Data
Fig. 2b): the base table of the screen with its pertscan and E-test columns replaced by the runs of
this paper.

The base table has one row per tested perturbation (9,771, of which 249 are non-targeting elements
tested as perturbations): cells, the q and z of a pertscan run that excluded only the own target
(`full_*`) and of a run with a control-only null (`control_*`), an E-test with the own target
removed (`E_p`, `E_q`), the call groups of these runs, the growth effect of the perturbation in two
growth screens (`horlbeck`, `companion`: minus gamma), whether its target is measured and whether it
is a non-targeting element (`ntc`). This script keeps that table and replaces:
- `full_q`, `full_z`: q and z of the pertscan run of `labels/configs/replogle_genome_wide.yaml` (own
  target and the 978 listed CRISPRi neighbours excluded): `qval_l2_sam` of
  significance/pval_df_K562.tsv and `z_l2` of stats/sam_fdr_df.tsv;
- `E_p`, `E_q`: p and Benjamini-Hochberg q (over all 9,771 perturbations) of the E-test on 50 PCs of
  all genes with the own target kept (`baselines/etest/`, the combined table etest_all_arms.tsv);
- `full_group`, `control_group`: the groups of the new calls (q < 0.05) against the pertscan run
  named in the column.
The replaced values are kept as `<column>_base`. Every other column stays as it is; the
control-null columns come from the base table and no paper item uses them.

    python -m analyses.pertscan_vs_etest.annotate_genome_wide --base all_arms_annotated.tsv \
        --pertscan-q labels/tables/replogle_genome_wide/significance/pval_df_K562.tsv \
        --pertscan-stats replogle_genome_wide_sam_fdr_df.tsv \
        --etest etest/replogle_genome_wide_50pc/combined/etest_all_arms.tsv \
        --out all_arms_rescored.tsv.gz

A .gz output is written without a file name or time stamp in its header, so the same table always
gives the same bytes.
"""
import argparse
import gzip

import numpy as np
import pandas as pd

ALPHA = 0.05
REPLACED = ["full_q", "full_z", "E_p", "E_q"]
GROUPS = ["Both", "PertScan only", "E-test only"]       # else "Neither"


def annotate(base, pertscan_q, pertscan_stats, etest):
    """The base table with pertscan and E-test columns replaced, the old values as <column>_base."""
    d = base.rename(columns={base.columns[0]: "arm"}).copy()
    assert d.arm.is_unique and len(d) == len(pertscan_q) == len(etest)
    for c in REPLACED:
        d[c + "_base"] = d[c]
    q = pertscan_q.set_index("perturbation").qval_l2_sam
    z = pertscan_stats.set_index("perturbation").z_l2
    e = etest.set_index("perturbation")
    d["full_q"] = d.arm.map(q).to_numpy()
    d["full_z"] = d.arm.map(z).to_numpy()
    d["E_p"] = d.arm.map(e.pvalue).to_numpy()
    d["E_q"] = d.arm.map(e.q_bh).to_numpy()
    assert d[REPLACED].notna().all().all(), "a perturbation is missing from the runs"
    et = d.E_q < ALPHA
    for null, col in (("full", "full_q"), ("control", "control_q")):
        ps = d[col] < ALPHA
        d[f"{null}_group"] = np.select([ps & et, ps & ~et, ~ps & et], GROUPS, "Neither")
    return d


def write_table(d, out):
    """Write the table as TSV; gzip-compressed, without name or time stamp, if out ends in .gz."""
    text = d.to_csv(sep="\t", index=False).encode()
    with open(out, "wb") as raw:
        if out.endswith(".gz"):
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                gz.write(text)
        else:
            raw.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="the base table (first column: perturbation)")
    ap.add_argument("--pertscan-q", required=True, help="pertscan significance/pval_df_K562.tsv")
    ap.add_argument("--pertscan-stats", required=True, help="pertscan stats/sam_fdr_df.tsv")
    ap.add_argument("--etest", required=True, help="the E-test's combined etest_all_arms.tsv")
    ap.add_argument("--out", required=True, help="output table (.tsv or .tsv.gz)")
    a = ap.parse_args()
    d = annotate(pd.read_csv(a.base, sep="\t"), pd.read_csv(a.pertscan_q, sep="\t"),
                 pd.read_csv(a.pertscan_stats, sep="\t"), pd.read_csv(a.etest, sep="\t"))
    write_table(d, a.out)
    print(f"{len(d)} perturbations; pertscan calls {int((d.full_q < ALPHA).sum())}, "
          f"E-test calls {int((d.E_q < ALPHA).sum())} -> {a.out}")


if __name__ == "__main__":
    main()
