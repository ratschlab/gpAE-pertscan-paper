#!/usr/bin/env python3
"""Replogle essential: Wilcoxon DEG counts per perturbation with pertscan's gene exclusions applied.

Source: the per-perturbation gene-test tables of gene_tests.py (one CSV per perturbation, columns
gene, welch_pval/qval, wilcox_pval/qval; Benjamini-Hochberg across the genes of the perturbation).
A DEG is a gene with wilcox_qval < --q. The q-values are not re-adjusted after genes are removed:
removed genes are left out of the count only.

Counts per perturbation:
  n_deg_all         every gene                                  (must equal the stored counts)
  n_deg_ex_target   own target removed (gene == perturbation label)
  n_deg_ex_tn       own target and the perturbation's rows in pertscan's exclusion list removed
                    (replogle_essential_excluded_genes.tsv: CRISPRi neighbours and 2 own-target
                    alias rows): the genes pertscan does not see. Fig. 2b and Supplementary
                    Table 10 use this count.
n_deg_all, the count with the target, is the n_deg of the tiers.

Writes <out>_per_arm.tsv and one headerless count table (<path><TAB><n>) per definition:
<out>_degcounts_all.tsv, _ex_target.tsv, _ex_target_nbr.tsv, and <out>_summary.json.

Example:
  python -m labels.deg_counts.replogle_essential_deg_counts --deg-dir gene_tests/s0_q0.05 \\
      --stored-counts replogle_essential_deg_counts_with_target.tsv \\
      --exclude-tsv labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv \\
      --labels labels/tables/replogle_essential/significance/pval_df_K562.tsv \\
      --out replogle_essential_deg
"""
import argparse
import glob
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--deg-dir", required=True)
    ap.add_argument("--stored-counts", required=True,
                    help="headerless <path><TAB><n_deg> table of the gene-test run "
                         "(make_count_table.py)")
    ap.add_argument("--exclude-tsv", required=True)
    ap.add_argument("--labels", required=True, help="pval_df_K562.tsv (the 1,957 tested arms)")
    ap.add_argument("--cell-type", default="K562")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--out", required=True, help="output prefix (refuses to overwrite)")
    a = ap.parse_args()
    if glob.glob(a.out + "_*"):
        raise SystemExit(f"refuse: outputs with prefix {a.out} exist")

    ex = pd.read_csv(a.exclude_tsv, sep="\t")
    ex_by = ex.groupby("perturbation").gene.apply(lambda s: set(map(str, s))).to_dict()
    tested = set(pd.read_csv(a.labels, sep="\t").perturbation.astype(str))
    stored = pd.read_csv(a.stored_counts, sep="\t", header=None, names=["path", "n"])
    stored["perturbation"] = stored.path.str.replace(r"^.*baseline_" + re.escape(a.cell_type)
                                                     + "__", "", regex=True) \
                                         .str.replace(r"\.csv$", "", regex=True)
    stored = stored.set_index("perturbation").n.to_dict()

    rows = []
    pat = re.compile(r"baseline_" + re.escape(a.cell_type) + r"__(.+)\.csv$")
    files = sorted(glob.glob(os.path.join(a.deg_dir, f"baseline_{a.cell_type}__*.csv")))
    for f in files:
        p = pat.search(os.path.basename(f)).group(1)
        d = pd.read_csv(f, usecols=["gene", "wilcox_qval", "welch_qval"])
        g = d.gene.astype(str)
        sig = (d.wilcox_qval < a.q).values
        nb = ex_by.get(p, set())
        S = nb | {p}
        rows.append(dict(
            perturbation=p, tested_arm=p in tested, n_genes_tested=len(d),
            n_deg_all=int(sig.sum()),
            n_deg_ex_target=int((sig & (g != p).values).sum()),
            n_deg_ex_tn=int((sig & ~g.isin(S).values).sum()),
            n_deg_welch_all=int((d.welch_qval < a.q).sum()),
            target_in_table=bool((g == p).any()),
            target_is_deg=bool((sig & (g == p).values).any()),
            n_excl_listed=len(nb), n_excl_in_table=int(g.isin(nb).sum()),
            n_excl_deg=int((sig & g.isin(nb).values).sum()),
            stored_n=stored.get(p, np.nan)))
    R = pd.DataFrame(rows)
    R["stored_match"] = R.n_deg_all == R.stored_n
    R.to_csv(a.out + "_per_arm.tsv", sep="\t", index=False)
    for col, tag in [("n_deg_all", "all"), ("n_deg_ex_target", "ex_target"),
                     ("n_deg_ex_tn", "ex_target_nbr")]:
        R.assign(path=[os.path.join(a.deg_dir, f"baseline_{a.cell_type}__{p}.csv")
                       for p in R.perturbation])[["path", col]] \
            .to_csv(f"{a.out}_degcounts_{tag}.tsv", sep="\t", index=False, header=False)
    summ = dict(n_files=len(R), n_tested_arms_with_file=int(R.tested_arm.sum()),
                tested_arms_without_file=sorted(tested - set(R.perturbation)),
                stored_match_all=bool(R.stored_match.all()),
                n_stored_mismatch=int((~R.stored_match).sum()),
                n_target_is_deg=int(R.target_is_deg.sum()),
                n_arms_with_excl_deg=int((R.n_excl_deg > 0).sum()),
                exclude_tsv_md5=md5(a.exclude_tsv), stored_counts_md5=md5(a.stored_counts),
                labels_md5=md5(a.labels), q=a.q, deg_dir=a.deg_dir)
    json.dump(summ, open(a.out + "_summary.json", "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
