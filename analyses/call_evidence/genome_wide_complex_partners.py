"""The complex-partner row of Replogle genome-wide in Fig. 2c, with the rules of the Shi row: pairs
with at least 76 cells, non-targeting elements excluded, anchors = perturbations called by both
tests, complexes = Complex Portal 2026-10-17 and CORUM 5.3 human entries restricted to the tested
genes (at least two members). Uses complex_map.py unchanged, the calls of the annotated table
(pertscan with the own target and the 978 listed CRISPRi neighbours excluded; the E-test with the
target kept) and numpy.random.default_rng(20261106) for the permutation test.

Writes fig2c_genome_wide_complex_pairs_ge76.tsv (per gene) and
fig2c_genome_wide_complex_summary_ge76.tsv into --out-dir.

    python -m analyses.call_evidence.genome_wide_complex_partners \
        --annotated all_arms_rescored.tsv.gz --downloads complexes_2026-11-06 --out-dir out
"""
import argparse
import os

import numpy as np
import pandas as pd

from analyses.call_evidence import complex_map as cm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--annotated", required=True,
                    help="annotated table of Replogle genome-wide (pertscan_vs_etest)")
    ap.add_argument("--downloads", required=True,
                    help="the downloaded releases (complexportal_2026-10-17/, corum_5.3/)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    RAW = a.downloads
    os.makedirs(a.out_dir, exist_ok=True)
    d = pd.read_csv(a.annotated, sep="\t")
    d = d[~d.ntc.astype(str).eq("True") & (d.n_cells >= 76)].copy()
    ps, et = d.full_q < 0.05, d.E_q < 0.05
    d["grp"] = np.select([ps & et, ps & ~et, ~ps & et], ["both", "PS_only", "ET_only"], "neither")
    m = pd.DataFrame(dict(arm=d.arm.astype(str), grp=d.grp, ct="K562"))
    targets = set(m.arm)
    hn = cm.gene_names_from_psimi(os.path.join(RAW, "complexportal_2026-10-17/human.zip"))
    cp_h, _ = cm.complex_portal(os.path.join(RAW, "complexportal_2026-10-17/9606.tsv"), hn, "human")
    co_h = cm.corum(os.path.join(RAW, "corum_5.3/corum_allComplexes_5.3.txt"), "Human")
    cx = pd.DataFrame(cm.restrict(cp_h + co_h, targets, by_upper=True))
    cx.insert(0, "complex_set", "human")
    pr, sm = cm.analyse(cx, m, np.random.default_rng(20261106), "human")
    print(
            f"universe: {len(m)} gene arms with >= 76 cells; groups "
            f"{m.grp.value_counts().to_dict()}; "
          f"{len(cx)} complexes")
    pr.to_csv(os.path.join(a.out_dir, "fig2c_genome_wide_complex_pairs_ge76.tsv"), sep="\t",
              index=False)
    sm.to_csv(os.path.join(a.out_dir, "fig2c_genome_wide_complex_summary_ge76.tsv"), sep="\t",
              index=False, float_format="%.4g")
    r = sm.iloc[-1]
    for g in ["PS_only", "both", "ET_only", "neither"]:
        print(f"{g:8s} {int(r[g + '_with_partner'])}/{int(r[g + '_n'])} = {r[g + '_share']:.3f}")
    print("p_perm PS_only vs neither:", r.p_perm)


if __name__ == "__main__":
    main()
