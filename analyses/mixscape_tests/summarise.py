#!/usr/bin/env python3
"""gpAE-Welch against the Mixscape-based gene tests: the source data of Extended Data Fig. 5b, of
the Mixscape rows of Extended Data Fig. 5c and of the main-text statement that the Mixscape
workflows discriminated ED from ND pairs better than gpAE-Welch across datasets.

mixscape_rank_ratios.py computes everything; this script selects and renames:
  - ed_fig5b.tsv (Extended Data Fig. 5b): per dataset, scope (pooled, per cell type or condition,
    per tier against ND) and K = 10, 50, 100, the DE evidence ratios of Welch, Wilcoxon, the two
    Mixscape tests and gpAE-Welch (five seeds: mean, min, max), and gpAE-Welch minus and divided by
    each Mixscape test with seed x pair bootstrap 95% CIs. The figure draws the pooled ratios
    "gpAE-NB/MS_filtWilcox" and "gpAE-NB/MS_wtWelch" at K = 50 with their CIs.
  - ed_fig5c_mixscape.tsv (Extended Data Fig. 5c, Mixscape rows): per Interneuron level of the
    composition shift, genes called on the no-effect arms and the planted program's average
    precision on the positive arms (mean, min, max over arms), for ms_filtwilcox (drawn) and
    ms_wtwelch (not drawn). The gpAE-Welch rows are in analyses/composition_shift/.
  - ed_fig5c_ko_cells.tsv (Extended Data Fig. 5c): cells that Mixscape classifies as knocked out
    per 150-cell pseudo-perturbation, by level and kind of arm, with the precision and recall of
    these calls against the 90 planted cells of positive arms.
  - text_numbers.tsv: the datasets where the pooled gpAE-Welch / Mixscape ratio and its CI are
    below 1 at every K, for each Mixscape workflow.

Inputs (inputs.tsv): rank_ratios_mixscape.csv, composition_shift_by_level.csv and
composition_shift_ko_cells.csv of mixscape_rank_ratios.py.

Example (from the repository root):
    python -m analyses.mixscape_tests.summarise --inputs <deposit root> --out-dir mixscape_out
"""
import argparse
import os

import pandas as pd

from analyses.common.deposit import Inputs

FOLDER = os.path.dirname(os.path.abspath(__file__))
RANK_RATIOS = "analyses/mixscape_tests/rank_ratios_mixscape.csv"
CS_LEVELS = "analyses/mixscape_tests/composition_shift_by_level.csv"
CS_KO = "analyses/mixscape_tests/composition_shift_ko_cells.csv"
NAMES = {"Replogle": "Replogle essential"}       # names in mixscape_rank_ratios.py tables
DATASETS = ["Shi", "Santinha", "Frangieh", "Replogle essential"]
MIXSCAPE_TESTS = {"MS_filtWilcox": "Mixscape + Wilcoxon", "MS_wtWelch": "Mixscape-weighted Welch"}
MIXSCAPE_ROWS = ["ms_filtwilcox", "ms_wtwelch"]


def below_one_everywhere(r):
    """per Mixscape test: the datasets whose pooled gpAE-NB / Mixscape ratio and its CI upper
    bound are below 1 at every K"""
    p = r[r.scope == "pooled"]
    rows = []
    for col, name in MIXSCAPE_TESTS.items():
        ok = [ds for ds in DATASETS
              if ((p[p.dataset == ds][f"gpAE-NB/{col}"] < 1).all()
                  and (p[p.dataset == ds][f"gpAE-NB/{col}_ci_hi"] < 1).all()
                  and len(p[p.dataset == ds]) == 3)]
        rows.append(dict(item="Main text; Extended Data Fig. 5b",
                         quantity=f"datasets where gpAE-Welch's pooled DE evidence ratio "
                                  f"divided by that of {name} is below 1 with its 95% CI below 1 "
                                  f"at K = 10, 50 and 100 (of {len(DATASETS)})",
                         value=len(ok)))
    return pd.DataFrame(rows, dtype=object)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    r = pd.read_csv(inp.path(RANK_RATIOS))
    r["dataset"] = r.dataset.replace(NAMES)
    if sorted(r.dataset.unique()) != sorted(DATASETS):
        raise ValueError(f"datasets {sorted(r.dataset.unique())}")
    levels = pd.read_csv(inp.path(CS_LEVELS))
    ko = pd.read_csv(inp.path(CS_KO))
    os.makedirs(a.out_dir, exist_ok=True)
    r.to_csv(os.path.join(a.out_dir, "ed_fig5b.tsv"), sep="\t", index=False)
    levels[levels.test.isin(MIXSCAPE_ROWS)].to_csv(
        os.path.join(a.out_dir, "ed_fig5c_mixscape.tsv"), sep="\t", index=False)
    ko.to_csv(os.path.join(a.out_dir, "ed_fig5c_ko_cells.tsv"), sep="\t", index=False)
    tn = below_one_everywhere(r)
    tn.to_csv(os.path.join(a.out_dir, "text_numbers.tsv"), sep="\t", index=False)
    show = r[r.scope == "pooled"][["dataset", "K", "gpAE-NB/MS_filtWilcox",
                                   "gpAE-NB/MS_filtWilcox_ci_lo", "gpAE-NB/MS_filtWilcox_ci_hi",
                                   "gpAE-NB/MS_wtWelch", "gpAE-NB/MS_wtWelch_ci_lo",
                                   "gpAE-NB/MS_wtWelch_ci_hi"]]
    print(show.round(3).to_string(index=False))
    print(tn.to_string(index=False))
    print(f"[mixscape_tests] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
