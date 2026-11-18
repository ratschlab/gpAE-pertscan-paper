"""The numbers of Supplementary Table 14b from the two pertscan runs of part b.

The two runs test the same cell type with the same settings. The second restricts the permutation
to cells of the same animal (`pertscan run --strata-column source`). From the sam_fdr_df.tsv of
each run, this script writes the table in the layout of within_animal_permutation.tsv (quantity,
run, value, source):

  perturbations_tested    perturbations tested (the two runs must test the same ones)
  calls_q_below_0.05      perturbations with qval_l2_sam < 0.05
  true_negatives_tested   perturbations whose name starts with --true-negative-prefix
  true_negatives_called   the true-negative perturbations called
  calls_shared            perturbations called in both runs
  z_correlation_pearson   Pearson correlation of z_l2 between the runs, over all tested
                          perturbations

Example:
    python -m analyses.confounding.within_animal_comparison \\
        --global-run partb/global/stats/sam_fdr_df.tsv \\
        --within-run partb/within_animal/stats/sam_fdr_df.tsv \\
        --out within_animal_permutation.tsv
"""
import argparse

import numpy as np
import pandas as pd
from pertscan.outputs import detect_partition_column

Q = 0.05
TRUE_NEGATIVE_PREFIX = "Safe_target_"          # the Shi safe-targeting guides
RUNS = ("global", "within_animal")
PER_RUN = ["perturbations_tested", "calls_q_below_0.05", "true_negatives_tested",
           "true_negatives_called"]
SOURCE = "sam_fdr_df.tsv of the two runs"


def read_run(path):
    """A run's sam_fdr_df.tsv, indexed by partition and perturbation."""
    t = pd.read_csv(path, sep="\t")
    return t.set_index([detect_partition_column(t), "perturbation"]).sort_index()


def comparison(runs, true_negative_prefix=TRUE_NEGATIVE_PREFIX, q=Q):
    """The rows of within_animal_permutation.tsv from {run: table of read_run}."""
    a, b = (runs[r] for r in RUNS)
    assert a.index.equals(b.index), "the two runs tested different perturbations"
    stats, called = {}, {}
    for run in RUNS:
        t = runs[run]
        called[run] = (t.qval_l2_sam < q).to_numpy()
        tn = t.index.get_level_values("perturbation").str.startswith(true_negative_prefix)
        stats[run] = {"perturbations_tested": len(t),
                      "calls_q_below_0.05": int(called[run].sum()),
                      "true_negatives_tested": int(tn.sum()),
                      "true_negatives_called": int((called[run] & tn).sum())}
    rows = [(k, run, stats[run][k]) for k in PER_RUN for run in RUNS]
    rows.append(("calls_shared", "both", int((called["global"] & called["within_animal"]).sum())))
    r = float(np.corrcoef(a.z_l2.to_numpy(float), b.z_l2.to_numpy(float))[0, 1])
    rows.append(("z_correlation_pearson", "both", r))
    out = pd.DataFrame(rows, columns=["quantity", "run", "value"], dtype=object)
    out["source"] = SOURCE
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--global-run", required=True, help="sam_fdr_df.tsv of the unrestricted run")
    ap.add_argument("--within-run", required=True,
                    help="sam_fdr_df.tsv of the run with the permutation within animals")
    ap.add_argument("--true-negative-prefix", default=TRUE_NEGATIVE_PREFIX)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = {"global": read_run(a.global_run), "within_animal": read_run(a.within_run)}
    t = comparison(runs, a.true_negative_prefix)
    t.to_csv(a.out, sep="\t", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
