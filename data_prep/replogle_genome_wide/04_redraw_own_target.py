"""Own-target redraw of Replogle genome-wide, with the settings of Replogle essential.

It calls data_prep/common/impute_target_genes.py on the file of the pairs with at least 76 cells
(step 02) with the extra genes of step 03. The output, replogle_genome_wide_model_input.h5ad next to
the input, is the model input; the sidecars are
replogle_genome_wide_redraw_{pairs.tsv,cells.tsv.gz,labels.tsv}. The settings are those of Replogle
essential (data_prep/replogle_essential/05_redraw_own_target.py), minus the two that need obs
columns the cohort does not have:
  - partition cell_type (one level, 'K562'), labels perturbation, donors 'control';
  - non-gene arms: the non-targeting elements tested as perturbations, NTCelem_* (guide_type
    'null_arm'), left untouched;
  - library column ncounts set to the new row sum; no shifted or stale column (the cohort has no
    UMI_count_authors, core_adjusted_UMI_count or mitopercent);
  - X convention f64_mul, at most 1 ulp from the stored X;
  - state-matched donors among the controls: k = 25 nearest in the top 10 PCs, seed 0;
  - extra genes: the resolved list of step 03 (flagged CRISPRi neighbours and the two own-target
    aliases HSPA14 / TBCE);
  - --report-col gem_group, a diagnostic only.
The BLAS / OpenMP thread count changes the summation order of the PCA and can swap a near-tied
donor (data_prep/README.md sets it).

Usage (from the repository root):
  python -m data_prep.replogle_genome_wide.04_redraw_own_target \\
      --input <dir>/replogle_genome_wide_model_input_before_redraw.h5ad \\
      --extra-genes-tsv <dir>/replogle_genome_wide_redraw_extra_genes.tsv \\
      [--preflight] [--mem-budget-gb N]
"""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "common" / "impute_target_genes.py"
NOTE = ("Replogle genome-wide: the cohort obs has no authors' all-gene total, "
        "core_adjusted_UMI_count, mitopercent or gene_transcript (not model features); umi_rank_z "
        "is 0 (no guide UMIs deposited); the NTCelem_* non-targeting elements tested as "
        "perturbations and the controls are untouched; extra genes redrawn with the target in that "
        "label's cells (--extra-genes-tsv, column source): 'neighbour' = the flagged CRISPRi "
        "neighbour (nearest non-self gene < 5 kb of the target's TSS, Welch z < -1 and BH adj_p < "
        "0.1 across the tested nearest-neighbour pairs); 'own_target_alias' = another Ensembl "
        "model of the target's own symbol (HSPA14, TBCE)")


def redraw_args(frozen, extra_genes_tsv):
    """The arguments of the Replogle genome-wide redraw."""
    return ["--input", str(frozen), "--out-name", "replogle_genome_wide_model_input.h5ad",
            "--sidecar-prefix", "replogle_genome_wide_redraw", "--compression", "source",
            "--partition-col", "cell_type", "--pert-col", "perturbation", "--control", "control",
            "--non-gene-prefix", "NTCelem_", "--multi-sep", "", "--counts-layer", "counts",
            "--lib-col", "ncounts",
            "--guide-type-col", "guide_type", "--guide-type-control", "non-targeting",
            "--guide-type-non-gene", "null_arm",
            "--x-convention", "f64_mul", "--max-ulp", "1", "--report-col", "gem_group", "--note",
            NOTE,
            "--donor-match", "state", "--seed", "0", "--k", "25", "--n-pcs", "10",
            "--extra-genes-tsv", str(extra_genes_tsv)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", dest="frozen", required=True,
                    help="the model input before the redraw (step 02)")
    ap.add_argument("--extra-genes-tsv", required=True, help="the list of step 03")
    ap.add_argument("--preflight", action="store_true",
                    help="run every check that needs no matrix in memory; write nothing")
    ap.add_argument("--mem-budget-gb", type=float, default=None,
                    help="memory available, checked against the projected peak")
    a = ap.parse_args(argv)
    args = redraw_args(a.frozen, a.extra_genes_tsv)
    if a.preflight:
        args.append("--preflight")
    if a.mem_budget_gb:
        args += ["--mem-budget-gb", str(a.mem_budget_gb)]
    print("redraw arguments: " + " ".join(repr(x) if (x == "" or " " in x) else x for x in args),
          flush=True)
    return subprocess.run([sys.executable, str(SCRIPT), *args]).returncode


if __name__ == "__main__":
    sys.exit(main())
