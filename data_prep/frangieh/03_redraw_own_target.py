"""Own-target redraw of Frangieh: one draw for all pairs, written to both files of step 02.

The redraw runs on frangieh_label_input.h5ad (at most 1,000 control cells per condition, all
pairs) and is carried over to its subset frangieh_model_input_before_redraw.h5ad (the pairs with
at least 76 cells), so both files hold identical values for every shared cell. The second output,
frangieh_model_input.h5ad, is the Frangieh model input.

This calls data_prep/common/impute_target_genes.py with its Frangieh preset and these settings:
  - partitions: the three conditions (cell_type); donors: the condition's controls ('control');
    intergenic labels (ONE_NON-GENE_SITE_*) and labels whose target is not measured are left as
    they are;
  - state-matched donors: k = 25 nearest controls in the top 10 principal components, seed 0;
  - library columns: ncounts set to the new row sum, UMI_count_authors shifted by the count change;
  - X convention f64_mul (the expression of 01_build_h5ad.py).
The draw depends on the order of the cells and pairs, so the primary input must be the file with
all pairs; running on the subset alone would give other values. The BLAS / OpenMP thread count
can also swap a near-tied donor (data_prep/README.md sets it).

Outputs next to the inputs (or in --out-dir), with the redraw's checks and sidecars:
  frangieh_label_input_redrawn.h5ad   the label input with the own-target expression redrawn
  frangieh_model_input.h5ad           the model input
  frangieh_redraw_{pairs.tsv,cells.tsv.gz,labels.tsv}

Usage: python data_prep/frangieh/03_redraw_own_target.py --dir <dir> [--preflight]
"""
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "common" / "impute_target_genes.py"
LABEL_INPUT, BEFORE_REDRAW = "frangieh_label_input", "frangieh_model_input_before_redraw"


def redraw_args(d, out_dir=None):
    """The arguments of the Frangieh redraw: the preset plus the default algorithm settings."""
    d = Path(d)
    args = ["--preset", "frangieh",
            "--input", str(d / f"{LABEL_INPUT}.h5ad"), "--input-label", "label_input",
            "--out-name", f"{LABEL_INPUT}_redrawn.h5ad",
            "--derived", str(d / f"{BEFORE_REDRAW}.h5ad"), "--derived-label", "model_input",
            "--derived-out-name", "frangieh_model_input.h5ad",
            "--sidecar-prefix", "frangieh_redraw",
            "--donor-match", "state", "--seed", "0", "--k", "25", "--n-pcs", "10"]
    if out_dir is not None:
        args += ["--out-dir", str(out_dir)]
    return args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="holds the two files of step 02")
    ap.add_argument("--out-dir", default=None, help="where the outputs go (default: --dir)")
    ap.add_argument("--preflight", action="store_true",
                    help="run every check that needs no matrix in memory; write nothing")
    ap.add_argument("--mem-budget-gb", type=float, default=None,
                    help="memory available, checked against the projected peak")
    a = ap.parse_args(argv)
    args = redraw_args(a.dir, a.out_dir)
    if a.preflight:
        args.append("--preflight")
    if a.mem_budget_gb:
        args += ["--mem-budget-gb", str(a.mem_budget_gb)]
    print("redraw arguments: " + " ".join(args), flush=True)
    return subprocess.run([sys.executable, str(SCRIPT), *args]).returncode


if __name__ == "__main__":
    sys.exit(main())
