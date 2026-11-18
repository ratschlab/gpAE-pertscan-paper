"""Own-target redraw of Shi: the model input, from the object of step 01.

Calls data_prep/common/impute_target_genes.py with its Shi preset and the settings of the published
build:
  - the preset: partitions = the three cell types (predicted_group), labels gene_target, donors the
    cell type's 'Non_target' controls; Safe_target_* labels and labels whose target is not measured
    are left as they are; num_rna_umi is shifted by the count change and num_genes by the change in
    detected genes; pct_mt, log_ambient_mse, log_ambient_mse_norm and scDblFinder.score are left as
    they are (no model reads them); X convention f32_div_log1p64;
  - --alias Bmal1=Arntl,Bmal2=Arntl2: two labels whose targets are measured under their former
    symbols;
  - state-matched donors: k = 25 nearest controls in the top 10 PCs, seed 0;
  - --report-col batch, source and sex: diagnostics only (passed when obs holds them).
The published build ran with 8 BLAS / OpenMP threads; the thread count changes the summation order
of the PCA and can swap a near-tie donor.

Outputs next to the input: shi_model_input.h5ad, the Shi model input, and the sidecars
shi_redraw_{pairs.tsv,cells.tsv.gz,labels.tsv}. The redraw projects a peak of about 215 GB and
checks it against --mem-budget-gb before loading.

Usage (from the repository root):
  python -m data_prep.shi.02_redraw_own_target \\
      --input <out>/shi_model_input_before_redraw.h5ad [--preflight]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import h5py

SCRIPT = Path(__file__).resolve().parents[1] / "common" / "impute_target_genes.py"
REPORT_COLS = ("batch", "source", "sex")


def obs_columns(path):
    with h5py.File(path, "r") as f:
        order = f["obs"].attrs.get("column-order", [])
    return [c.decode() if isinstance(c, bytes) else str(c) for c in order]


def redraw_args(path, report_cols=REPORT_COLS):
    """The arguments of the published Shi build (without its second, count-free output file)."""
    args = ["--preset", "shi", "--alias", "Bmal1=Arntl,Bmal2=Arntl2", "--input", str(path),
            "--out-name", "shi_model_input.h5ad", "--sidecar-prefix", "shi_redraw",
            "--donor-match", "state", "--seed", "0", "--k", "25", "--n-pcs", "10"]
    for c in report_cols:
        args += ["--report-col", c]
    return args


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="the model input before the redraw (step 01)")
    ap.add_argument("--preflight", action="store_true",
                    help="run every check that needs no matrix in memory; write nothing")
    ap.add_argument("--mem-budget-gb", type=float, default=None,
                    help="memory available, checked against the projected peak")
    a = ap.parse_args(argv)
    cols = set(obs_columns(a.input))
    report = [c for c in REPORT_COLS if c in cols]
    if len(report) < len(REPORT_COLS):
        print(f"note: obs has no {sorted(set(REPORT_COLS) - cols)}; those diagnostics are skipped",
              flush=True)
    args = redraw_args(a.input, report)
    if a.preflight:
        args.append("--preflight")
    if a.mem_budget_gb:
        args += ["--mem-budget-gb", str(a.mem_budget_gb)]
    print("redraw arguments: " + " ".join(args), flush=True)
    return subprocess.run([sys.executable, str(SCRIPT), *args]).returncode


if __name__ == "__main__":
    sys.exit(main())
