"""Santinha model input: the label input restricted to the pairs with at least 76 cells.

The rule is the per-pair filter every model of the paper applies, with the settings of the
published runs:
  - cells of the three cell types Interneurons, Deep_layer_neurons and Supp_layer_neurons (obs
    cell_types_broad);
  - controls ('control' in obs perturbation) always kept;
  - a (cell type, perturbation) pair kept if it has at least 76 cells (every cell counts as
    training, use_all_as_train).
On the published label input this keeps 38,941 cells: 36,786 perturbed cells in 84 pairs (28
perturbations per cell type) and 2,155 controls. The three cell types hold 39,081 cells; the rule
drops the three Slc7a4 pairs (62, 40 and 38 cells).

--cells is the shipped cell list (the 38,941 obs_names of the model input, in order, one per line).
The script applies the rule itself and refuses unless the cells it selects equal the list, in the
same order. Without --cells it applies the rule alone and says so.

The cells keep the label input's row order. X, layers, var and the remaining obs are unchanged;
unused categories are removed from categorical obs columns. uns['pair_selection'] records the rule
and the counts (no time stamp, so two runs give the same file).

Usage:
  python data_prep/santinha/02_select_pairs.py --input <dir>/santinha_label_input.h5ad \\
      --cells data_prep/santinha/lists/santinha_model_input_cells.txt \\
      --out <dir>/santinha_model_input.h5ad
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

CELL_TYPES = ("Interneurons", "Deep_layer_neurons", "Supp_layer_neurons")
CELL_TYPE_COL = "cell_types_broad"
PERT_COL = "perturbation"
CONTROL = "control"
MIN_CELLS = 76


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def select(obs, cell_types=CELL_TYPES, ct_col=CELL_TYPE_COL, pert_col=PERT_COL, control=CONTROL,
           min_cells=MIN_CELLS):
    """Rows of `obs` (file order) that the rule keeps; the kept and the dropped pairs with their
    sizes."""
    in_ct = obs[ct_col].isin(list(cell_types)).to_numpy()
    o = obs[in_ct]
    sizes = o[o[pert_col] != control].groupby([ct_col, pert_col], observed=True).size()
    keep = {(str(ct), str(p)): int(n) for (ct, p), n in sizes.items() if n >= min_cells}
    drop = {(str(ct), str(p)): int(n) for (ct, p), n in sizes.items() if 0 < n < min_cells}
    keys = o[ct_col].astype(str) + "|||" + o[pert_col].astype(str)
    valid = {f"{ct}|||{p}" for ct, p in keep}
    mask = ((o[pert_col] == control) | keys.isin(valid)).to_numpy()
    return np.flatnonzero(in_ct)[mask], keep, drop


def read_cells(path):
    names = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)[0]
    if names.duplicated().any():
        raise SystemExit(f"FATAL: {path}: duplicate cell names")
    return pd.Index(names)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True,
                    help="the label input, santinha_label_input.h5ad (step 01)")
    ap.add_argument("--cells", default=None,
                    help="the shipped cell list (one obs_name per line, in order); checked against "
                         "the rule")
    ap.add_argument("--out", required=True, help="the model input to write")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        sys.exit(f"FATAL: {out} exists -- refusing to overwrite")

    A = ad.read_h5ad(a.input)
    print(f"[input] {a.input}: {A.n_obs:,} cells x {A.n_vars:,} genes; layers {list(A.layers)}",
          flush=True)
    rows, keep, drop = select(A.obs)
    sel = A.obs_names[rows]
    n_ctrl = int((A.obs[PERT_COL].to_numpy()[rows] == CONTROL).sum())
    print(f"[rule] {CELL_TYPE_COL} in {list(CELL_TYPES)}; controls + pairs with >= {MIN_CELLS} "
          f"cells: {len(rows):,} cells = {len(rows) - n_ctrl:,} perturbed in {len(keep)} pairs + "
          f"{n_ctrl:,} controls; "
          f"dropped pairs {drop}", flush=True)
    rec = {"source": Path(a.input).name,
           "rule": f"{CELL_TYPE_COL} in {list(CELL_TYPES)}; controls + ({CELL_TYPE_COL}, "
                   f"{PERT_COL}) pairs with >= {MIN_CELLS} cells (every cell counts); file order "
                   f"kept; unused categories removed",
           "n_cells": int(len(rows)), "n_pairs": len(keep), "n_controls": n_ctrl,
           "dropped_pairs": {f"{ct}|{p}": n for (ct, p), n in drop.items()}}
    if a.cells:
        want = read_cells(a.cells)
        if not want.equals(pd.Index(sel)):
            same_set = set(want) == set(sel)
            missing = want.difference(A.obs_names)
            sys.exit(f"FATAL: the rule's cells differ from {a.cells}: {len(sel):,} vs "
                     f"{len(want):,} cells; same set {same_set}; listed cells absent from the "
                     f"input {len(missing):,} (e.g. {list(missing[:3])})")
        print(f"[check] the rule's cells == {a.cells}, same order ({len(want):,} cells)",
              flush=True)
        rec["cell_list"] = {"name": Path(a.cells).name, "md5": md5(a.cells)}
    else:
        print("[check] no --cells given: the rule alone selects the cells", flush=True)
    M = A[rows].copy()
    for c in M.obs.columns:
        if isinstance(M.obs[c].dtype, pd.CategoricalDtype):
            M.obs[c] = M.obs[c].cat.remove_unused_categories()
    M.uns["pair_selection"] = json.dumps(rec)
    M.write_h5ad(out)
    print(f"[out] {out}: {M.n_obs:,} cells x {M.n_vars:,} genes, md5 {md5(out)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
