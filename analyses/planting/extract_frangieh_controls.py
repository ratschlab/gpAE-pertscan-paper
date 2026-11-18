#!/usr/bin/env python
"""Extract the Frangieh control cells that the planting design needs (Fig. 5c), step 0.

The planting experiment adds control cells that gpAE never saw to real perturbations: the
"surplus" controls that the cap of at most 1,000 control cells per condition left out. They are
not in the model input, so they come from the object before the cap, frangieh_all_cells.h5ad of
data_prep/frangieh/01_build_h5ad.py. This script copies from that object every control of the two
lists that data_prep/frangieh/02_cap_controls_select_pairs.py writes: the kept controls (those of
the model input, extracted so that prepare_arms.py can check that their rows equal those of the
model input) and the surplus controls. Replogle essential needs no extract: prepare_arms.py reads
its surplus controls directly from replogle_essential_all_cells.h5ad.

Inputs:
  --base         frangieh_all_cells.h5ad (every cell, before the control cap)
  --kept-tsv     frangieh_kept_controls.tsv (obs_name, cell_type)
  --surplus-tsv  frangieh_left_out_controls.tsv (obs_name, cell_type)
Output (refuses to overwrite): --out, a gzip-compressed h5ad of the kept and surplus controls with
every column of the base object plus obs['dil_role'] ('kept' or 'surplus'), rows in the order of
the base object. Its md5 is the --base-md5 of prepare_arms.py for Frangieh.

Example:
    python analyses/planting/extract_frangieh_controls.py --base frangieh_all_cells.h5ad \\
        --kept-tsv frangieh_kept_controls.tsv \\
        --surplus-tsv frangieh_left_out_controls.tsv \\
        --out frangieh_base_controls.h5ad
"""
import argparse
import hashlib
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True,
                    help="frangieh_all_cells.h5ad (before the control cap)")
    ap.add_argument("--kept-tsv", required=True, help="the kept controls (obs_name, cell_type)")
    ap.add_argument("--surplus-tsv", required=True,
                    help="the surplus controls (obs_name, cell_type)")
    ap.add_argument("--out", required=True, help="output h5ad (must not exist)")
    args = ap.parse_args()
    base, kept_tsv, surplus_tsv, out = args.base, args.kept_tsv, args.surplus_tsv, args.out
    if os.path.exists(out):
        sys.exit(f"FATAL: {out} exists (never overwrite)")
    print("base md5", md5(base))
    kept = pd.read_csv(kept_tsv, sep="\t")
    surp = pd.read_csv(surplus_tsv, sep="\t")
    print("kept", kept.shape, kept.cell_type.value_counts().to_dict())
    print("surplus", surp.shape, surp.cell_type.value_counts().to_dict())
    assert not set(kept.obs_name) & set(surp.obs_name)
    a = ad.read_h5ad(base, backed="r")
    names = np.concatenate([kept.obs_name.values, surp.obs_name.values])
    idx = a.obs_names.get_indexer(names)
    assert (idx >= 0).all(), "control names missing from base"
    order = np.argsort(idx)                       # backed slicing wants sorted rows
    sub = a[idx[order]].to_memory()
    role = np.array(["kept"] * len(kept) + ["surplus"] * len(surp))[order]
    sub.obs["dil_role"] = role
    # every extracted cell is a control of the condition its list names
    assert (sub.obs["perturbation"].astype(str) == "control").all()
    ct_tsv = pd.concat([kept, surp]).set_index("obs_name").loc[sub.obs_names, "cell_type"]
    assert (sub.obs["cell_type"].astype(str).values == ct_tsv.astype(str).values).all()
    sub.uns = {"dil_note": f"controls extracted from {os.path.basename(base)} (md5 {md5(base)}) by "
                           f"extract_frangieh_controls.py; roles from "
                           f"{os.path.basename(kept_tsv)} / {os.path.basename(surplus_tsv)}"}
    sub.write_h5ad(out, compression="gzip")
    print("wrote", out, sub.shape, "md5", md5(out))
    print(pd.crosstab(sub.obs["cell_type"].astype(str), sub.obs["dil_role"]))


if __name__ == "__main__":
    main()
