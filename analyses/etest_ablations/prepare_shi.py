"""Extract the Shi label input per cell type as dense float32 (.npy) and per-cell labels, the input
of shared_space.py --mode shi.

Only .X is read (streamed from the CSR arrays; layers['counts'] is never touched). Cells and
perturbations are selected with pertscan's own filter (pertscan.io._compute_keep_mask: invalid and
combinatorial labels dropped, cell-type subset, global then per-cell-type minimum cells, controls
exempt), one cell type at a time as in the label run, and kept in file order, so the permutation
codes of each cell type match the label run.

    python -m analyses.etest_ablations.prepare_shi --h5ad shi_label_input.h5ad --out prep/shi
"""
import argparse
import json
import os
import re
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pertscan.io import _compute_keep_mask

EXPECTED_ARMS = {"005 L4-5 IT CTX Glut": 2012, "052 Pvalb Gaba": 1996,
                 "151 TH Prkcd Grin2c Glut": 2035}


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ct-col", default="predicted_group")
    ap.add_argument("--pert-col", default="gene_target")
    ap.add_argument("--control", default="Non_target")
    ap.add_argument("--min-cells", type=int, default=40)
    ap.add_argument("--block", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    adb = ad.read_h5ad(a.h5ad, backed="r")
    obs = adb.obs.copy()
    genes = np.asarray(adb.var_names).astype(str)
    adb.file.close()
    pd.Series(genes).to_csv(f"{a.out}/genes.tsv", sep="\t", index=False, header=False)
    print(f"obs {obs.shape}, genes {len(genes)}  ({time.time() - t0:.0f}s)", flush=True)

    rows, report = {}, {}
    for ct in EXPECTED_ARMS:
        keep = _compute_keep_mask(obs, a.ct_col, a.pert_col, a.control, [ct], None,
                                  a.min_cells, a.min_cells)
        idx = np.nonzero(keep)[0]
        pert = obs[a.pert_col].astype(str).values[idx]
        n_arms = len(set(pert) - {a.control})
        n_ctrl = int((pert == a.control).sum())
        assert n_arms == EXPECTED_ARMS[ct], (ct, n_arms)
        rows[ct] = idx
        pd.DataFrame({"obs_name": obs.index.values[idx], "cell_type": ct, "perturbation": pert}
                     ).to_csv(f"{a.out}/obs_{slug(ct)}.tsv.gz", sep="\t", index=False)
        report[ct] = {"n_cells": int(idx.size), "n_arms": n_arms, "n_control": n_ctrl,
                      "n_safe_target_arms": int(len({p for p in set(pert)
                                                     if p.startswith("Safe_target")})),
                      "first_row": int(idx[0]), "last_row": int(idx[-1])}
        print(ct, report[ct], flush=True)

    # one streamed pass over the CSR .X, scattering each block's rows into the per-ct memmaps
    with h5py.File(a.h5ad, "r") as f:
        Xg = f["X"]
        assert Xg.attrs["encoding-type"] == "csr_matrix"
        n_obs, G = (int(v) for v in Xg.attrs["shape"])
        indptr = Xg["indptr"][:]
        mm, pos, where = {}, {}, np.full(n_obs, -1, dtype=np.int8)
        for i, ct in enumerate(EXPECTED_ARMS):
            mm[ct] = np.lib.format.open_memmap(f"{a.out}/X_{slug(ct)}.npy", mode="w+",
                                               dtype=np.float32, shape=(rows[ct].size, G))
            pos[ct] = 0
            where[rows[ct]] = i
        cts = list(EXPECTED_ARMS)
        for r0 in range(0, n_obs, a.block):
            r1 = min(r0 + a.block, n_obs)
            sel = where[r0:r1]
            if (sel < 0).all():
                continue
            lo, hi = int(indptr[r0]), int(indptr[r1])
            blk = sp.csr_matrix((Xg["data"][lo:hi], Xg["indices"][lo:hi], indptr[r0:r1 + 1] - lo),
                                shape=(r1 - r0, G))
            for i, ct in enumerate(cts):
                loc = np.nonzero(sel == i)[0]
                if loc.size:
                    mm[ct][pos[ct]:pos[ct] + loc.size] = blk[loc].toarray()
                    pos[ct] += loc.size
            if (r0 // a.block) % 5 == 0:
                print(f"  rows {r1}/{n_obs}  ({time.time() - t0:.0f}s)", flush=True)
        for ct in cts:
            assert pos[ct] == rows[ct].size, (ct, pos[ct], rows[ct].size)
            mm[ct].flush()
            report[ct]["x_max"] = float(np.max(mm[ct][: min(50000, rows[ct].size)]))
            report[ct]["x_row_sums_first5"] = [float(v) for v in
                                              np.asarray(mm[ct][:5], dtype=np.float64).sum(1)]
            del mm[ct]
    report["_meta"] = {"h5ad": a.h5ad, "n_obs": n_obs, "n_genes": G,
                       "min_cells": a.min_cells, "seconds": round(time.time() - t0)}
    with open(f"{a.out}/prep_report.json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
