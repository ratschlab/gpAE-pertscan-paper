#!/usr/bin/env python3
"""Finish step 02 from its complete .partial.h5ad, if step 02 stopped after writing it.

Step 02 writes and closes the whole file (X, layers/counts, obs, var, uns) as <stem>.partial.h5ad
before its read-back. If the run stops there (for example out of memory in the read-back), this
script does the remaining steps of 02 with the same functions (imported from 02) but without
anndata:
  1. layout: CSR groups, shapes, dtypes, indptr[-1] == nnz, X and counts share indices; obs / var
     axes == the source's kept rows (re-derived from the source obs with 02's rule) and var;
  2. read-back: --check-rows random rows of X bitwise == the source rows; counts reproduce X (<=
     --max-ulp); additionally every row's ncounts == its counts row sum (streamed in blocks);
  3. rename partial -> final, md5, sidecars (<stem>.json, _dropped_pairs.tsv, _arms.tsv, .md5) as 02
     writes them.

Usage (from the repository root):
  python -m data_prep.replogle_genome_wide.02b_finish_partial_build \\
      --src <dir>/replogle_genome_wide_label_input.h5ad --expect-src-md5 <md5 written by step 01> \\
      --out <dir>/replogle_genome_wide_model_input_before_redraw.h5ad
"""
import argparse
import importlib
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem


def load_build():
    """Step 02, whose functions and constants this script uses."""
    return importlib.import_module("data_prep.replogle_genome_wide.02_select_pairs_recover_counts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--expect-src-md5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cells", type=int, default=76)
    ap.add_argument("--max-ulp", type=int, default=1)
    ap.add_argument("--check-rows", type=int, default=2000)
    ap.add_argument("--block", type=int, default=65536)
    a = ap.parse_args()
    B = load_build()
    log = B.log
    out = a.out
    stem = out[:-len(".h5ad")]
    tmp = stem + ".partial.h5ad"
    side = {k: f"{stem}{s}" for k,
            s in (("json", ".json"), ("dropped", "_dropped_pairs.tsv"), ("arms", "_arms.tsv"),
                                         ("md5", ".md5"))}
    if not os.path.exists(tmp):
        sys.exit(f"FATAL: no {tmp}")
    for p in [out, *side.values()]:
        if os.path.exists(p):
            sys.exit(f"FATAL: {p} exists -- refusing to overwrite")
    T0 = time.time()
    log(f"md5 of the source {a.src}")
    src_md5 = B.md5_file(a.src)
    if src_md5 != a.expect_src_md5:
        sys.exit(f"FATAL: source md5 {src_md5} != {a.expect_src_md5}")

    with h5py.File(a.src, "r") as s_:
        sobs = read_elem(s_["obs"])
        svar = read_elem(s_["var"])
        sshape = s_["X"].shape
    lab = sobs["perturbation"].astype(str)
    n_by = lab.value_counts()
    small = n_by[(n_by.index != B.CONTROL) & (n_by < a.min_cells)]
    keep = (lab.eq(B.CONTROL) | ~lab.isin(small.index)).to_numpy()
    rows = np.flatnonzero(keep)
    dropped = pd.DataFrame({"cell_type": B.CELL_TYPE, "perturbation": small.index,
                            "guide_type": ["null_arm" if p.startswith(B.NULL_PREFIX)
                                           else "targeting" for p in small.index],
                            "n_cells": small.to_numpy()}).sort_values("perturbation").reset_index(
        drop=True)
    arms = (lab[keep].value_counts().rename("n_cells").rename_axis("perturbation").sort_index()
            .reset_index())
    n_t = (int(((arms.perturbation != B.CONTROL)
                & ~arms.perturbation.str.startswith(B.NULL_PREFIX)).sum()))
    n_n = int(arms.perturbation.str.startswith(B.NULL_PREFIX).sum())

    # ---- 1. layout and axes
    log("layout and axes")
    with h5py.File(tmp, "r") as h:
        for key, dt in (("X", np.float32), ("layers/counts", np.int32)):
            g = h[key]
            enc = g.attrs.get("encoding-type")
            enc = enc.decode() if isinstance(enc, bytes) else enc
            shape = tuple(int(v) for v in g.attrs["shape"])
            if enc != "csr_matrix" or shape != (len(rows), sshape[1]) or g["data"].dtype != dt:
                sys.exit(f"FATAL: {key}: {enc} {shape} {g['data'].dtype}")
            if g["indptr"].shape[0] != len(rows) + 1:
                sys.exit(f"FATAL: {key}: indptr length {g['indptr'].shape[0]} != {len(rows) + 1}")
            if (int(g["indptr"][-1]) != g["data"].shape[0]
                or g["indices"].shape[0] != g["data"].shape[0]):
                sys.exit(f"FATAL: {key}: indptr[-1] {int(g['indptr'][-1])} / indices "
                         f"{g['indices'].shape[0]} != nnz {g['data'].shape[0]}")
        nnz = int(h["X/data"].shape[0])
        if nnz != int(h["layers/counts/data"].shape[0]):
            sys.exit("FATAL: X and counts nnz differ")
        if not np.array_equal(h["X/indptr"][:], h["layers/counts/indptr"][:]):
            sys.exit("FATAL: X and counts indptr differ")
        obs = read_elem(h["obs"])
        var = read_elem(h["var"])
        uns_rec = read_elem(h["uns/counts_reconstruction"])
        idx_dtype = str(h["X/indices"].dtype)
    if (not obs.index.equals(pd.Index(sobs.index[keep].astype(str)))
        or not var.index.equals(svar.index)):
        sys.exit("FATAL: obs / var axes differ from the source's kept rows / var")
    if not (obs["perturbation"].astype(str).to_numpy() == lab[keep].to_numpy()).all():
        sys.exit("FATAL: obs perturbation differs from the source")
    log(f"layout OK: {len(rows):,} x {sshape[1]:,}, nnz {nnz:,}, index dtype {idx_dtype}")

    # ---- 2. read-back: random rows bitwise + ncounts == counts row sums (all rows)
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(rows), min(a.check_rows, len(rows)), replace=False))
    with h5py.File(tmp, "r") as h, h5py.File(a.src, "r") as s_:
        Xs = s_["X"]
        ip = h["X/indptr"][:]
        for j in pick:
            a0, a1 = ip[j], ip[j + 1]
            src = Xs[rows[j]]
            dense = np.zeros(sshape[1], np.float32)
            ind = h["X/indices"][a0:a1]
            if not np.array_equal(ind, h["layers/counts/indices"][a0:a1]):
                sys.exit(f"FATAL: row {j}: X and counts indices differ")
            dense[ind] = h["X/data"][a0:a1]
            if not np.array_equal(dense.view(np.int32), src.view(np.int32)):
                sys.exit(f"FATAL: read-back X row {j} differs from source row {rows[j]}")
            cd = np.zeros(sshape[1], np.int64)
            cd[ind] = h["layers/counts/data"][a0:a1]
            if (int(B.ulps(src[None, :], B.recompute(cd[None, :], cd.sum(keepdims=True))).max())
                > a.max_ulp):
                sys.exit(f"FATAL: read-back counts row {j} do not reproduce X")
        log(f"read-back OK on {len(pick):,} random rows")
        nc = obs["ncounts"].to_numpy()
        cdata = h["layers/counts/data"]
        for b0 in range(0, len(rows), a.block):
            b1 = min(b0 + a.block, len(rows))
            seg = cdata[ip[b0]:ip[b1]].astype(np.int64)
            rs = np.add.reduceat(seg,
                                 (ip[b0:b1]
                                  - ip[b0]).astype(np.int64)) if len(seg) else np.zeros(b1 - b0)
            if not np.array_equal(rs.astype(np.float64), nc[b0:b1]):
                sys.exit(f"FATAL: ncounts != counts row sum in rows {b0}-{b1}")
        log("ncounts == counts row sum for every row")

    # ---- 3. finalise
    os.rename(tmp, out)
    out_md5 = B.md5_file(out)
    dropped.to_csv(side["dropped"], sep="\t", index=False)
    arms.to_csv(side["arms"], sep="\t", index=False)
    with open(side["md5"], "w") as fh:
        fh.write(f"{out_md5}  {os.path.basename(out)}\n")
    stats = {k: (json.loads(v) if isinstance(v, str) and v.startswith("{") else
                 (v.item() if hasattr(v, "item") else v)) for k, v in uns_rec.items()
             if k not in ("source", "source_md5", "method")}
    prov = {"step": "02_select_pairs_recover_counts",
            "finished_by": {"step": "02b_finish_partial_build",
                            "reason": "step 02 stopped after writing and closing the complete "
                                      "partial file"},
            "argv": sys.argv[1:], "source": a.src, "source_md5": src_md5, "output": out,
            "output_md5": out_md5,
            "cells": int(len(rows)), "genes": int(sshape[1]), "nnz": nnz,
            "pairs": int(len(arms) - 1),
            "targets": n_t, "null_arms": n_n, "controls": 1000, "dropped_pairs": int(len(dropped)),
            "dropped_null_arms": int((dropped.guide_type == "null_arm").sum()),
            "dropped_cells": int(small.sum()),
            "cells_per_pair": {"min": int(arms.loc[arms.perturbation != B.CONTROL,
                                                   "n_cells"].min()),
                               "median": float(arms.loc[arms.perturbation != B.CONTROL,
                                                        "n_cells"].median()),
                               "max": int(arms.loc[arms.perturbation != B.CONTROL,
                                                   "n_cells"].max())},
            "reconstruction": stats, "elapsed_s_finish": round(time.time() - T0, 1)}
    with open(side["json"], "w") as fh:
        json.dump(prov, fh, indent=2, default=str)
    log(f"DONE {out} md5 {out_md5} ({prov['elapsed_s_finish']:.0f} s)")


if __name__ == "__main__":
    main()
