#!/usr/bin/env python3
"""Replogle genome-wide: keep the pairs with at least 76 cells and recover the counts from X.

Input: the label input of step 01 (dense float32 X = log1p CP10K over the kept genes, no counts
layer). The NB models need a counts layer, so this script recovers it exactly and writes the file
of the pairs with at least 76 cells, in the source row order:
  1. Pairs: drop every non-control (cell_type, perturbation) pair with fewer than 76 cells, targets
     and non-targeting elements alike; the 1,000 controls are always kept.
  2. Counts, per cell: r = expm1(float64(X)) is c * 1e4 / L, so c = r / r_min if the cell's smallest
     non-zero count is 1. Each cell must give integers (max |c - round(c)| < 0.05) and reproduce X
     within --max-ulp float32 ulps with the cohort's expression; a cell that fails is retried with
     c = k r / r_min, k = 2..10, and one that still fails stops the build (exit 3). The counts are
     identifiable only up to this scale, as X is the same for c and k * c.
  3. obs: the cohort's perturbation, guide_id, gem_group and cell_type, plus guide_type
     ('targeting', 'non-targeting' for the controls, 'null_arm' for NTCelem_*), ncounts (the
     kept-gene total), umi_rank_z = 0 (no guide UMIs deposited) and train_split 'train'. The
     deposit's other obs columns are not available here and are not model inputs. X is the
     cohort's values as CSR and layers['counts'] int32 CSR, both gzip; with more than 2^31
     non-zeros, indices and indptr are int64, as anndata writes them.
  4. Read-back with h5py: shape, axes and --check-rows random rows of X and counts.
Outputs (refuses to overwrite): <out>, <stem>.json (provenance and counts),
<stem>_dropped_pairs.tsv, <stem>_arms.tsv (cells per kept pair) and <stem>.md5. If the run stops
after writing <stem>.partial.h5ad, 02b_finish_partial_build.py checks and finishes that file.

Usage (from the repository root):
  python -m data_prep.replogle_genome_wide.02_select_pairs_recover_counts \\
      --src <dir>/replogle_genome_wide_label_input.h5ad --expect-src-md5 <md5 written by step 01> \\
      --out <dir>/replogle_genome_wide_model_input_before_redraw.h5ad
"""
import argparse
import hashlib
import json
import os
import sys
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd

try:
    from anndata.io import read_elem, write_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem, write_elem

CONTROL = "control"
NULL_PREFIX = "NTCelem_"
CELL_TYPE = "K562"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5_file(path, bs=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def ulps(a, b):
    """float32 ulp distance for non-negative values (the int32 view is monotone there)."""
    return np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))


def recompute(cnt, L):
    """the cohort build's expression: float32(log1p(float32 counts * float64 array (1e4 / L)))."""
    return (np.log1p(cnt.astype(np.float32) * (1e4 / L.astype(np.float64))[:,
            None]).astype(np.float32))


def recover_block(x, max_ulp):
    """counts for a dense float32 block. Returns cnt (int64), L (int64), resid, ulp_max, k,
    failures."""
    if not (np.isfinite(x).all() and (x >= 0).all()):
        raise SystemExit("FATAL: X has negative or non-finite values")
    nz = x > 0
    if not nz.any(axis=1).all():
        raise SystemExit("FATAL: a cell with no non-zero value")
    r = np.expm1(x.astype(np.float64))
    rmin = np.where(nz, r, np.inf).min(axis=1)
    c = r / rmin[:, None]
    cr = np.rint(c)
    resid = np.where(nz, np.abs(c - cr), 0.0).max(axis=1)
    cnt = cr.astype(np.int64)
    L = cnt.sum(axis=1)
    um = ulps(x, recompute(cnt, L)).max(axis=1)
    k = np.ones(len(x), np.int64)
    fail = []
    for i in np.flatnonzero((um > max_ulp) | (resid >= 0.05)):
        ok = False
        for kk in range(2, 11):
            ci = r[i] * (kk / rmin[i])
            cri = np.rint(ci)
            rs = float(np.abs(ci - cri)[nz[i]].max())
            cnti = cri.astype(np.int64)[None, :]
            Li = cnti.sum(axis=1)
            ui = int(ulps(x[i:i + 1], recompute(cnti, Li)).max())
            if rs < 0.05 and ui <= max_ulp:
                cnt[i], L[i], resid[i], um[i], k[i], ok = cnti[0], Li[0], rs, ui, kk, True
                break
        if not ok:
            fail.append(i)
    return cnt, L, resid, um, k, fail, nz


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--expect-src-md5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cells", type=int, default=76)
    ap.add_argument("--block", type=int, default=16384)
    ap.add_argument("--max-ulp", type=int, default=1)
    ap.add_argument("--check-rows", type=int, default=2000)
    ap.add_argument("--chunk", type=int, default=1 << 20,
                    help="HDF5 chunk length of the CSR arrays")
    a = ap.parse_args()

    out = a.out
    stem = out[:-len(".h5ad")]
    tmp = stem + ".partial.h5ad"
    side = {k: f"{stem}{s}" for k,
            s in (("json", ".json"), ("dropped", "_dropped_pairs.tsv"), ("arms", "_arms.tsv"),
                                         ("md5", ".md5"))}
    for p in [out, tmp, *side.values()]:
        if os.path.exists(p):
            raise SystemExit(f"FATAL: {p} exists -- refusing to overwrite")
    T0 = time.time()

    log(f"md5 of the source {a.src}")
    src_md5 = md5_file(a.src)
    if src_md5 != a.expect_src_md5:
        raise SystemExit(f"FATAL: source md5 {src_md5} != expected {a.expect_src_md5}")
    log(f"source md5 OK {src_md5}")

    f = h5py.File(a.src, "r")
    obs = read_elem(f["obs"])
    var = read_elem(f["var"])
    X = f["X"]
    if X.ndim != 2 or X.shape != (len(obs), len(var)) or X.dtype != np.float32:
        raise SystemExit(f"FATAL: X {X.shape} {X.dtype} vs obs {len(obs)} / var {len(var)}")
    log(f"source: {X.shape[0]:,} cells x {X.shape[1]:,} genes; obs columns {list(obs.columns)}")
    for col in ("perturbation", "guide_id", "gem_group", "cell_type"):
        if col not in obs:
            raise SystemExit(f"FATAL: source obs has no {col}")
    if set(obs["cell_type"].astype(str)) != {CELL_TYPE}:
        raise SystemExit("FATAL: more than one cell type")

    # ---- 1. the pairs with at least 76 cells
    lab = obs["perturbation"].astype(str)
    n_by = lab.value_counts()
    if int(n_by.get(CONTROL, 0)) != 1000:
        raise SystemExit(f"FATAL: {n_by.get(CONTROL, 0)} control cells, expected 1,000")
    small = n_by[(n_by.index != CONTROL) & (n_by < a.min_cells)]
    keep = (lab.eq(CONTROL) | ~lab.isin(small.index)).to_numpy()
    rows = np.flatnonzero(keep)
    is_null = lab.str.startswith(NULL_PREFIX)
    gtype = np.where(lab.eq(CONTROL), "non-targeting", np.where(is_null, "null_arm", "targeting"))
    dropped = pd.DataFrame({"cell_type": CELL_TYPE, "perturbation": small.index,
                            "guide_type": ["null_arm" if p.startswith(NULL_PREFIX)
                                           else "targeting" for p in small.index],
                            "n_cells": small.to_numpy()}).sort_values("perturbation").reset_index(
        drop=True)
    kept_lab = lab[keep]
    arms = (kept_lab.value_counts().rename("n_cells").rename_axis("perturbation").sort_index()
            .reset_index())
    n_t = (int(((arms.perturbation != CONTROL)
                & ~arms.perturbation.str.startswith(NULL_PREFIX)).sum()))
    n_n = int(arms.perturbation.str.startswith(NULL_PREFIX).sum())
    log(f"frozen{a.min_cells}: {len(rows):,} cells kept of {len(lab):,}; {len(arms) - 1:,} pairs = "
        f"{n_t:,} targets + {n_n} null arms (+ 1,000 controls); {len(small):,} pairs dropped "
        f"({int((dropped.guide_type == 'null_arm').sum())} null arms), {int(small.sum()):,} cells")

    # ---- pass 1: non-zeros per kept row -> indptr
    log("pass 1: non-zeros per kept row")
    nnz_row = np.empty(len(rows), np.int64)
    pos = 0
    for s in range(0, X.shape[0], a.block):
        e = min(s + a.block, X.shape[0])
        m = keep[s:e]
        if not m.any():
            continue
        xb = X[s:e][m]
        nnz_row[pos:pos + len(xb)] = (xb > 0).sum(axis=1)
        pos += len(xb)
    if pos != len(rows):
        raise SystemExit("FATAL: pass 1 row count")
    indptr = np.zeros(len(rows) + 1, np.int64)
    np.cumsum(nnz_row, out=indptr[1:])
    nnz = int(indptr[-1])
    # the index dtype scipy and anndata would choose
    IDX = np.int64 if max(nnz, len(rows), X.shape[1]) > np.iinfo(np.int32).max else np.int32
    log(f"pass 1 done: {nnz:,} non-zeros ({nnz / (len(rows) * X.shape[1]):.3f} dense); index dtype "
        f"{np.dtype(IDX).name}")

    # ---- write obs / var / uns, then the CSR groups, into the partial file
    ob = pd.DataFrame(index=pd.Index(obs.index[keep].astype(str), name="cell_barcode"))
    for col in ("perturbation", "guide_id", "gem_group", "cell_type"):
        ob[col] = pd.Categorical(obs[col].astype(str).to_numpy()[keep])
    ob["guide_type"] = pd.Categorical(gtype[keep])
    ob["umi_rank_z"] = np.zeros(len(ob), np.float32)
    ob["train_split"] = pd.Categorical(["train"] * len(ob))
    ob["ncounts"] = np.zeros(len(ob), np.float64)          # filled after pass 2
    va = var.copy()

    g = h5py.File(tmp, "w", rdcc_nbytes=1 << 30, rdcc_nslots=1_000_003)
    g.attrs["encoding-type"] = "anndata"
    g.attrs["encoding-version"] = "0.1.0"

    def csr_group(name, dtype):
        grp = g.require_group(name)
        grp.attrs["encoding-type"] = "csr_matrix"
        grp.attrs["encoding-version"] = "0.1.0"
        grp.attrs["shape"] = np.array([len(rows), X.shape[1]], np.int64)
        kw = dict(compression="gzip", chunks=(min(a.chunk, max(nnz, 1)),))
        d = grp.create_dataset("data", shape=(nnz,), dtype=dtype, **kw)
        i = grp.create_dataset("indices", shape=(nnz,), dtype=IDX, **kw)
        grp.create_dataset("indptr", data=indptr.astype(IDX), compression="gzip")
        return d, i

    lay = g.require_group("layers")
    lay.attrs["encoding-type"] = "dict"
    lay.attrs["encoding-version"] = "0.1.0"
    Xd, Xi = csr_group("X", np.float32)
    Cd, Ci = csr_group("layers/counts", np.int32)

    # ---- pass 2: counts + verification + CSR
    log("pass 2: counts, verification, CSR")
    stats = {"max_resid": 0.0, "cells_ulp0": 0, "cells_ulp1": 0, "entries_ulp1": 0, "k_hist": {},
             "failures": 0,
             "max_count": 0, "min_L": None, "max_L": 0}
    L_all = np.empty(len(rows), np.int64)
    fails = []
    pos = 0
    off = 0
    for s in range(0, X.shape[0], a.block):
        e = min(s + a.block, X.shape[0])
        m = keep[s:e]
        if not m.any():
            continue
        xb = X[s:e][m]
        cnt, L, resid, um, k, fail, nz = recover_block(xb, a.max_ulp)
        if fail:
            fails += [int(rows[pos + i]) for i in fail]
        rr, cc = np.nonzero(nz)
        n = len(rr)
        if off + n != indptr[pos + len(xb)]:
            raise SystemExit("FATAL: pass 2 non-zero count differs from pass 1")
        Xd[off:off + n] = xb[rr, cc]
        Xi[off:off + n] = cc.astype(IDX)
        cv = cnt[rr, cc]
        if cv.min() < 1 or cv.max() > np.iinfo(np.int32).max:
            raise SystemExit("FATAL: a recovered count outside [1, int32 max]")
        Cd[off:off + n] = cv.astype(np.int32)
        Ci[off:off + n] = cc.astype(IDX)
        L_all[pos:pos + len(xb)] = L
        stats["max_resid"] = max(stats["max_resid"], float(resid.max()))
        stats["cells_ulp0"] += int((um == 0).sum())
        stats["cells_ulp1"] += int((um == 1).sum())
        stats["entries_ulp1"] += (int((ulps(xb, recompute(cnt, L)) == 1).sum()) if (um == 1).any()
                                  else 0)
        for kk, nk in zip(*np.unique(k, return_counts=True)):
            stats["k_hist"][str(int(kk))] = stats["k_hist"].get(str(int(kk)), 0) + int(nk)
        stats["max_count"] = max(stats["max_count"], int(cv.max()))
        stats["min_L"] = int(L.min()) if stats["min_L"] is None else min(stats["min_L"],
                int(L.min()))
        stats["max_L"] = max(stats["max_L"], int(L.max()))
        pos += len(xb)
        off += n
        if (pos // a.block) % 10 == 0:
            log(f"  {pos:,} / {len(rows):,} cells; max resid {stats['max_resid']:.2e}; ulp1 cells "
                f"{stats['cells_ulp1']}")
    stats["failures"] = len(fails)
    if fails:
        g.close()
        raise SystemExit(f"FATAL: {len(fails)} cells whose counts could not be recovered exactly "
                         f"(first source rows {fails[:10]}); partial file left at {tmp}")
    if pos != len(rows) or off != nnz:
        raise SystemExit("FATAL: pass 2 totals")
    log(f"pass 2 done: every cell recovered; {json.dumps(stats)}")

    ob["ncounts"] = L_all.astype(np.float64)
    write_elem(g, "obs", ob)
    write_elem(g, "var", va)
    for name in ("obsm", "varm", "obsp", "varp"):
        write_elem(g, name, {})
    uns = {
        "frozen": {"rule": f"drop every non-control (cell_type, perturbation) pair with < "
                           f"{a.min_cells} cells (targets "
                           "and null arms); controls always kept",
                   "min_cells": a.min_cells, "n_dropped_pairs": int(len(dropped)),
                   "dropped_cell_type": dropped.cell_type.to_numpy().astype(str),
                   "dropped_perturbation": dropped.perturbation.to_numpy().astype(str),
                   "dropped_guide_type": dropped.guide_type.to_numpy().astype(str),
                   "dropped_n_cells": dropped.n_cells.to_numpy().astype(np.int64)},
        "ctrl_subsample": {"method": "the Replogle essential rule as applied by the cohort "
                                     "selection: numpy default_rng(0).choice(control-pool rows in "
                                     "file order, 1000, replace=False)",
                           "seed": 0, "cap_per_cell_type": 1000, "control": CONTROL,
                           "n_controls_after": {CELL_TYPE: 1000}},
        "counts_reconstruction": {
            "source": a.src, "source_md5": src_md5,
            "method": "c = k * expm1(float64 X) / min non-zero expm1(float64 X) per cell, rounded; "
                      "k = 1 unless k = 2..10 was needed; verified by recomputing "
                      "float32(log1p(float32 c * float64 (1e4 / sum c))) against X",
            "max_ulp_tolerated": a.max_ulp, **{k_: (json.dumps(v) if isinstance(v, dict) else v)
                                               for k_, v in stats.items()}},
    }
    write_elem(g, "uns", uns)
    g.close()
    f.close()

    # ---- read-back
    log("read-back check")
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(rows), min(a.check_rows, len(rows)), replace=False))
    # not anndata backed mode: it loads layers['counts'] (~72 GB here) into memory
    with h5py.File(tmp, "r") as h:
        o_ = read_elem(h["obs"])
        v_ = read_elem(h["var"])
        shp = tuple(int(v) for v in h["X"].attrs["shape"])
    if (shp != (len(rows), X.shape[1]) or not o_.index.equals(ob.index)
        or not v_.index.equals(va.index)):
        raise SystemExit("FATAL: read-back axes")
    with h5py.File(tmp, "r") as h, h5py.File(a.src, "r") as s_:
        Xs = s_["X"]
        ip = h["X/indptr"][:]
        for j in pick:
            a0, a1 = ip[j], ip[j + 1]
            src = Xs[rows[j]]
            dense = np.zeros(X.shape[1], np.float32)
            dense[h["X/indices"][a0:a1]] = h["X/data"][a0:a1]
            if not np.array_equal(dense.view(np.int32), src.view(np.int32)):
                raise SystemExit(f"FATAL: read-back X row {j} differs from source row {rows[j]}")
            cd = np.zeros(X.shape[1], np.int64)
            cd[h["layers/counts/indices"][a0:a1]] = h["layers/counts/data"][a0:a1]
            if (int(ulps(src[None, :], recompute(cd[None, :], cd.sum(keepdims=True))).max())
                > a.max_ulp):
                raise SystemExit(f"FATAL: read-back counts row {j} do not reproduce X")
    log(f"read-back OK on {len(pick):,} random rows")

    os.rename(tmp, out)
    out_md5 = md5_file(out)
    dropped.to_csv(side["dropped"], sep="\t", index=False)
    arms.to_csv(side["arms"], sep="\t", index=False)
    with open(side["md5"], "w") as fh:
        fh.write(f"{out_md5}  {os.path.basename(out)}\n")
    prov = {"step": "02_select_pairs_recover_counts", "argv": sys.argv[1:],
            "source": a.src, "source_md5": src_md5, "output": out, "output_md5": out_md5,
            "cells": int(len(rows)), "genes": int(X.shape[1]), "nnz": nnz,
            "pairs": int(len(arms) - 1),
            "targets": n_t, "null_arms": n_n, "controls": 1000, "dropped_pairs": int(len(dropped)),
            "dropped_null_arms": int((dropped.guide_type == "null_arm").sum()),
            "dropped_cells": int(small.sum()),
            "cells_per_pair": {"min": int(arms.loc[arms.perturbation != CONTROL, "n_cells"].min()),
                               "median": float(arms.loc[arms.perturbation != CONTROL,
                                                        "n_cells"].median()),
                               "max": int(arms.loc[arms.perturbation != CONTROL, "n_cells"].max())},
            "reconstruction": stats, "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                                                  "anndata": ad.__version__,
                                                  "h5py": h5py.__version__},
            "elapsed_s": round(time.time() - T0, 1)}
    with open(side["json"], "w") as fh:
        json.dump(prov, fh, indent=2)
    log(f"DONE {out} md5 {out_md5} ({prov['elapsed_s']:.0f} s)")


if __name__ == "__main__":
    main()
