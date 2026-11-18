"""Compare a rebuilt data object with the published one: names, X, layers and obs columns.

Both files are streamed with h5py in row blocks, so the comparison needs little memory (a few GB
for the largest objects). Checked:
  - obs_names and var_names: equal, in the same order;
  - X and every layer of the published file (or those named by --layers): equal values. CSR matrices
    with the same row pointers are compared entry by entry (indices exactly, data bitwise);
    otherwise, and for dense matrices, row blocks are compared as dense arrays. Float data may
    differ by at most --x-max-ulp float32 ulps in X (default 0); the report gives the ulp histogram
    (0 / 1 / 2 / > 2) and the share of bitwise-equal entries. Layers must be equal exactly;
  - obs columns (--obs-cols, default every column of the published file): values equal (categories
    and strings as text, numbers exactly, NaN == NaN); dtype differences are reported, not failed.
Exit 0 when everything listed above is equal (PASS), 1 otherwise. --report writes the details as
JSON.

Usage (from the repository root):
  python -m data_prep.common.compare_objects --rebuilt <new>.h5ad --published <old>.h5ad \\
      [--obs-cols perturbation,cell_type] [--x-max-ulp 1] [--layers none] [--report <file>.json]
"""
import argparse
import json
import sys

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem


def axis_names(f, key):
    g = f[key]
    return pd.Index(read_elem(g[g.attrs["_index"]])).astype(str)


def obs_column_names(f):
    return [c.decode() if isinstance(c, bytes) else str(c)
            for c in f["obs"].attrs.get("column-order", [])]


class Matrix:
    """Row-block access to an h5ad matrix (CSR group or dense dataset)."""

    def __init__(self, f, key):
        obj = f[key]
        if isinstance(obj, h5py.Dataset):
            self.kind, self.shape, self.obj = "dense", tuple(obj.shape), obj
        else:
            enc = obj.attrs.get("encoding-type")
            enc = enc.decode() if isinstance(enc, bytes) else enc
            if enc != "csr_matrix":
                raise SystemExit(f"ERROR: {key} is {enc}; only CSR and dense matrices are compared")
            self.kind, self.shape, self.obj = "csr", tuple(int(v) for v in obj.attrs["shape"]), obj
            self.indptr = obj["indptr"][:].astype(np.int64)
        self.dtype = self.obj.dtype if self.kind == "dense" else self.obj["data"].dtype

    def dense(self, b0, b1):
        if self.kind == "dense":
            return np.asarray(self.obj[b0:b1])
        s0, s1 = int(self.indptr[b0]), int(self.indptr[b1])
        m = sp.csr_matrix((self.obj["data"][s0:s1], self.obj["indices"][s0:s1],
                           self.indptr[b0:b1 + 1] - s0),
                          shape=(b1 - b0, self.shape[1]))
        return m.toarray()

    def entries(self, b0, b1):
        s0, s1 = int(self.indptr[b0]), int(self.indptr[b1])
        return self.obj["indices"][s0:s1], self.obj["data"][s0:s1]


def ulp_hist(a, b):
    """ulp distance histogram (0 / 1 / 2 / >2) and max of two float32 arrays of the same shape."""
    ia = a.astype(np.float32).view(np.int32).astype(np.int64)
    ib = b.astype(np.float32).view(np.int32).astype(np.int64)
    d = np.abs(ia - ib)
    both_nan = np.isnan(a) & np.isnan(b)
    d[both_nan] = 0
    return np.bincount(np.minimum(d, 3).ravel(), minlength=4), int(d.max()) if d.size else 0


def compare_matrix(A, B, name, block_rows, max_ulp, is_float):
    """Values of two matrices; returns a report dict with 'equal'."""
    rep = {"rebuilt": f"{A.kind} {A.shape} {A.dtype}", "published": f"{B.kind} {B.shape} {B.dtype}"}
    if A.shape != B.shape:
        rep.update(equal=False, reason="shape")
        return rep
    hist, worst, n_diff_int = np.zeros(4, np.int64), 0, 0
    fast = A.kind == B.kind == "csr" and np.array_equal(A.indptr, B.indptr)
    rep["path"] = "entries (same row pointers)" if fast else "dense row blocks"
    n = A.shape[0]
    for b0 in range(0, n, block_rows):
        b1 = min(b0 + block_rows, n)
        if fast:
            ia, da = A.entries(b0, b1)
            ib, db = B.entries(b0, b1)
            if not np.array_equal(ia.astype(np.int64), ib.astype(np.int64)):
                fast = False
                rep["path"] = "dense row blocks (indices differ from row %d)" % b0
            else:
                a, b = da, db
        if not fast:
            a, b = A.dense(b0, b1), B.dense(b0, b1)
        if is_float:
            h, w = ulp_hist(a, b)
            hist += h
            worst = max(worst, w)
        else:
            n_diff_int += int((a != b).sum())
    if is_float:
        tot = int(hist.sum())
        rep.update(ulp_hist_0_1_2_gt2=[int(v) for v in hist], max_ulp=worst,
                   bitwise_share=float(hist[0] / tot) if tot else 1.0, max_ulp_allowed=max_ulp,
                   equal=worst <= max_ulp)
    else:
        rep.update(differing_entries=n_diff_int, equal=n_diff_int == 0)
    print(f"  {name}: {'EQUAL' if rep['equal'] else 'DIFFERENT'} {json.dumps(rep)}", flush=True)
    return rep


def obs_column(f, c):
    return pd.Series(read_elem(f["obs"][c]))


def compare_obs(fa, fb, cols):
    out = {}
    for c in cols:
        if c not in fb["obs"] or c not in fa["obs"]:
            where = "published" if c not in fb["obs"] else "rebuilt"
            out[c] = {"equal": False, "reason": f"absent from the {where} file"}
            continue
        a, b = obs_column(fa, c), obs_column(fb, c)
        rec = {"dtype_rebuilt": str(a.dtype), "dtype_published": str(b.dtype)}
        if len(a) != len(b):
            rec.update(equal=False, reason="length")
        elif any(isinstance(s_.dtype, pd.CategoricalDtype) or s_.dtype == object for s_ in (a, b)):
            diff = a.astype(str).to_numpy() != b.astype(str).to_numpy()
            rec.update(differing=int(diff.sum()), equal=not diff.any())
        else:
            av, bv = a.to_numpy().astype(np.float64), b.to_numpy().astype(np.float64)
            diff = ~((av == bv) | (np.isnan(av) & np.isnan(bv)))
            rec.update(differing=int(diff.sum()), equal=not diff.any())
        out[c] = rec
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rebuilt", required=True)
    ap.add_argument("--published", required=True)
    ap.add_argument("--obs-cols", default=None,
                    help="comma-separated obs columns (default: all of the published file)")
    ap.add_argument("--x-max-ulp", type=int, default=0,
                    help="float32 ulps X may differ by (default 0)")
    ap.add_argument("--layers", default=None,
                    help="comma-separated layers to compare (default: every layer of the published "
                         "file; 'none' compares no layer)")
    ap.add_argument("--block-rows", type=int, default=20_000)
    ap.add_argument("--report", default=None, help="write the details as JSON here")
    a = ap.parse_args(argv)
    ok, rep = True, {"rebuilt": a.rebuilt, "published": a.published}
    with h5py.File(a.rebuilt, "r") as fa, h5py.File(a.published, "r") as fb:
        for ax in ("obs", "var"):
            na, nb = axis_names(fa, ax), axis_names(fb, ax)
            same = na.equals(nb)
            rep[f"{ax}_names"] = {"equal": bool(same), "n_rebuilt": len(na), "n_published": len(nb),
                                  "same_set": bool(set(na) == set(nb))}
            ok &= same
            print(f"{ax}_names: {'EQUAL' if same else 'DIFFERENT'} ({len(na):,} vs {len(nb):,})",
                  flush=True)
        if not ok:
            print("names differ: matrices and columns are not compared", flush=True)
        else:
            XA, XB = Matrix(fa, "X"), Matrix(fb, "X")
            rep["X"] = compare_matrix(XA, XB, "X", a.block_rows, a.x_max_ulp,
                                      np.dtype(XB.dtype).kind == "f")
            ok &= rep["X"]["equal"]
            layers = list(fb["layers"].keys()) if "layers" in fb else []
            if a.layers is not None:
                layers = [] if a.layers == "none" else a.layers.split(",")
            rep["layers"] = {}
            for k in layers:
                if "layers" not in fa or k not in fa["layers"]:
                    rep["layers"][k] = {"equal": False, "reason": "absent from the rebuilt file"}
                    ok = False
                    continue
                LA, LB = Matrix(fa, f"layers/{k}"), Matrix(fb, f"layers/{k}")
                rep["layers"][k] = compare_matrix(LA, LB, f"layers/{k}", a.block_rows, 0,
                                                  np.dtype(LB.dtype).kind == "f")
                ok &= rep["layers"][k]["equal"]
            cols = a.obs_cols.split(",") if a.obs_cols else obs_column_names(fb)
            rep["obs_columns"] = compare_obs(fa, fb, cols)
            for c, r in rep["obs_columns"].items():
                print(f"  obs[{c}]: {'EQUAL' if r['equal'] else 'DIFFERENT'} {json.dumps(r)}",
                      flush=True)
                ok &= r["equal"]
    rep["verdict"] = "PASS" if ok else "FAIL"
    print(f"VERDICT: {rep['verdict']}", flush=True)
    if a.report:
        with open(a.report, "w") as fh:
            json.dump(rep, fh, indent=1, default=str)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
