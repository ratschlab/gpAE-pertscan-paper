"""Shi label input and model input (before the redraw), selected from the shards by cell lists.

The Shi atlas (Hugging Face perturbai/wholebrain_crispr_atlas) ships 14 AnnData shards: 7,720,300
cells x 27,658 features (19,070 genes and 8,588 guide-capture features) of raw integer counts. The
code that selected the paper's cells and genes is not available, so this script rebuilds the two
objects from the shards and lists of their cells and genes (extract_lists.py writes them):
  --model-cells  the model input's cells in order: obs_name, scp_name (the shard), predicted_group,
                 gene_target, the guide UMI column behind umi_rank_z (--umi-col, default
                 guide_umi_top), and optionally umi_rank_z and train_split as stored;
  --label-cells  the label input's cells in order: obs_name, scp_name, predicted_group, gene_target;
  --genes        the model input's genes in order (column var_name);
  --label-genes  the label input's genes, if they differ (default: --genes).
Each object holds the listed cells over the listed genes, with every shard obs column and the
list's var columns. X is log1p CP10K over these genes (float32 CSR) by --x-convention (default
f32_div_log1p64, the convention of the redraw; X may differ from the published objects' by 1
float32 ulp); layers['counts'] holds int32 counts in the model input and, with --label-counts, in
the label input (TRADE in analyses/heldout_pilot reads them; about 50 GB more). umi_rank_z is gpae's
add_umi_rank_z over the model input's cells by gene_target; --umi-rank-z picks the recomputed
values, the list's, or 'auto' (default: the recomputed values, or the list's if they differ).

Outputs in --out-dir (refuses to overwrite): shi_label_input.h5ad,
shi_model_input_before_redraw.h5ad and shi_select_cells.json (counts and checks). Memory: about
100 GB.

Usage (from the repository root):
  python -m data_prep.shi.01_select_cells --shards-dir <dir>/h5ads \\
      --model-cells shi_model_input_cells.tsv.gz --label-cells shi_label_input_cells.tsv.gz \\
      --genes shi_genes.tsv --out-dir <out>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

from data_prep.common.impute_target_genes import x_values

LABEL_OUT = "shi_label_input.h5ad"
MODEL_OUT = "shi_model_input_before_redraw.h5ad"
REPORT = "shi_select_cells.json"
SHARD_GLOB = "WB8588_*.h5ad"
X_CONVENTIONS = ("f32_div_log1p64", "f32_div")
I32MAX = int(np.iinfo(np.int32).max)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def read_table(path, required, name):
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in required if c not in t.columns]
    if missing:
        fail(f"{name} {path}: no column(s) {missing} (header: {list(t.columns)})")
    return t


def cell_keys(t, by_shard):
    """'<shard>\\t<obs_name>' per row (the shard part is empty when cells are matched by obs_name
    only)."""
    shard = t["scp_name"].astype(str) if by_shard else pd.Series("", index=t.index)
    return pd.Index(shard + "\t" + t["obs_name"].astype(str))


def gene_list(path):
    t = read_table(path, ["var_name"], "genes")
    if t["var_name"].duplicated().any():
        fail(f"{path}: duplicate var_name")
    return t


def index_dtype(nnz, shape):
    """The CSR index dtype scipy (and so anndata) uses for a matrix of this size."""
    return np.int64 if max(int(nnz), *map(int, shape)) > I32MAX else np.int32


def shard_obs(f, shard, by_shard):
    """The shard's obs and the key of each of its cells (as cell_keys builds them)."""
    obs = read_elem(f["obs"])
    names = obs.index.astype(str)
    keys = pd.Index((shard if by_shard else "") + "\t" + names)
    return obs, keys


def read_counts(g, rows, src_cols, block_rows):
    """Counts of the sorted shard rows `rows` over the source columns `src_cols` (in output order).

    Returns (data int32, indices int32, nnz per row): CSR pieces with sorted indices, no explicit
    zeros. The shard matrix is read in contiguous row blocks that contain at least one wanted
    row."""
    enc = g.attrs.get("encoding-type")
    enc = enc.decode() if isinstance(enc, bytes) else enc
    if enc != "csr_matrix":
        fail(f"shard X is {enc}, expected csr_matrix")
    shape = tuple(int(v) for v in g.attrs["shape"])
    ip = g["indptr"][:].astype(np.int64)
    out_d, out_i, out_n = [], [], []
    n_rows = shape[0]
    for b0 in range(0, n_rows, block_rows):
        b1 = min(b0 + block_rows, n_rows)
        sel = rows[(rows >= b0) & (rows < b1)]
        if len(sel) == 0:
            continue
        s0, s1 = int(ip[b0]), int(ip[b1])
        block = sp.csr_matrix((g["data"][s0:s1], g["indices"][s0:s1], ip[b0:b1 + 1] - s0),
                              shape=(b1 - b0, shape[1]))
        sub = block[sel - b0][:, src_cols].tocsr()
        sub.sum_duplicates()
        sub.sort_indices()
        d = sub.data
        if not np.array_equal(d, np.round(d)) or (d < 0).any():
            fail("shard counts are not non-negative integers")
        sub.data = d.astype(np.int64)
        sub.eliminate_zeros()
        if sub.data.size and sub.data.max() > I32MAX:
            fail("a count exceeds int32")
        out_d.append(sub.data.astype(np.int32))
        out_i.append(sub.indices.astype(np.int32))
        out_n.append(np.diff(sub.indptr).astype(np.int64))
    if not out_n:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int64)
    return np.concatenate(out_d), np.concatenate(out_i), np.concatenate(out_n)


def gather(pool, pos, block_rows=50_000):
    """CSR arrays (data, indices, indptr) of the pool rows `pos`, in that order, built row block by
    block."""
    D, I, N = pool["data"], pool["indices"], pool["nnz"]
    start = np.concatenate([[0], np.cumsum(N)[:-1]]).astype(np.int64)
    n_out = N[pos]
    indptr = np.zeros(len(pos) + 1, np.int64)
    np.cumsum(n_out, out=indptr[1:])
    nnz = int(indptr[-1])
    data = np.empty(nnz, np.int32)
    idt = index_dtype(nnz, (len(pos), pool["n_cols"]))
    indices = np.empty(nnz, idt)
    for b0 in range(0, len(pos), block_rows):
        b1 = min(b0 + block_rows, len(pos))
        o0, o1 = int(indptr[b0]), int(indptr[b1])
        k = n_out[b0:b1]
        src = np.repeat(start[pos[b0:b1]] - indptr[b0:b1], k) + np.arange(o0, o1, dtype=np.int64)
        data[o0:o1] = D[src]
        indices[o0:o1] = I[src]
    return data, indices, indptr.astype(idt)


def x_from_counts(data, indptr, conv, block_rows=50_000):
    """X data (float32) for counts CSR (data, indptr): log1p CP10K over the row sums, by `conv`."""
    n = len(indptr) - 1
    out = np.empty(len(data), np.float32)
    lib = np.zeros(n, np.int64)
    for b0 in range(0, n, block_rows):
        b1 = min(b0 + block_rows, n)
        o0, o1 = int(indptr[b0]), int(indptr[b1])
        nnz = np.diff(indptr[b0:b1 + 1]).astype(np.int64)
        rr = np.repeat(np.arange(b1 - b0), nnz)
        lb = np.bincount(rr, weights=data[o0:o1], minlength=b1 - b0).astype(np.int64)
        if (lb <= 0).any():
            fail("a selected cell has no counts over the listed genes")
        lib[b0:b1] = lb
        out[o0:o1] = x_values(data[o0:o1], nnz, lb, conv)
    return out, lib


def categorise(obs, categorical_cols):
    for c in obs.columns:
        if c in categorical_cols or isinstance(obs[c].dtype, pd.CategoricalDtype):
            obs[c] = pd.Categorical(obs[c].astype(object))
    return obs


def umi_rank_z_values(obs, umi_col):
    """gpae.utils.preprocessing.add_umi_rank_z over these cells, by gene_target."""
    try:
        from gpae.utils.preprocessing import add_umi_rank_z
    except ImportError as e:
        fail(f"umi_rank_z needs the gpae package (gpae.utils.preprocessing.add_umi_rank_z): {e}")
    return add_umi_rank_z(ad.AnnData(obs=obs[["gene_target", umi_col]].copy()),
                          pert_col="gene_target",
                          umi_col=umi_col)


def compare_labels(obs, t, cols, what):
    """The list's columns against the shard obs of the same cells (as strings)."""
    out = {}
    for c in cols:
        if c not in obs.columns:
            out[c] = "absent from the shards"
            continue
        a = obs[c].astype(str).to_numpy()
        b = t[c].astype(str).to_numpy()
        n = int((a != b).sum())
        out[c] = n
        if n:
            fail(f"{what}: {c} differs between the list and the shards in {n} cells")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards-dir", required=True, help="folder with the WB8588_*.h5ad shards")
    ap.add_argument("--model-cells", required=True,
                    help="the model input's cells (TSV, optionally gzip)")
    ap.add_argument("--label-cells", required=True,
                    help="the label input's cells (TSV, optionally gzip)")
    ap.add_argument("--genes", required=True,
                    help="the model input's genes (TSV with column var_name)")
    ap.add_argument("--label-genes", default=None,
                    help="the label input's genes (default: --genes)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--umi-col", default="guide_umi_top",
                    help="the guide UMI column behind umi_rank_z")
    ap.add_argument("--umi-rank-z", choices=["auto", "recompute", "list"], default="auto")
    ap.add_argument("--x-convention", choices=X_CONVENTIONS, default="f32_div_log1p64")
    ap.add_argument("--block-rows", type=int, default=20_000, help="shard rows per read")
    ap.add_argument("--label-counts", action="store_true",
                    help="also write the counts layer into the label input (for analyses/heldout_pilot's TRADE)")
    a = ap.parse_args(argv)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = {"label": out_dir / LABEL_OUT, "model": out_dir / MODEL_OUT, "report": out_dir / REPORT}
    ex = [str(p) for p in outs.values() if p.exists()]
    if ex:
        fail("refusing to overwrite existing outputs:\n  " + "\n  ".join(ex))

    mt = read_table(a.model_cells, ["obs_name", "predicted_group", "gene_target", a.umi_col],
                    "--model-cells")
    lt = read_table(a.label_cells, ["obs_name", "predicted_group", "gene_target"], "--label-cells")
    by_shard = "scp_name" in mt.columns and "scp_name" in lt.columns
    mk, lk = cell_keys(mt, by_shard), cell_keys(lt, by_shard)
    for k, name in ((mk, "--model-cells"), (lk, "--label-cells")):
        if k.duplicated().any():
            fail(f"{name}: duplicate cells, e.g. {list(k[k.duplicated()][:3])}")
    genes = gene_list(a.genes)
    lgenes = gene_list(a.label_genes) if a.label_genes else genes
    union_genes = list(dict.fromkeys(list(genes["var_name"]) + list(lgenes["var_name"])))
    wanted = set(mk) | set(lk)
    log(f"lists: model {len(mt):,} cells, label {len(lt):,} cells ({len(wanted):,} distinct); "
        f"genes {len(genes):,} (label {len(lgenes):,}); matching by "
        f"{'scp_name and obs_name' if by_shard else 'obs_name'}")

    shards = sorted(Path(a.shards_dir).glob(SHARD_GLOB))
    if not shards:
        fail(f"no {SHARD_GLOB} in {a.shards_dir}")
    pool = {"data": [], "indices": [], "nnz": [], "keys": [], "obs": [], "n_cols": len(union_genes)}
    cat_cols, per_shard, columns = set(), {}, None
    for path in shards:
        with h5py.File(path, "r") as f:
            obs, keys = shard_obs(f, path.stem, by_shard)
            hit = np.flatnonzero(keys.isin(wanted))
            per_shard[path.stem] = int(len(hit))
            if len(hit) == 0:
                log(f"{path.name}: {len(obs):,} cells, none listed")
                continue
            if keys[hit].duplicated().any():
                fail(f"{path.name}: listed cells occur twice in the shard")
            var = read_elem(f["var"])
            vn = pd.Index(var.index.astype(str))
            if not vn.is_unique:
                dup = set(vn[vn.duplicated()]) & set(union_genes)
                if dup:
                    fail(f"{path.name}: listed genes are not unique var names: {sorted(dup)[:5]}")
            src_cols = vn.get_indexer(union_genes)
            if (src_cols < 0).any():
                miss = [g for g, c in zip(union_genes, src_cols) if c < 0]
                fail(f"{path.name}: {len(miss)} listed genes are not var names, e.g. {miss[:5]}")
            d, i, n = read_counts(f["X"], hit, src_cols, a.block_rows)
        o = obs.iloc[hit].copy()
        cat_cols |= {c for c in o.columns if isinstance(o[c].dtype, pd.CategoricalDtype)}
        o = o.apply(lambda s: s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s)
        columns = list(o.columns) if columns is None else columns
        if list(o.columns) != columns:
            log(f"NOTE {path.name}: obs columns differ from the first shard's")
        pool["data"].append(d)
        pool["indices"].append(i)
        pool["nnz"].append(n)
        pool["keys"].append(keys[hit])
        pool["obs"].append(o)
        log(f"{path.name}: {len(obs):,} cells, {len(hit):,} listed, {int(n.sum()):,} non-zeros")
    pool_keys = pd.Index(np.concatenate([np.asarray(k) for k in pool["keys"]]))
    if pool_keys.has_duplicates:
        fail("listed cells occur in several shards; give scp_name (the shard) in both cell lists")
    found = set(pool_keys)
    missing = [k for k in mk.append(lk).unique() if k not in found]
    if missing:
        fail(f"{len(missing):,} listed cells are not in the shards, e.g. "
             f"{[m.replace(chr(9), ' / ') for m in missing[:5]]}")
    pool = {"data": np.concatenate(pool["data"]), "indices": np.concatenate(pool["indices"]),
            "nnz": np.concatenate(pool["nnz"]), "obs": pd.concat(pool["obs"]),
            "n_cols": len(union_genes)}
    log(f"read {len(pool_keys):,} cells, {len(pool['data']):,} non-zeros over {len(union_genes):,} "
        f"genes")

    report = {"x_convention": a.x_convention, "cells_per_shard": per_shard,
              "matching": "scp_name and obs_name" if by_shard else "obs_name"}
    for what, t, keys, gl in (("label", lt, lk, lgenes), ("model", mt, mk, genes)):
        pos = pool_keys.get_indexer(keys)
        cols = pd.Index(union_genes).get_indexer(gl["var_name"])
        data, indices, indptr = gather(pool, pos)
        # the label genes differ: subset and re-index
        if not np.array_equal(cols, np.arange(len(cols))):
            M = sp.csr_matrix((data, indices, indptr),
                              shape=(len(pos), len(union_genes)))[:, cols].tocsr()
            M.sort_indices()
            data, indptr = M.data, M.indptr
            indices = M.indices.astype(index_dtype(M.nnz, M.shape))
            indptr = indptr.astype(indices.dtype)
            del M
        xdata, lib = x_from_counts(data, indptr, a.x_convention)
        obs = pool["obs"].iloc[pos].copy()
        obs.index = pd.Index(t["obs_name"].astype(str).to_numpy())
        rep = {"cells": int(len(pos)), "genes": int(len(gl)), "nnz": int(len(data)),
               "index_dtype": str(indices.dtype), "library_min_median_max":
               [int(lib.min()), float(np.median(lib)), int(lib.max())],
               "list_vs_shards": compare_labels(obs, t, ["predicted_group", "gene_target"]
                                                + (["scp_name"] if "scp_name" in t else []), what)}
        var = pd.DataFrame(index=pd.Index(gl["var_name"].to_numpy()))
        for c in gl.columns:
            if c != "var_name":
                var[c] = gl[c].to_numpy()
        X = sp.csr_matrix((xdata, indices, indptr), shape=(len(pos), len(gl)))
        if what == "model":
            umi = pd.to_numeric(t[a.umi_col]).astype(np.float32).to_numpy()
            if a.umi_col in obs.columns:
                same = np.array_equal(obs[a.umi_col].to_numpy(np.float32), umi)
                rep[f"{a.umi_col}_list_equals_shards"] = bool(same)
                if not same:
                    log(f"NOTE: {a.umi_col} of the list differs from the shards; the list's values "
                        f"are used")
            obs[a.umi_col] = umi
            recomputed = umi_rank_z_values(obs, a.umi_col)
            stored = (pd.to_numeric(t["umi_rank_z"]).astype(np.float32).to_numpy()
                      if "umi_rank_z" in t else None)
            choice = a.umi_rank_z
            if stored is not None:
                eq = np.array_equal(recomputed, stored, equal_nan=True)
                d = np.abs(recomputed.astype(np.float64) - stored.astype(np.float64))
                rep["umi_rank_z_recomputed_equals_list"] = bool(eq)
                rep["umi_rank_z_cells_differing"] = int((~np.isclose(recomputed, stored, rtol=0,
                                                                     atol=0,
                                                                     equal_nan=True)).sum())
                rep["umi_rank_z_max_abs_diff"] = (float(np.nanmax(d)) if np.isfinite(d).any()
                                                  else None)
                if choice == "auto":
                    choice = "recompute" if eq else "list"
            elif choice in ("auto", "list"):
                if choice == "list":
                    fail("--umi-rank-z list needs a umi_rank_z column in --model-cells")
                choice = "recompute"
            obs["umi_rank_z"] = recomputed if choice == "recompute" else stored
            rep["umi_rank_z_source"] = choice
            log(f"umi_rank_z: {choice}" + ("" if stored is None else
                f" (recomputed == list: {rep['umi_rank_z_recomputed_equals_list']})"))
            if "train_split" in t:
                obs["train_split"] = pd.Categorical(t["train_split"].to_numpy())
            C = sp.csr_matrix((data, indices, indptr), shape=(len(pos), len(gl)))
            A = ad.AnnData(X=X, obs=categorise(obs, cat_cols), var=var, layers={"counts": C})
        elif a.label_counts:
            C = sp.csr_matrix((data, indices, indptr), shape=(len(pos), len(gl)))
            A = ad.AnnData(X=X, obs=categorise(obs, cat_cols), var=var, layers={"counts": C})
            rep["counts_layer"] = True
        else:
            A = ad.AnnData(X=X, obs=categorise(obs, cat_cols), var=var)
        for c in A.obs.columns:
            if isinstance(A.obs[c].dtype, pd.CategoricalDtype):
                A.obs[c] = A.obs[c].cat.remove_unused_categories()
        A.write_h5ad(outs[what], compression=None)
        report[what] = rep
        log(f"wrote {outs[what].name}: {A.n_obs:,} cells x {A.n_vars:,} genes, nnz {len(data):,}")
        del A, X, data, indices, indptr, xdata
    outs["report"].write_text(json.dumps(report, indent=1) + "\n")
    log(f"wrote {outs['report'].name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
