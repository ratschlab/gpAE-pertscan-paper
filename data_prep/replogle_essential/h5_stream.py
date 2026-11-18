"""Streaming h5ad helpers of the Replogle essential build (03_null_arms_cap_controls.py).

Large perturb-seq files (here about 1e9 non-zeros) hold one CSR matrix of several GB per layer in
memory, more once scipy promotes the indices to int64. The build therefore never holds a full
matrix: it streams CSR rows in blocks with h5py and appends them to the output with h5py. This
module holds the pieces:

  - CSRSource: row-block reader of an h5ad csr_matrix group (one indptr read, then contiguous
    slices).
  - CSRWriter: append-only writer of an h5ad csr_matrix group (resizable chunked datasets; indptr
    and the encoding attrs written on close).
  - write_meta: obs / var / uns / obsm / varm / obsp / varp and the root attrs, through anndata's
    own write_elem, so the file is a standard h5ad.
  - index_dtype: the index dtype anndata would write (int32 when nnz and both dimensions fit in
    int32, else int64). The memory projection of the own-target redraw reads it from disk.
  - x_f64_mul: the X convention, log1p(counts * (1e4 / lib)) in float64 stored as float32, as in
    the build scripts and the 'f64_mul' convention of the redraw.
  - umi_rank_z: per-perturbation z-scored average rank of a guide UMI count column, as
    gpae.utils.preprocessing.add_umi_rank_z. Not used for Replogle essential (no guide UMIs).
  - provenance: md5 of files, refuse-to-overwrite, a logger with elapsed time and peak RSS.

No randomness here; every seed lives in the calling script.
"""
import hashlib
import resource
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata, zscore

try:
    from anndata.io import read_elem, write_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem, write_elem

SCALE = 1e4
I32MAX = int(np.iinfo(np.int32).max)
CHUNK_ENTRIES = 1 << 20  # h5 chunk of the written data/indices datasets (4-8 MB)
T0 = time.time()


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)


def log(msg):
    print(f"[{time.time() - T0:8.1f}s | peak {peak_gb():6.1f} GB] {msg}", flush=True)


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def refuse_existing(paths):
    exists = [str(p) for p in paths if Path(p).exists()]
    if exists:
        raise SystemExit("refusing to overwrite existing outputs:\n  " + "\n  ".join(exists))


def read_part(path, key):
    with h5py.File(path, "r") as f:
        return read_elem(f[key])


def comp_kwargs(compression):
    """h5py dataset kwargs: 'gzip' = level 4 (h5py's default level, what anndata writes for
    compression='gzip'), 'none' = uncompressed."""
    if compression == "gzip":
        return {"compression": "gzip", "compression_opts": 4}
    if compression in (None, "none"):
        return {}
    raise ValueError(compression)


def index_dtype(nnz, shape):
    """The CSR index dtype scipy (and so anndata) uses for a matrix of this size."""
    return np.dtype(np.int64) if max(int(nnz), int(shape[0]), int(shape[1])) > I32MAX else \
        np.dtype(np.int32)


def x_f64_mul(cdata, nnz_per_row, lib):
    """As in data_prep/frangieh/01_build_h5ad.py: float32(log1p(c * float64(1e4 / lib))); lib =
    kept-gene row sums (integers), one per row, repeated over the row's stored entries."""
    lib = np.asarray(lib, dtype=np.int64)
    return (np.log1p(cdata * np.repeat((SCALE / lib).astype(np.float64),
                                       nnz_per_row)).astype(np.float32))


def umi_rank_z(labels, umi):
    """gpae.utils.preprocessing.add_umi_rank_z: per label, rankdata(float32(umi), 'average'), then
    zscore (ddof 0) as float32; a label with one cell gets 0."""
    labels = pd.Series(np.asarray(labels).astype(str))
    vals_all = np.asarray(umi).astype(np.float32)
    out = np.zeros(len(labels), dtype=np.float32)
    for _, idx in labels.groupby(labels, sort=True).indices.items():
        r = rankdata(vals_all[idx], method="average")
        out[idx] = zscore(r).astype(np.float32) if len(r) > 1 else np.zeros(len(r), np.float32)
    if not np.isfinite(out).all():
        raise SystemExit("umi_rank_z: non-finite values (a label whose cells all share one UMI "
                         "count)")
    return out


class CSRSource:
    """Row-block reader of an h5ad csr_matrix group."""

    def __init__(self, group):
        enc = group.attrs.get("encoding-type")
        enc = enc.decode() if isinstance(enc, bytes) else enc
        if enc != "csr_matrix":
            raise SystemExit(f"{group.name}: encoding-type {enc!r}, expected csr_matrix")
        self.g = group
        self.shape = tuple(int(v) for v in group.attrs["shape"])
        self.indptr = group["indptr"][:].astype(np.int64)
        if len(self.indptr) != self.shape[0] + 1:
            raise SystemExit(f"{group.name}: indptr length {len(self.indptr)} != n_rows + 1")
        self.nnz = int(self.indptr[-1])
        if group["data"].shape[0] != self.nnz or group["indices"].shape[0] != self.nnz:
            raise SystemExit(f"{group.name}: data/indices length != indptr[-1]")

    def info(self):
        d, i = self.g["data"], self.g["indices"]
        return {"shape": self.shape, "nnz": self.nnz, "data": str(d.dtype), "indices": str(i.dtype),
                "indptr": str(self.g["indptr"].dtype), "compression": d.compression,
                "chunks": d.chunks}

    def block(self, b0, b1, data=True, indices=True):
        """(nnz per row, indices, data) of rows b0..b1-1 (one contiguous read per dataset)."""
        s0, s1 = int(self.indptr[b0]), int(self.indptr[b1])
        nnz = np.diff(self.indptr[b0:b1 + 1])
        ix = self.g["indices"][s0:s1] if indices else None
        dx = self.g["data"][s0:s1] if data else None
        return nnz, ix, dx

    def selected(self, rows, block_rows):
        """Yield (rows_in_block, nnz per selected row, indices, data) for sorted unique `rows`,
        reading the source in contiguous row blocks that contain at least one selected row."""
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) and (np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= self.shape[0]):
            raise SystemExit("selected rows must be sorted, unique and in range")
        b0 = 0
        while b0 < len(rows):
            r0 = int(rows[b0])
            hi = int(np.searchsorted(rows, r0 + block_rows, side="left"))
            sel = rows[b0:hi]
            r1 = int(sel[-1]) + 1
            nnz_all, ix, dx = self.block(r0, r1)
            m_row = np.zeros(r1 - r0, dtype=bool)
            m_row[sel - r0] = True
            m_ent = np.repeat(m_row, nnz_all)
            yield sel, nnz_all[m_row], ix[m_ent], dx[m_ent]
            b0 = hi


class CSRWriter:
    """Append-only writer of one h5ad csr_matrix group. Rows arrive in order; close() writes indptr
    and the encoding attrs. The index dtype must be decided up front (index_dtype of the final
    nnz)."""

    def __init__(self, f, key, n_cols, data_dtype, idx_dtype, compression):
        parent, _, _ = key.rpartition("/")
        if parent and parent not in f:
            raise SystemExit(f"create the parent group {parent!r} first")
        self.g = f.create_group(key)
        kw = comp_kwargs(compression)
        self.data = self.g.create_dataset("data", shape=(0,), maxshape=(None,), dtype=data_dtype,
                                          chunks=(CHUNK_ENTRIES,), **kw)
        self.indices = self.g.create_dataset("indices", shape=(0,), maxshape=(None,),
                                             dtype=idx_dtype, chunks=(CHUNK_ENTRIES,), **kw)
        self.kw = kw
        self.idx_dtype = np.dtype(idx_dtype)
        self.n_cols = int(n_cols)
        self.row_nnz = []
        self.n = 0

    def append(self, nnz_per_row, indices, data):
        k = len(data)
        if len(indices) != k or int(np.sum(nnz_per_row)) != k:
            raise SystemExit(f"{self.g.name}: block lengths disagree")
        if k:
            if indices.min() < 0 or indices.max() >= self.n_cols:
                raise SystemExit(f"{self.g.name}: column index out of range")
            self.data.resize((self.n + k,))
            self.indices.resize((self.n + k,))
            self.data[self.n:self.n + k] = data.astype(self.data.dtype, copy=False)
            self.indices[self.n:self.n + k] = indices.astype(self.idx_dtype, copy=False)
            self.n += k
        self.row_nnz.append(np.asarray(nnz_per_row, dtype=np.int64))

    def close(self, n_rows):
        nnz = np.concatenate(self.row_nnz) if self.row_nnz else np.zeros(0, np.int64)
        if len(nnz) != n_rows:
            raise SystemExit(f"{self.g.name}: {len(nnz)} rows written, expected {n_rows}")
        indptr = np.zeros(n_rows + 1, dtype=np.int64)
        np.cumsum(nnz, out=indptr[1:])
        if indptr[-1] != self.n:
            raise SystemExit(f"{self.g.name}: indptr[-1] != entries written")
        if self.idx_dtype == np.int32 and indptr[-1] > I32MAX:
            raise SystemExit(f"{self.g.name}: int32 index dtype chosen for nnz > 2^31 - 1")
        self.g.create_dataset("indptr", data=indptr.astype(self.idx_dtype), **self.kw)
        self.g.attrs["encoding-type"] = "csr_matrix"
        self.g.attrs["encoding-version"] = "0.1.0"
        self.g.attrs["shape"] = np.array([n_rows, self.n_cols], dtype=np.int64)
        return indptr


def create_layers_group(f):
    g = f.create_group("layers")
    g.attrs["encoding-type"] = "dict"
    g.attrs["encoding-version"] = "0.1.0"
    return g


def categoricals(df):
    """Object (string) columns with repeated values -> category, unique ones stay strings: what
    AnnData.write_h5ad does on write (AnnData.strings_to_categoricals)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].astype(str)
            df[c] = pd.Categorical(s) if s.nunique() < len(s) else s
    return df


def write_meta(f, obs, var, uns, compression):
    """Everything except X and layers, via anndata's write_elem; root attrs as anndata writes
    them."""
    kw = {"dataset_kwargs": comp_kwargs(compression)}
    write_elem(f, "obs", categoricals(obs), **kw)
    write_elem(f, "var", categoricals(var), **kw)
    write_elem(f, "uns", uns, **kw)
    for k in ("obsm", "varm", "obsp", "varp"):
        write_elem(f, k, {})
    f.attrs["encoding-type"] = "anndata"
    f.attrs["encoding-version"] = "0.1.0"


def plain(df):
    return df.apply(lambda s: s.astype(str) if isinstance(s.dtype, pd.CategoricalDtype) else s)


def same_values(a, b):
    """Value equality of two 1-D arrays; floats compared bitwise (same dtype required)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        if a.dtype != b.dtype:
            return False
        u = np.dtype(f"u{a.dtype.itemsize}")
        return np.array_equal(a.view(u), b.view(u))
    return np.array_equal(a, b)
