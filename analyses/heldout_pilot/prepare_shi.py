"""One data object per Shi cell type for the held-out pilot screens (cluster).

Writes the cell type's cells of the Shi label input (shi_label_input.h5ad of data_prep/shi/) with X
as stored (log1p CP10K, float32 CSR), no counts layer and the obs columns the pilot steps need, so
that each later job reads a 10-16 GB file. Only h5py reads the label input: anndata's backed mode
would load its counts layer (about 50 GB) into memory. Checks the cell number of every pair of the
master table (pertscan_vs_etest) and X of 200 random cells against the source. Writes <out> and
<out>.json (counts, checks and the md5 of <out>); refuses to overwrite.

    python -m analyses.heldout_pilot.prepare_shi --h5ad shi_label_input.h5ad \\
        --master <deposit root>/analyses/pertscan_vs_etest/master/master_shi.tsv \\
        --cell-type "005 L4-5 IT CTX Glut" --out shi_005.h5ad
"""
import argparse
import hashlib
import json
import os
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

from analyses.heldout_pilot.pilot_common import PARTITIONS

COLS = ["predicted_group", "gene_target", "guide_call", "source", "batch", "sample_label"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the Shi label input")
    ap.add_argument("--master", required=True, help="master_shi.tsv of pertscan_vs_etest")
    ap.add_argument("--cell-type", required=True, choices=PARTITIONS)
    ap.add_argument("--out", required=True, help="the cell type's object (.h5ad)")
    args = ap.parse_args()
    src, master_f, ct, out = args.h5ad, args.master, args.cell_type, args.out
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    t0 = time.time()
    f = h5py.File(src, "r")
    obs = read_elem(f["obs"])[COLS].copy()
    var_names = read_elem(f["var"]).index.astype(str)
    g = f["X"]
    enc = g.attrs["encoding-type"]
    enc = enc.decode() if isinstance(enc, bytes) else enc
    assert enc == "csr_matrix", enc
    shape = tuple(int(v) for v in g.attrs["shape"])
    idx = np.sort(np.where(obs.predicted_group.astype(str).values == ct)[0])
    print(f"[load] {shape}; {ct}: {len(idx)} cells; {time.time() - t0:.0f}s", flush=True)
    ip = g["indptr"][:].astype(np.int64)

    def read_rows(rows, block=20000):
        """CSR rows `rows` (sorted) of X, read block by block of contiguous source rows."""
        parts = []
        for b0 in range(0, len(rows), block):
            r = rows[b0:b0 + block]
            s0, s1 = int(ip[r[0]]), int(ip[r[-1] + 1])
            blk = sparse.csr_matrix((g["data"][s0:s1], g["indices"][s0:s1], ip[r[0]:r[-1] + 2] - s0),
                                    shape=(int(r[-1] - r[0] + 1), shape[1]))
            parts.append(blk[r - r[0]])
        return sparse.vstack(parts, format="csr")

    X = read_rows(idx)
    assert X.dtype == np.float32, X.dtype
    X.sort_indices()
    print(f"[X] shape {X.shape} nnz {X.nnz} dtype {X.dtype} idx {X.indices.dtype}; {time.time() - t0:.0f}s",
          flush=True)
    o = obs.iloc[idx].copy()
    for c in COLS:
        o[c] = o[c].astype(str).astype("category")
    b = ad.AnnData(X=X, obs=o, var=pd.DataFrame(index=var_names))
    # checks: pair counts against the master table; rows of 200 random cells against the source
    m = pd.read_csv(master_f, sep="\t", low_memory=False)
    m = m[m.partition_label == ct]
    cnt = o.gene_target.astype(str).value_counts()
    bad = [(r.arm, r.n_cells, int(cnt.get(r.arm, 0))) for r in m.itertuples() if int(cnt.get(r.arm, 0)) != r.n_cells]
    assert not bad, bad[:5]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(idx), 200, replace=False))
    src_rows = sparse.vstack([sparse.csr_matrix((g["data"][ip[i]:ip[i + 1]], g["indices"][ip[i]:ip[i + 1]],
                                                  np.array([0, ip[i + 1] - ip[i]])), shape=(1, shape[1]))
                              for i in idx[pick]])
    d = abs(sparse.csr_matrix(src_rows, dtype=np.float32) - X[pick]).max()
    assert d == 0, d
    b.write_h5ad(out)
    h = hashlib.md5()
    with open(out, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    info = dict(cell_type=ct, n_cells=int(X.shape[0]), n_genes=int(X.shape[1]), nnz=int(X.nnz),
                x_sum=float(X.data.astype(np.float64).sum()),
                n_ctrl=int((o.gene_target.astype(str) == "Non_target").sum()), pairs_checked=len(m),
                md5=h.hexdigest(), seconds=round(time.time() - t0))
    json.dump(info, open(out + ".json", "w"), indent=2)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
