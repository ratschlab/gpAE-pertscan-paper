"""Extract one cell type's non-targeting control cells, with raw counts, into a small h5ad: the
cell pool of the semi-synthetic screens.

The screens plant effects by binomial thinning, which needs raw integer UMI counts. So this pulls
``layers['counts']``, not ``.X``, and writes it as ``.X`` of the output. Normalisation happens
later, inside pertscan, so that preprocessing sits between the planted effect and the method under
test.

In the per-cell-type files the control cells are scattered through the row axis, and
fancy-indexing a backed CSR matrix of this size is very slow. So this walks the matrix in row
blocks (each block's ``data`` and ``indices`` span is contiguous in the file) and keeps the control
rows of each.

It also writes the real per-perturbation size distribution of the cell type, from which the screens
draw the sizes of their "realistic" null perturbations.

Inputs: the Shi per-cell-type h5ad of TH Prkcd Grin2c Glut with ``layers['counts']``.
Outputs: ``--out`` (the pool, 23,679 cells x 11,727 genes for the paper),
``<out>_real_pert_sizes.tsv`` and ``<out>_meta.json``.

    python -m analyses.semisynthetic_benchmark.extract_cell_pool \\
        --h5ad 151_TH_Prkcd_Grin2c_Glut_with_counts.h5ad --out pool/TH_Non_target_counts.h5ad \\
        --perturbation-column gene_target --control Non_target --cell-type-column predicted_group \\
        --counts-layer counts --block-rows 20000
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
import scipy.sparse as sp

#: gene-order fingerprint of the 11,727-gene axis of the Shi data. Every per-cell-type file shares
#: it; a mismatch means the gene order drifted, which would make the screens incomparable with the
#: real analysis, so it is a hard stop rather than a warning.
EXPECTED_VAR_MD5 = "f4e25b9ed5bc9d1f52a6db73bb253fb7"

KEEP_OBS = ["predicted_group", "gene_target", "batch", "sample_label", "source", "sex",
            "num_rna_umi", "num_genes", "predicted_cluster", "predicted_supertype"]


def log(m):
    print(f"[extract] {m}", flush=True)


def read_obs_column(f, col):
    """Read one obs column out of an h5ad, categorical or plain, without anndata."""
    g = f["obs"][col]
    if isinstance(g, h5py.Group):                      # categorical
        cats = np.asarray([c.decode() if isinstance(c, bytes) else str(c)
                           for c in g["categories"][:]])
        return cats[g["codes"][:]]
    arr = g[:]
    if arr.dtype.kind in "SO":
        return np.asarray([a.decode() if isinstance(a, bytes) else str(a) for a in arr])
    return arr


def stream_rows(f, key, rows, n_genes, block, dtype=np.int32):
    """Gather the given (scattered, sorted) rows of a CSR dataset, block by block."""
    grp = f[key]
    indptr = grp["indptr"][:]
    n_cells = indptr.size - 1
    want = np.zeros(n_cells, dtype=bool)
    want[rows] = True

    pieces, done, t0 = [], 0, time.time()
    for lo in range(0, n_cells, block):
        hi = min(lo + block, n_cells)
        sel = np.flatnonzero(want[lo:hi])
        if sel.size == 0:
            continue
        s, e = int(indptr[lo]), int(indptr[hi])
        data = grp["data"][s:e]                        # one contiguous read per block
        indices = grp["indices"][s:e]
        local = indptr[lo:hi + 1] - s
        blk = sp.csr_matrix((data, indices, local), shape=(hi - lo, n_genes))
        pieces.append(blk[sel].astype(dtype))
        done += sel.size
        if len(pieces) % 20 == 0:
            log(f"  {done:,}/{rows.size:,} cells  ({time.time() - t0:.0f}s)")
    out = sp.vstack(pieces, format="csr") if pieces else sp.csr_matrix((0, n_genes))
    log(f"  gathered {out.shape[0]:,} cells, {out.nnz:,} nnz in {time.time() - t0:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True, help="output h5ad path")
    ap.add_argument("--perturbation-column", default="gene_target")
    ap.add_argument("--control", default="Non_target")
    ap.add_argument("--cell-type-column", default="predicted_group")
    ap.add_argument("--cell-type", default=None,
                    help="restrict first; omit when the file already holds one cell type")
    ap.add_argument("--counts-layer", default="counts")
    ap.add_argument("--block-rows", type=int, default=20000)
    ap.add_argument("--expect-var-md5", default=EXPECTED_VAR_MD5,
                    help="'' to skip the gene-order check")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with h5py.File(a.h5ad, "r") as f:
        var_names = np.asarray([v.decode() if isinstance(v, bytes) else str(v)
                                for v in f["var/_index"][:]])
        md5 = hashlib.md5("\n".join(var_names).encode()).hexdigest()
        log(f"{len(var_names):,} genes, var_names md5 {md5}")
        if a.expect_var_md5 and md5 != a.expect_var_md5:
            raise SystemExit(f"gene-order mismatch: expected {a.expect_var_md5}, got {md5}. "
                             f"Results would not be comparable with the real analysis.")
        if f"layers/{a.counts_layer}" not in f:
            raise SystemExit(f"{a.h5ad} has no layers/{a.counts_layer}; binomial thinning "
                             f"needs raw counts")

        pert = read_obs_column(f, a.perturbation_column)
        ct = read_obs_column(f, a.cell_type_column)
        n_cells = pert.size
        in_ct = np.ones(n_cells, bool) if a.cell_type is None else (ct == a.cell_type)
        log(f"{n_cells:,} cells; {in_ct.sum():,} in scope")

        # the real perturbation-size distribution, for the "realistic null" sampler
        vc = pd.Series(pert[in_ct]).value_counts()
        sizes = vc.drop(index=a.control, errors="ignore").rename_axis("perturbation")
        sizes = sizes.rename("n_cells").reset_index()

        rows = np.flatnonzero(in_ct & (pert == a.control))
        if rows.size == 0:
            raise SystemExit(f"no cells with {a.perturbation_column} == {a.control!r}")
        log(f"{rows.size:,} {a.control} cells -> streaming layers/{a.counts_layer}")
        X = stream_rows(f, f"layers/{a.counts_layer}", rows, len(var_names), a.block_rows)

        obs = pd.DataFrame(
            {c: read_obs_column(f, c)[rows] for c in KEEP_OBS if c in f["obs"]},
            index=pd.Index([s.decode() if isinstance(s, bytes) else str(s)
                            for s in f["obs/_index"][rows]], name=None))

    if X.data.size and not np.array_equal(X.data, np.round(X.data)):
        raise SystemExit("counts layer is not integral -- this is not raw UMI data")

    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=pd.Index(var_names)))
    adata.write_h5ad(a.out, compression="gzip")

    size_path = os.path.splitext(a.out)[0] + "_real_pert_sizes.tsv"
    sizes.to_csv(size_path, sep="\t", index=False)
    meta = dict(source_h5ad=os.path.abspath(a.h5ad), var_names_md5=md5,
                n_genes=int(len(var_names)), n_control_cells=int(X.shape[0]),
                control_label=a.control, cell_type=a.cell_type,
                counts_layer=a.counts_layer, nnz=int(X.nnz),
                nnz_per_cell=float(X.nnz / X.shape[0]),
                total_counts=int(X.sum()),
                median_library=float(np.median(np.asarray(X.sum(axis=1)).ravel())),
                n_real_perturbations=int(len(sizes)),
                real_size_median=float(sizes.n_cells.median()),
                real_size_min=int(sizes.n_cells.min()),
                real_size_max=int(sizes.n_cells.max()))
    with open(os.path.splitext(a.out)[0] + "_meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    log(f"wrote {a.out}  ({X.shape[0]:,} x {X.shape[1]:,}), {size_path}")
    log(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
