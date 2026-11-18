"""UMAP coordinates of the Santinha latent spaces (Fig. 3d, Santinha half of Extended Data Fig. 3a).

One UMAP per latent space, fitted directly on the 50-dimensional latent `.X` of every cell
(guide-labelled cells and controls; no PCA, no scanpy neighbour graph), with these settings:

    umap.UMAP(n_neighbors=15, metric="cosine", spread=1.5, min_dist=0.3, random_state=42)

Scope `joint` fits all cells of the latent (38,941 for Santinha), the UMAP of the figures. A
cell-type scope (for example `Interneurons`) fits that cell type's cells, its controls included.

Inputs:  the latent .h5ad files of the four seed-42 models, one `--latent <model>=<path>` each.
         Their obs must hold the cell-type column (`cell_types_broad`) for a cell-type scope.
Outputs: <out-dir>/umap_<model>_<scope>.tsv.gz (cell_id, umap1, umap2; five decimals) and
         <out-dir>/RUN_INFO.tsv (versions, settings and time per fit; rows of an earlier run in
         the same folder are kept unless the same model and scope are fitted again).

Example:
    python -m analyses.santinha_example.compute_umaps --latent crps_unw=crps_unw.h5ad \\
        --latent crps_gpae=crps_gpae.h5ad --latent nb_unw=nb_unw.h5ad \\
        --latent nb_gpae=nb_gpae.h5ad --out-dir umap_coords
"""
import argparse
import os
import time

UMAP_KW = dict(n_neighbors=15, metric="cosine", spread=1.5, min_dist=0.3, random_state=42)
CELL_TYPE_COLUMN = "cell_types_broad"


def parse_latents(items):
    """['model=path', ...] -> {model: path}, in the order given."""
    out = {}
    for it in items:
        model, sep, path = it.partition("=")
        if not sep or not model or not path:
            raise SystemExit(f"--latent expects <model>=<path>, got {it!r}")
        out[model] = path
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--latent", action="append", required=True, metavar="MODEL=PATH",
                    help="a latent .h5ad and the model name of the output files (repeat)")
    ap.add_argument("--scopes", default="joint",
                    help="comma-separated: 'joint' and/or cell types (values of cell_types_broad)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    import numpy as np
    import pandas as pd
    import anndata as ad
    import umap
    os.makedirs(a.out_dir, exist_ok=True)
    info = []
    for m, path in parse_latents(a.latent).items():
        A = ad.read_h5ad(path)
        Z = np.asarray(A.X, dtype=np.float32)
        scopes = a.scopes.split(",")
        ct = A.obs[CELL_TYPE_COLUMN].astype(str).values if scopes != ["joint"] else None
        for scope in scopes:
            idx = np.arange(len(Z)) if scope == "joint" else np.where(ct == scope)[0]
            t0 = time.time()
            emb = umap.UMAP(**UMAP_KW).fit_transform(Z[idx])
            dt = time.time() - t0
            df = pd.DataFrame({"cell_id": A.obs_names[idx], "umap1": emb[:, 0], "umap2": emb[:, 1]})
            f = os.path.join(a.out_dir, f"umap_{m}_{scope}.tsv.gz")
            df.to_csv(f, sep="\t", index=False, float_format="%.5f")
            info.append(dict(model=m, scope=scope, n_cells=len(idx), seconds=round(dt, 1),
                             umap_learn=umap.__version__, settings=str(UMAP_KW),
                             file=os.path.basename(f)))
            print(f"[umap] {m} {scope}: {len(idx)} cells, {dt:.0f} s -> {f}", flush=True)
    ri = os.path.join(a.out_dir, "RUN_INFO.tsv")
    new = pd.DataFrame(info)
    if os.path.exists(ri):
        old = pd.read_csv(ri, sep="\t")
        old = old[~old.set_index(["model", "scope"]).index.isin(
            new.set_index(["model", "scope"]).index)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(ri, sep="\t", index=False)


if __name__ == "__main__":
    main()
