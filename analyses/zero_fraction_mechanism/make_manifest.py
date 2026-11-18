"""The manifest of the per-gene extraction, one row per decoded fit.

The manifest is the input of extract_per_gene.py and extract_values.py. It reads the
reconstruction tables of scoring/reconstruction/build_tables.py and lists, for every fit of the
seven methods the extraction covers (gpAE-NB, gpAE-CRPS, NB-VAE, CRPS, scVI-NB, scVI-ZINB,
MSE-AE), its decode folder and the scorer's per-gene W1, and the same for the CP10K-renormalised
twin of every CRPS-class fit (variant 'renorm'). Folders follow the layout of
scoring/reconstruction/: <decode-dir>/<tag>/ and <scores-dir>/<tag>/wasserstein_per_gene.npy.

Output columns: dataset, method, seed, variant, tag, decode_dir, score_npy, cells_sha256,
genes_sha256 (renormalised fits carry the hashes of their dataset).

Example:
    python -m analyses.zero_fraction_mechanism.make_manifest --tables recon/tables \\
        --decode-dir recon/decode --scores-dir recon/scores --out manifest.tsv
"""
import argparse
import os

import pandas as pd

METHODS = ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "scVI-NB", "scVI-ZINB", "MSE-AE"]
COLUMNS = ["dataset", "method", "seed", "variant", "tag", "decode_dir", "score_npy",
           "cells_sha256", "genes_sha256"]


def manifest(fits, renorm, decode_dir, scores_dir, datasets=None):
    """The manifest rows (see the module docstring) from the two per-fit tables.

    fits: reconstruction_by_fit.tsv; renorm: crps_renorm_by_fit.tsv (the CP10K twins).
    """
    fits = fits[fits.method.isin(METHODS)]
    if datasets:
        fits = fits[fits.dataset.isin(datasets)]
    hashes = fits.groupby("dataset")[["cells_sha256", "genes_sha256"]].agg(set)
    assert (hashes.map(len) == 1).all().all(), "a dataset was decoded on different cells or genes"
    rows = []

    def row(r, variant, cells, genes):
        rows.append(dict(dataset=r.dataset, method=r.method, seed=int(r.seed), variant=variant,
                         tag=r.tag, decode_dir=os.path.join(decode_dir, r.tag),
                         score_npy=os.path.join(scores_dir, r.tag, "wasserstein_per_gene.npy"),
                         cells_sha256=cells, genes_sha256=genes))

    for r in fits.itertuples(index=False):
        row(r, "raw", r.cells_sha256, r.genes_sha256)
    for r in renorm[renorm.dataset.isin(fits.dataset.unique())].itertuples(index=False):
        h = hashes.loc[r.dataset]
        row(r, "renorm", next(iter(h.cells_sha256)), next(iter(h.genes_sha256)))
    return pd.DataFrame(rows, columns=COLUMNS).sort_values(["dataset", "seed", "method", "variant"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", required=True,
                    help="folder with reconstruction_by_fit.tsv and crps_renorm_by_fit.tsv")
    ap.add_argument("--decode-dir", required=True, help="folder of the decode folders (<tag>/)")
    ap.add_argument("--scores-dir", required=True, help="folder of the score folders (<tag>/)")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="only these datasets (default: all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fits = pd.read_csv(os.path.join(a.tables, "reconstruction_by_fit.tsv"), sep="\t")
    renorm = pd.read_csv(os.path.join(a.tables, "crps_renorm_by_fit.tsv"), sep="\t")
    m = manifest(fits, renorm, a.decode_dir, a.scores_dir, a.datasets)
    m.to_csv(a.out, sep="\t", index=False)
    print(f"{len(m)} fits -> {a.out}")


if __name__ == "__main__":
    main()
