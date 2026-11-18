"""Quantiles, per-gene W1 and per-cell values of further Santinha seed-42 reconstructions (the
scVI-NB and scVI-ZINB fits of Fig. 6a and 6b).

The light counterpart of extract_genes.py, for fits that need no NB goodness of fit. For each
--fit it checks the decode (cells, genes, file hashes), recomputes the per-gene W1 against the
scorer's saved array, and writes
  w1_<fit>.npy, w1_check.tsv   the scorer's per-gene W1 (float32) and the check
  quantiles_orig.npy, quantiles_<fit>.npy
                               101 quantiles (levels 0, 0.01, ..., 1) per gene
  gene_stats.tsv               per gene: mean, variance and detection of the original
  values_selected.npz          per-cell values (original and every fit) of the genes of --genes
All fits must share one original (the same cells and values). Output in --out (refuses to
overwrite), with MANIFEST.json and COMPLETE.

Example:
    python -m analyses.santinha_gene_recon.extract_quantiles --out extract_scvi/ \\
        --genes analyses/santinha_gene_recon/candidate_genes.txt \\
        --fit scVI-NB=recon/decode/santinha__scvi_nb__s42@recon/scores/santinha__scvi_nb__s42 \\
              scVI-ZINB=recon/decode/santinha__scvi_zinb__s42@recon/scores/santinha__scvi_zinb__s42
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.santinha_gene_recon.extract_genes import QLEVELS, dense, log, parse_fits, sha


def main(a):
    t0 = time.time()
    fits = parse_fits(a.fit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    import anndata as ad
    from scoring.evaluate import compute_1d_wasserstein_per_gene
    man = dict(started=time.ctime(), python=sys.version.split()[0], inputs={})
    cells = genes = None
    X = {}
    for k, (d, _) in fits.items():
        c = json.loads((d / "COMPLETE.json").read_text())
        if a.expect_cells:
            assert sha(d / "cells.tsv") == a.expect_cells, k
            assert sha(d / "genes.tsv") == a.expect_genes, k
        cl = [line.rstrip("\n") for line in open(d / "cells.tsv")]
        gl = [line.rstrip("\n") for line in open(d / "genes.tsv")]
        if cells is None:
            cells, genes = cl, gl
        assert cl == cells and gl == genes, k
        rsha = sha(d / "reconstructed.h5ad")
        assert rsha == c["reconstruction_sha256"], (k, "reconstruction sha")
        osha = sha(d / "original.h5ad")
        assert osha == c["original_sha256"], (k, "original sha")
        o = ad.read_h5ad(d / "original.h5ad")
        r = ad.read_h5ad(d / "reconstructed.h5ad")
        assert list(o.obs_names) == cells and list(r.obs_names) == cells
        assert list(o.var_names) == genes and list(r.var_names) == genes
        xo = dense(o.X)
        if "orig" in X:
            assert np.array_equal(xo, X["orig"]), "the originals of the fits differ"
        X["orig"] = xo
        X[k] = dense(r.X)
        man["inputs"][k] = dict(decode=str(d), sha256=rsha, original_sha256=osha,
                                readout=c.get("readout"),
                                checkpoint=c.get("run", {}).get("checkpoint"))
        log(f"loaded {k} {X[k].shape}")
    xo = X["orig"]
    rows = []
    for k, (_, sco) in fits.items():
        w_saved = np.load(sco / "wasserstein_per_gene.npy")
        w_new = np.asarray(compute_1d_wasserstein_per_gene(xo, X[k]), dtype=np.float64)
        dmax = float(np.max(np.abs(w_new - w_saved)))
        rows.append(dict(method=k, w1_mean_saved=float(w_saved.mean()),
                         w1_mean_recomputed=float(w_new.mean()),
                         max_abs_diff=dmax))
        assert dmax < 1e-5, (k, dmax)
        np.save(out / f"w1_{k}.npy", w_saved.astype(np.float32))
    pd.DataFrame(rows).to_csv(out / "w1_check.tsv", sep="\t", index=False)
    gs = pd.DataFrame(dict(gene=genes, mean_lognorm=xo.mean(0), var_lognorm=xo.var(0),
                           detect_frac=(xo > 0).mean(0)))
    gs.to_csv(out / "gene_stats.tsv", sep="\t", index=False)
    np.save(out / "quantiles_orig.npy", np.quantile(xo, QLEVELS, axis=0).astype(np.float32))
    for k in fits:
        np.save(out / f"quantiles_{k}.npy", np.quantile(X[k], QLEVELS, axis=0).astype(np.float32))
    cand = [line.strip() for line in open(a.genes) if line.strip()]
    sel = [g for g in cand if g in genes]
    gidx = np.array([genes.index(g) for g in sel])
    payload = dict(genes=np.array(sel), cells=np.array(cells), orig=xo[:, gidx])
    for k in fits:
        payload[f"x__{k}"] = X[k][:, gidx]
    np.savez_compressed(out / "values_selected.npz", **payload)
    man["elapsed_s"] = time.time() - t0
    man["finished"] = time.ctime()
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=2, default=str))
    (out / "COMPLETE").write_text("ok\n")
    log(f"done in {man['elapsed_s']:.0f} s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fit", nargs="+", required=True,
                    help="NAME=DECODE_DIR@SCORE_DIR, one per fit")
    ap.add_argument("--genes", required=True, help="candidate genes, one per line")
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--expect-cells", default=None,
                    help="sha256 of every decode's cells.tsv (optional check)")
    ap.add_argument("--expect-genes", default=None,
                    help="sha256 of every decode's genes.tsv (optional check)")
    main(ap.parse_args())
