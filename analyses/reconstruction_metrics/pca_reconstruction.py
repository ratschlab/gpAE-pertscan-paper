#!/usr/bin/env python
"""PCA reconstruction of the reconstruction benchmark's uniform 10,000 cells (the PCA rows of
Fig. 6c and Fig. 6b), written as a decode folder for the reconstruction scorer
(scoring/reconstruction/).

PCA is the fixed reference fit of Fig. 4 (baselines/pca/), reused, not refitted: 50 PCs of
X = log1p(CP10K), all genes, all cells of the scored cohort, no gene scaling (sklearn
PCA(n_components=50, random_state=42), randomised solver). With Z the saved latent rows of the
10,000 cells of --src (a decode folder of any fit of the dataset), X_hat = Z @ components_ + mean_
(inverse_transform) is written twice, as deterministic point estimates like MSE-AE (no predictive
draw, no renormalisation):
  <dataset>__pca__fixed42          clipped at 0, as expression is not negative (the paper's row)
  <dataset>__pca_noclip__fixed42   unclipped

Before writing, the script checks the source files against their COMPLETE.json, the latent's
sha256 against pca_report.json and --expect-latent-sha256, the gene order, that components_ are
orthonormal and not whitened, and that the saved latent rows equal (X - mean_) @ components_.T
recomputed from the source cells (rtol = atol = 1e-3). Each new decode folder holds a link to the
source original.h5ad, reconstructed.h5ad (float32), cells.tsv, genes.tsv and COMPLETE.json; the
script refuses to overwrite. --pca-dir holds pca_model.pkl, latent_embeddings.h5ad, genes.json and
pca_report.json.

Example:
    python -m analyses.reconstruction_metrics.pca_reconstruction \\
        --src recon/decode/santinha__gpae_nb__s42 --pca-dir pca/santinha_pca_fixed42 \\
        --out-root recon --dataset santinha --expect-latent-sha256 <sha256>
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

VARIANTS = {
    "pca": dict(method="PCA", clip=True,
                readout="PCA projection on the 50 PCs of the Fig 4 fixed-reference fit "
                        "(inverse_transform of the saved latent), clipped at 0 "
                        "(run_pca_baseline.py rule); deterministic point estimate, "
                        "not renormalised"),
    "pca_noclip": dict(method="PCA (unclipped)", clip=False,
                       readout="PCA projection on the 50 PCs of the Fig 4 fixed-reference fit "
                               "(inverse_transform of the saved latent), NOT clipped (negative "
                               "values kept); deterministic point estimate, not renormalised"),
}


def sha(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stats(v):
    v = np.asarray(v, dtype=np.float64)
    return dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True,
                    help="source decode folder (original.h5ad, cells.tsv, genes.tsv, "
                         "COMPLETE.json)")
    ap.add_argument("--pca-dir", required=True,
                    help="fit folder (pca_model.pkl, latent_embeddings.h5ad, genes.json, "
                         "pca_report.json)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--dataset", required=True, help="tag prefix and run.dataset (the dataset key)")
    ap.add_argument("--expect-latent-sha256", required=True)
    a = ap.parse_args()
    t0 = time.time()
    import anndata as ad
    import joblib
    import sklearn

    src = os.path.abspath(a.src)
    pdir = os.path.abspath(a.pca_dir)
    root = os.path.abspath(a.out_root)
    dsts = {v: os.path.join(root, "decode", f"{a.dataset}__{v}__fixed42") for v in VARIANTS}
    for d in dsts.values():
        if os.path.exists(d):
            sys.exit(f"FATAL: {d} exists (refusing to overwrite)")

    # ------------------------------------------------------------ source decode (original cells)
    meta = json.load(open(os.path.join(src, "COMPLETE.json")))
    assert meta.get("status") == "COMPLETE", meta.get("status")
    orig_path = os.path.join(src, "original.h5ad")
    osha = sha(orig_path)
    assert osha == meta["original_sha256"], "source original sha256"
    assert sha(os.path.join(src, "cells.tsv")) == meta["cells_sha256"], "cells.tsv sha256"
    assert sha(os.path.join(src, "genes.tsv")) == meta["genes_sha256"], "genes.tsv sha256"
    cells = [line.rstrip("\n") for line in open(os.path.join(src, "cells.tsv"))]
    genes = [line.rstrip("\n") for line in open(os.path.join(src, "genes.tsv"))]
    O = ad.read_h5ad(orig_path)
    assert list(O.obs_names) == cells and list(O.var_names) == genes, \
        "original obs/var != cells/genes.tsv"
    X = O.X.toarray() if hasattr(O.X, "toarray") else np.asarray(O.X)
    X = np.asarray(X, dtype=np.float64)
    assert np.isfinite(X).all()
    print(f"[pca] source {src}: {X.shape}", flush=True)

    # ------------------------------------------------------------ the Fig 4 PCA fit
    rep = json.load(open(os.path.join(pdir, "pca_report.json")))
    lat_path = os.path.join(pdir, "latent_embeddings.h5ad")
    lsha = sha(lat_path)
    assert lsha == rep["latent_sha256"] == a.expect_latent_sha256, \
        (lsha, rep["latent_sha256"], a.expect_latent_sha256)
    pgenes = json.load(open(os.path.join(pdir, "genes.json")))
    assert pgenes == genes, "PCA genes.json != decode genes (order)"
    model_path = os.path.join(pdir, "pca_model.pkl")
    pca = joblib.load(model_path)
    C = np.asarray(pca.components_, dtype=np.float64)
    mu = np.asarray(pca.mean_, dtype=np.float64)
    assert C.shape == (50, len(genes)) and mu.shape == (len(genes),), (C.shape, mu.shape)
    assert not bool(getattr(pca, "whiten", False)), "whitened PCA"
    orth = float(np.abs(C @ C.T - np.eye(C.shape[0])).max())
    assert orth < 1e-4, orth
    L = ad.read_h5ad(lat_path)
    assert L.n_obs == rep["fit_cells"] and L.n_vars == 50
    idx = L.obs_names.get_indexer(cells)
    assert (idx >= 0).all(), f"{int((idx < 0).sum())} of the cells are missing from the PCA latent"
    Z = np.asarray(L.X[idx], dtype=np.float64)
    del L
    Zc = (X - mu) @ C.T
    dz = np.abs(Zc - Z)
    dz_max = float(dz.max())
    row_norm = np.maximum(np.linalg.norm(Z, axis=1), 1e-12)
    dz_rel = float((np.linalg.norm(Zc - Z, axis=1) / row_norm).max())
    assert np.allclose(Zc, Z, rtol=1e-3, atol=1e-3), \
        f"latent replay failed: max |dZ| = {dz_max:.3g}"
    print(f"[pca] latent replay OK: max |dZ| = {dz_max:.3g}, max relative row error {dz_rel:.3g}",
          flush=True)

    # ------------------------------------------------------------ reconstruction
    Xhat = Z @ C + mu
    assert np.isfinite(Xhat).all()
    neg = Xhat < 0
    orig_zero = X == 0
    diag = dict(
        frac_entries_negative_before_clip=float(neg.mean()),
        min_value_before_clip=float(Xhat.min()), max_value=float(Xhat.max()),
        frac_entries_zero_original=float(orig_zero.mean()),
        frac_of_original_zeros_reconstructed_negative=float(neg[orig_zero].mean()),
        frac_of_original_nonzeros_reconstructed_negative=float(neg[~orig_zero].mean()),
        original_sum_expm1=stats(np.expm1(X).sum(1)),
        recon_clipped_sum_expm1=stats(np.expm1(np.clip(Xhat, 0, None)).sum(1)),
        explained_variance_ratio_sum_fit=float(np.sum(pca.explained_variance_ratio_)),
        frac_variance_of_10k_captured=float(1.0 - ((X - Xhat) ** 2).sum()
                                            / ((X - X.mean(0)) ** 2).sum()),
    )
    print("[pca] " + json.dumps(diag), flush=True)
    prov = dict(pca_dir=pdir, pca_model_sha256=sha(model_path), latent_sha256=lsha, pca_report=rep,
                sklearn_fit=rep.get("sklearn"), sklearn_load=sklearn.__version__,
                n_components=int(C.shape[0]), components_orthonormality_max_err=orth,
                latent_replay_max_abs_error=dz_max, latent_replay_max_rel_row_error=dz_rel,
                source_decode=src, source_original_sha256=osha, diagnostics=diag)
    src_run = meta.get("run", {})
    for v, spec in VARIANTS.items():
        dst = dsts[v]
        Y = (np.clip(Xhat, 0.0, None) if spec["clip"] else Xhat).astype(np.float32)
        assert np.isfinite(Y).all() and Y.shape == X.shape
        os.makedirs(dst)
        os.symlink(orig_path, os.path.join(dst, "original.h5ad"))
        R = ad.AnnData(X=Y, obs=O.obs.copy(), var=O.var.copy())
        R.write_h5ad(os.path.join(dst, "reconstructed.h5ad"))
        for f in ("cells.tsv", "genes.tsv"):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        run = dict(dataset=src_run.get("dataset", a.dataset), method=spec["method"],
                   method_key=f"{v}_fixed42", seed=42, cls="C",
                   replicate_type="fixed_reference_not_training_seed", role="pca_reconstruction",
                   data=src_run.get("data"),
                   data_md5=src_run.get("data_md5", meta.get("input_md5")),
                   name=f"{a.dataset}__{v}__fixed42")
        m2 = dict(
            run=run, device="cpu", gpu=None, input_md5=meta.get("input_md5"),
            n_full_cells=meta.get("n_full_cells"), n_cells=int(Y.shape[0]), n_genes=int(Y.shape[1]),
            selection_seed=meta.get("selection_seed"), sample_design=meta.get("sample_design"),
            scope=meta["scope"], readout=spec["readout"], original_sha256=osha,
            reconstruction_sha256=sha(os.path.join(dst, "reconstructed.h5ad")),
            cells_sha256=meta["cells_sha256"], genes_sha256=meta["genes_sha256"],
            pca=dict(prov, clipped=spec["clip"]), elapsed_seconds=time.time() - t0,
            status="COMPLETE")
        json.dump(m2, open(os.path.join(dst, "COMPLETE.json"), "w"), indent=2, default=str)
        print(f"[pca] wrote {dst}", flush=True)
    print(f"[pca] done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
