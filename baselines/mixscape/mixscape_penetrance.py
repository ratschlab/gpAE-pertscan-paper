#!/usr/bin/env python
"""Mixscape classes and per-pair penetrance of one data object, both without gpAE.

Two estimators per (partition, perturbation) pair, neither of which reads a latent or gpAE output:

(1) Mixscape (pertpy 0.10.0) per partition (cell type; Frangieh: condition) on the log-normalised
    X: sc.pp.pca(n_comps=50, svd_solver="arpack"), perturbation_signature(n_neighbors=20,
    n_dims=15) and mixscape(layer="X_pert", perturbation_type="KO", min_de_genes=--min-de-genes). A
    Gaussian mixture whose initialisation is not finite abstains (all cells not perturbed; counted
    in run_info.json). Per pair: n_ko, frac_ko (cells called KO / labelled cells), mean and max
    p_ko, and abstained (too few DE genes, so penetrance is not measurable).
(2) A cross-fitted projection score (PSM) on the same X: perturbed and control cells are split
    50/50 (seeded per pair); on one half the --psm-genes genes with the largest |Welch t| define a
    diagonal-LDA direction, on which the other half is scored and standardised by its own controls;
    then the halves swap. With m = mean(z_pert), the homogeneity index pi_mom = m^2 / (m^2 +
    max(var_p - var_c, 0)) is 1 when every labelled cell shifts by the same amount; it is reported
    with t_shift = m / se and f95 = (P(z_pert > q95_ctrl) - 0.05) / 0.95.

The per-cell classes are the input of mixscape_gene_tests.py; frac_ko and the homogeneity index
feed Fig. 5a and Extended Data Fig. 5b (analyses/penetrance/). Outputs in --out (which must not
exist): cells_<partition>.csv.gz (obs_name, ct, pert, ms_class_global, p_ko, psm_z, fold),
pairs.csv (one row per pair) and run_info.json.

Example (Replogle essential):
    python baselines/mixscape/mixscape_penetrance.py --dataset replogle_essential \\
        --h5ad replogle_essential_model_input.h5ad --ct-col cell_type --pert-col perturbation \\
        --ctrl control --out mixscape/replogle_essential --min-de-genes 5 --psm-genes 50
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

warnings.filterwarnings("ignore")

try:
    from anndata.io import read_elem
except Exception:  # anndata < 0.11
    from anndata.experimental import read_elem


def _safe(s):
    return str(s).replace("/", "-").replace(" ", "_")


def _patch_mixscape_abstain(counter):
    """Guard: a Gaussian mixture with a non-finite initialisation abstains (all cells NP)."""
    import numpy as _np
    import pertpy.tools._mixscape as _mx
    _Orig = _mx.MixscapeGaussianMixture

    class _SafeMixscapeGMM(_Orig):
        def fit(self, X, y=None):
            mi = None if self.means_init is None else _np.asarray(self.means_init, dtype=float)
            pi = (None if self.precisions_init is None
                  else _np.asarray(self.precisions_init, dtype=float))
            bad = ((mi is not None and not _np.all(_np.isfinite(mi))) or
                   (pi is not None and not _np.all(_np.isfinite(pi))))
            self._degenerate = bool(bad)
            if bad:
                counter["n"] += 1
                return self
            return super().fit(X, y)

        def predict_proba(self, X):
            if getattr(self, "_degenerate", False):
                n = _np.asarray(X).shape[0]
                p = _np.empty((n, 2), dtype=float)
                p[:, 0] = 1.0 - 1e-12
                p[:, 1] = 1e-12
                return p
            return super().predict_proba(X)

    _mx.MixscapeGaussianMixture = _SafeMixscapeGMM


def _pair_seed(ct, pert, base=20261030):
    h = hashlib.md5(f"{base}|{ct}|{pert}".encode()).hexdigest()
    return int(h[:8], 16)


def _mv(X):
    mu = X.mean(axis=0, dtype=np.float64)
    var = X.var(axis=0, ddof=1, dtype=np.float64)
    return mu, var


def psm_pair(Xp, Xc, seed, G=50, eps=1e-6):
    """Cross-fitted projection score. Returns z_p, z_c (out-of-fold, standardised by the test
    fold's controls), the fold labels and the number of genes used."""
    rng = np.random.default_rng(seed)
    n_p, n_c = Xp.shape[0], Xc.shape[0]
    fp = np.zeros(n_p, dtype=np.int8)
    fp[rng.permutation(n_p)[: n_p // 2]] = 1
    fc = np.zeros(n_c, dtype=np.int8)
    fc[rng.permutation(n_c)[: n_c // 2]] = 1
    z_p = np.full(n_p, np.nan)
    z_c = np.full(n_c, np.nan)
    for k in (0, 1):
        trp, tep = fp != k, fp == k
        trc, tec = fc != k, fc == k
        if trp.sum() < 3 or tep.sum() < 3 or trc.sum() < 3 or tec.sum() < 3:
            continue
        mp, vp = _mv(Xp[trp])
        mc, vc = _mv(Xc[trc])
        npt, nct = trp.sum(), trc.sum()
        se = np.sqrt(vp / npt + vc / nct)
        ok = (vp + vc) > eps
        t = np.where(ok, (mp - mc) / np.maximum(se, eps), 0.0)
        top = np.argsort(-np.abs(t))[:G]
        s2 = ((npt - 1) * vp[top] + (nct - 1) * vc[top]) / (npt + nct - 2)
        s2 = np.maximum(s2, 1e-3)
        v = (mp[top] - mc[top]) / s2
        sp_ = (Xp[tep][:, top] - mc[top]) @ v
        sc_ = (Xc[tec][:, top] - mc[top]) @ v
        m0, s0 = float(np.mean(sc_)), float(np.std(sc_, ddof=1))
        s0 = s0 if s0 > 0 else 1.0
        z_p[tep] = (sp_ - m0) / s0
        z_c[tec] = (sc_ - m0) / s0
    return z_p, z_c, fp, fc


def psm_summary(z_p, z_c):
    zp, zc = z_p[np.isfinite(z_p)], z_c[np.isfinite(z_c)]
    if zp.size < 6 or zc.size < 6:
        return {}
    m = float(zp.mean())
    vp, vc = float(zp.var(ddof=1)), float(zc.var(ddof=1))
    se = float(np.sqrt(vp / zp.size + vc / zc.size))
    excess = max(vp - vc, 0.0)
    pi_mom = m * m / (m * m + excess) if (m * m + excess) > 0 else np.nan
    q95 = float(np.quantile(zc, 0.95))
    f95 = (float(np.mean(zp > q95)) - 0.05) / 0.95
    return {"psm_m": m, "psm_var_p": vp, "psm_var_c": vc,
            "psm_t_shift": m / se if se > 0 else np.nan,
            "psm_pi_mom": pi_mom, "psm_f95": f95, "psm_n_p": int(zp.size), "psm_n_c": int(zc.size)}


def load(path, ct_col, pert_col):
    f = h5py.File(path, "r")
    obs = read_elem(f["obs"])
    var = read_elem(f["var"])
    t0 = time.time()
    X = read_elem(f["X"])
    f.close()
    if not sp.issparse(X):
        X = sp.csr_matrix(X)
    X = sp.csr_matrix(X)
    print(f"[load] X {X.shape} nnz {X.nnz:,} dtype {X.dtype} in {time.time()-t0:.0f}s", flush=True)
    return obs[[ct_col, pert_col]].astype(str), var.index.astype(str).values, X


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--ct-col", required=True)
    ap.add_argument("--pert-col", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cts", nargs="*")
    ap.add_argument("--min-de-genes", type=int, default=5)
    ap.add_argument("--psm-genes", type=int, default=50)
    ap.add_argument("--skip-mixscape", action="store_true")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    os.makedirs(a.out)
    import scanpy as sc
    import anndata as ad
    import pertpy as pt
    abstain = {"n": 0}
    _patch_mixscape_abstain(abstain)
    sc.settings.verbosity = 0

    obs, genes, X = load(a.h5ad, a.ct_col, a.pert_col)
    ct_all = obs[a.ct_col].values
    pt_all = obs[a.pert_col].values
    cts = a.cts if a.cts else sorted(pd.unique(ct_all))
    info = {"dataset": a.dataset, "h5ad": a.h5ad, "n_obs": int(obs.shape[0]),
            "n_var": int(len(genes)),
            "cts": list(cts), "min_de_genes": a.min_de_genes, "psm_genes": a.psm_genes,
            "pertpy": pt.__version__, "scanpy": sc.__version__, "anndata": ad.__version__,
            "x_sample_max": float(X.data[:1000000].max()) if X.nnz else None,
            "x_sample_frac_int": (float(np.mean(np.isclose(X.data[:100000],
                                                           np.round(X.data[:100000]))))
                                  if X.nnz else None),
            "per_ct": {}}
    print(json.dumps({k: info[k] for k in ("dataset", "n_obs", "n_var", "cts", "x_sample_max",
                                           "x_sample_frac_int")}),
          flush=True)
    pair_rows = []
    for ct in cts:
        t0 = time.time()
        rows = np.where(ct_all == ct)[0]
        perts = pt_all[rows]
        n_ctrl = int((perts == a.ctrl).sum())
        print(f"\n[{a.dataset}] CT={ct}: {rows.size} cells, {n_ctrl} controls, "
              f"{len(set(perts)) - 1} perturbations", flush=True)
        Xs = X[rows]
        Xd = Xs.toarray().astype(np.float32, copy=False)
        del Xs
        sub = ad.AnnData(X=Xd, obs=pd.DataFrame({a.pert_col: perts}, index=obs.index.values[rows]),
                         var=pd.DataFrame(index=genes))
        ms_class = np.array(["NA"] * rows.size, dtype=object)
        p_ko = np.full(rows.size, np.nan)
        t_ms = 0.0
        if not a.skip_mixscape:
            t1 = time.time()
            sc.pp.pca(sub, n_comps=50, svd_solver="arpack")
            ms = pt.tl.Mixscape()
            ms.perturbation_signature(sub, pert_key=a.pert_col, control=a.ctrl, n_neighbors=20,
                                      n_dims=15)
            ms.mixscape(sub, labels=a.pert_col, control=a.ctrl, layer="X_pert",
                        perturbation_type="KO", min_de_genes=a.min_de_genes)
            ms_class = sub.obs["mixscape_class_global"].astype(str).values
            p_ko = sub.obs["mixscape_class_p_ko"].values.astype(float)
            t_ms = time.time() - t1
            print(f"[{a.dataset}] CT={ct} mixscape done in {t_ms:.0f}s "
                  f"(abstain-guard hits so far {abstain['n']})", flush=True)
            del sub.layers["X_pert"]
        # PSM on the log-normalised X (not on the Mixscape signature)
        t2 = time.time()
        cmask = perts == a.ctrl
        Xc = Xd[cmask]
        psm_z = np.full(rows.size, np.nan)
        fold = np.full(rows.size, -1, dtype=np.int8)
        cz_acc = []
        plist = sorted(p for p in set(perts) if p != a.ctrl)
        for pert in plist:
            pm = perts == pert
            idx = np.where(pm)[0]
            r = {"dataset": a.dataset, "ct": ct, "pert": pert, "n_cells": int(idx.size),
                 "n_ctrl": n_ctrl}
            if not a.skip_mixscape:
                cl = ms_class[idx]
                pk = p_ko[idx]
                r.update({"n_ko": int((cl == "KO").sum()), "frac_ko": float((cl == "KO").mean()),
                          "mean_pko": float(np.nanmean(pk)), "max_pko": float(np.nanmax(pk)),
                          "abstained": bool(np.nanmax(pk) <= 0.0)})
            z_p, z_c, fp, fc = psm_pair(Xd[idx], Xc, _pair_seed(ct, pert), G=a.psm_genes)
            psm_z[idx] = z_p
            fold[idx] = fp
            r.update(psm_summary(z_p, z_c))
            pair_rows.append(r)
        t_psm = time.time() - t2
        cells = pd.DataFrame({"obs_name": obs.index.values[rows], "ct": ct, "pert": perts,
                              "ms_class_global": ms_class, "p_ko": p_ko, "psm_z": psm_z,
                              "fold": fold})
        cells.to_csv(os.path.join(a.out, f"cells_{_safe(ct)}.csv.gz"), index=False)
        info["per_ct"][ct] = {"n_cells": int(rows.size), "n_ctrl": n_ctrl, "n_perts": len(plist),
                              "t_mixscape_s": round(t_ms), "t_psm_s": round(t_psm),
                              "t_total_s": round(time.time() - t0)}
        print(f"[{a.dataset}] CT={ct} psm done in {t_psm:.0f}s; total {time.time()-t0:.0f}s",
              flush=True)
        pd.DataFrame(pair_rows).to_csv(os.path.join(a.out, "pairs.partial.csv"), index=False)
        del sub, Xd, Xc
    info["abstain_guard_hits"] = int(abstain["n"])
    pd.DataFrame(pair_rows).to_csv(os.path.join(a.out, "pairs.csv"), index=False)
    os.remove(os.path.join(a.out, "pairs.partial.csv"))
    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(f"[{a.dataset}] done -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
