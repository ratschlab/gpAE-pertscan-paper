#!/usr/bin/env python
"""Own-target penetrance of every (cell type, perturbation) pair, measured without gpAE.

For each pair whose target gene is measured, on the raw UMI counts (layers['counts']), a control
model y ~ NB(L mu, theta) is fitted over the controls of the pair's cell type (L = the cell's UMI
total), and each perturbed cell gets a randomised PIT u under it (near 0 if knocked down). The
estimates are the Storey share pi_S(lambda) = 1 - #{u > lambda} / (n (1 - lambda)) for lambda =
0.25, 0.5, 0.75 (a lower bound; pi_S50 is the "own target below controls" of Extended Data Fig. 5b)
and the mixture (1 - pi) NB(L mu, theta) + pi NB(L kappa mu, theta), grid over kappa and EM for pi
(pi_mix is the knocked-down fraction of Extended Data Fig. 5c). Pairs whose expected control count
E0 = mu median(L) is below 1 carry little information (penetrance_table.py keeps E0 >= 1).
Calibration: the same estimators on the controls, on the redrawn object (--null-h5ad) and, for
null perturbations (--null-prefix), on one expressed gene drawn per perturbation; --dataset (shi,
santinha, frangieh or k562) is part of the seed of that draw.

--h5ad must hold the measured target: the model input before the own-target redraw (data_prep/),
e.g. replogle_essential_model_input_before_redraw.h5ad (Santinha is not redrawn: its model input).
Outputs in --out (refuses to overwrite): pairs.csv, cells.csv.gz (per perturbed cell: y, L, u and
gamma, the posterior of the knocked-down component), controls_calibration.csv,
pairs_redrawn_calibration.csv (with --null-h5ad) and run_info.json.

Example (Replogle essential):
    python analyses/penetrance/own_target.py --dataset k562 \\
        --h5ad replogle_essential_model_input_before_redraw.h5ad \\
        --null-h5ad replogle_essential_model_input.h5ad --ct-col cell_type \\
        --pert-col perturbation --ctrl control --null-prefix NTCelem_ --out own_target/k562 \\
        --n-boot 200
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
from scipy import optimize, stats
from scipy.special import gammaln

warnings.filterwarnings("ignore")
try:
    from anndata.io import read_elem
except Exception:
    from anndata.experimental import read_elem

KAPPAS = np.round(np.arange(0.0, 1.0001, 0.02), 4)
LAMBDAS = (0.25, 0.5, 0.75)
# the seed tag of the calibration run on the redrawn object: part of every seed of that run
REDRAWN_TAG = "imputed_D"


def _seed(*parts, base=20261030):
    return int(hashlib.md5("|".join(map(str, (base,) + parts)).encode()).hexdigest()[:8], 16)


def nb_logpmf(y, m, theta):
    """log NB(y | mean m, size theta), vectorised; m may be 0 (point mass at 0)."""
    y = np.asarray(y, float)
    m = np.asarray(m, float)
    out = (gammaln(y + theta) - gammaln(theta) - gammaln(y + 1)
           + theta * np.log(theta / (theta + m))
           + y * np.log(np.where(m > 0, m, 1.0) / (theta + m)))
    return np.where(m > 0, out, np.where(y == 0, 0.0, -np.inf))


def fit_nb(y, L):
    """MLE of (mu, theta) for y ~ NB(L mu, theta)."""
    y = np.asarray(y, float)
    L = np.asarray(L, float)
    mu0 = max(y.sum() / L.sum(), 1e-12)
    m = L * mu0
    v = np.var(y - m) if y.size > 1 else 0.0
    ex = v - m.mean()
    th0 = (m.mean() ** 2) / ex if ex > 1e-9 else 100.0
    th0 = float(np.clip(th0, 0.05, 1e4))
    if y.sum() == 0:
        return 0.0, th0, 0.0

    def nll(p):
        mu, th = np.exp(p[0]), np.exp(p[1])
        return -nb_logpmf(y, L * mu, th).sum()

    r = optimize.minimize(nll, x0=[np.log(mu0), np.log(th0)], method="L-BFGS-B",
                          bounds=[(np.log(mu0) - 5, np.log(mu0) + 5), (np.log(0.01), np.log(1e4))])
    mu, th = float(np.exp(r.x[0])), float(np.exp(r.x[1]))
    return mu, th, float(-r.fun)


def nb_cdf(k, m, theta):
    """P(Y <= k) for NB(mean m, size theta); k may be -1."""
    k = np.asarray(k, float)
    m = np.asarray(m, float)
    p = theta / (theta + np.maximum(m, 1e-300))
    out = stats.nbinom.cdf(k, theta, p)
    return np.where(m > 0, out, np.where(k >= 0, 1.0, 0.0))


def pit(y, L, mu, theta, rng):
    m = L * mu
    lo = nb_cdf(y - 1, m, theta)
    hi = nb_cdf(y, m, theta)
    return lo + rng.random(len(y)) * (hi - lo)


def storey(u):
    out = {}
    for lam in LAMBDAS:
        out[f"pi_S{int(lam*100)}"] = 1.0 - np.mean(u > lam) / (1.0 - lam)
    return out


def mixture(y, L, mu, theta, n_iter=300, tol=1e-8):
    """Grid over kappa, EM for pi. Returns pi, kappa, loglik, loglik at pi=0, gamma (per cell)."""
    f0 = nb_logpmf(y, L * mu, theta)
    ll0 = float(f0.sum())
    best = (0.0, 1.0, ll0, np.zeros(len(y)))
    for kap in KAPPAS[:-1]:
        f1 = nb_logpmf(y, L * mu * kap, theta)
        pi = 0.5
        for _ in range(n_iter):
            a = np.log(pi) + f1
            b = np.log1p(-pi) + f0
            mx = np.maximum(a, b)
            g = np.exp(a - mx) / (np.exp(a - mx) + np.exp(b - mx))
            g = np.where(np.isfinite(g), g, 0.0)
            pn = float(np.clip(g.mean(), 1e-6, 1 - 1e-6))
            if abs(pn - pi) < tol:
                pi = pn
                break
            pi = pn
        a = np.log(pi) + f1
        b = np.log1p(-pi) + f0
        mx = np.maximum(a, b)
        ll = float((mx + np.log(np.exp(a - mx) + np.exp(b - mx))).sum())
        if ll > best[2]:
            g = np.exp(a - mx) / (np.exp(a - mx) + np.exp(b - mx))
            best = (pi, float(kap), ll, np.where(np.isfinite(g), g, 0.0))
    return best[0], best[1], best[2], ll0, best[3]


def load_counts(path, ct_col, pert_col):
    f = h5py.File(path, "r")
    obs = read_elem(f["obs"])
    var = read_elem(f["var"])
    C = read_elem(f["layers"]["counts"])
    f.close()
    C = sp.csr_matrix(C)
    L = np.asarray(C.sum(axis=1)).ravel().astype(float)
    return obs[[ct_col, pert_col]].astype(str), var.index.astype(str).values, C, L


def run_one(C, L, obs, genes, ct_col, pert_col, ctrl, tag, n_boot, null_genes_for=None):
    gidx = {g: i for i, g in enumerate(genes)}
    ct_all = obs[ct_col].values
    pt_all = obs[pert_col].values
    pair_rows, cell_rows, ctrl_rows = [], [], []
    for ct in sorted(pd.unique(ct_all)):
        cmask = (ct_all == ct) & (pt_all == ctrl)
        crows = np.where(cmask)[0]
        perts = sorted(set(pt_all[(ct_all == ct) & (pt_all != ctrl)]))
        targets = {}
        for p in perts:
            if p in gidx:
                targets[p] = (p, gidx[p], "own_target")
            elif null_genes_for is not None and null_genes_for(p) is not None:
                g = null_genes_for(p)
                targets[p] = (g, gidx[g], "null_random_gene")
        cols = sorted(set(v[1] for v in targets.values()))
        Cc = C[crows][:, cols].toarray()
        col_pos = {c: k for k, c in enumerate(cols)}
        Lc = L[crows]
        fits = {}
        for c in cols:
            yc = Cc[:, col_pos[c]].astype(float)
            mu, th, _ = fit_nb(yc, Lc)
            fits[c] = (mu, th)
            if mu > 0:
                rng = np.random.default_rng(_seed(tag, ct, "ctrl", c))
                uc = pit(yc, Lc, mu, th, rng)
                s = storey(uc)
                ctrl_rows.append({"ct": ct, "gene": genes[c], "mu": mu, "theta": th,
                                  "ctrl_mean_count": float(yc.mean()),
                                  **{f"ctrl_{k}": v for k, v in s.items()}})
        for p, (g, c, kind) in targets.items():
            prow = np.where((ct_all == ct) & (pt_all == p))[0]
            y = np.asarray(C[prow][:, [c]].todense()).ravel().astype(float)
            Lp = L[prow]
            mu, th = fits[c]
            yc = Cc[:, col_pos[c]].astype(float)
            r = {"tag": tag, "ct": ct, "pert": p, "gene": g, "kind": kind,
                 "n_cells": int(prow.size), "n_ctrl": int(crows.size), "mu": mu, "theta": th,
                 "ctrl_mean_count": float(yc.mean()), "ctrl_frac_zero": float(np.mean(yc == 0)),
                 "pert_mean_count": float(y.mean()), "pert_frac_zero": float(np.mean(y == 0)),
                 "median_L_pert": float(np.median(Lp)), "median_L_ctrl": float(np.median(Lc))}
            if mu <= 0:
                r["status"] = "target_not_detected_in_controls"
                pair_rows.append(r)
                continue
            E0 = mu * np.median(Lp)
            r["E0"] = float(E0)
            r["P0"] = float(np.exp(nb_logpmf(np.array([0.0]), np.array([E0]), th))[0])
            r["kd_ratio_norm"] = (float(np.mean(y / Lp) / np.mean(yc / Lc)) if np.mean(yc / Lc) > 0
                                  else np.nan)
            rng = np.random.default_rng(_seed(tag, ct, p))
            u = pit(y, Lp, mu, th, rng)
            r.update(storey(u))
            if n_boot > 0:
                rb = np.random.default_rng(_seed(tag, ct, p, "boot"))
                bs = np.array([1.0 - np.mean(u[rb.integers(0, u.size, u.size)] > 0.5) / 0.5
                               for _ in range(n_boot)])
                r["pi_S50_lo"], r["pi_S50_hi"] = (float(np.quantile(bs, 0.025)),
                                                  float(np.quantile(bs, 0.975)))
            pi, kap, ll, ll0, gam = mixture(y, Lp, mu, th)
            r.update({"pi_mix": pi, "kappa_mix": kap, "lrt_mix": 2.0 * (ll - ll0), "status": "ok"})
            pair_rows.append(r)
            names = obs.index.values[prow]
            cell_rows.append(pd.DataFrame({"obs_name": names, "ct": ct, "pert": p, "gene": g,
                                           "y": y.astype(int), "L": Lp, "u": u, "gamma": gam}))
        print(f"[{tag}] {ct}: {len(targets)} pairs scored, {crows.size} controls", flush=True)
    cells = pd.concat(cell_rows, ignore_index=True) if cell_rows else pd.DataFrame()
    return pd.DataFrame(pair_rows), cells, pd.DataFrame(ctrl_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True,
                    help="dataset key, part of the seed of the null perturbations' random genes")
    ap.add_argument("--h5ad", required=True,
                    help="data object with the measured own target (before the redraw)")
    ap.add_argument("--null-h5ad", help="the same object with the own-target expression redrawn")
    ap.add_argument("--ct-col", required=True)
    ap.add_argument("--pert-col", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--null-prefix", nargs="*", default=[],
                    help="labels of null perturbations (no target): scored on a random gene")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    os.makedirs(a.out)
    t0 = time.time()
    obs, genes, C, L = load_counts(a.h5ad, a.ct_col, a.pert_col)
    print(f"[{a.dataset}] counts {C.shape} nnz {C.nnz:,} loaded in {time.time()-t0:.0f}s",
          flush=True)
    # null perturbations: score a random measured gene that is expressed (control mean count >= 1),
    # chosen per perturbation by a seeded draw, as a calibration on cells with no targeted gene
    expressed = np.where(np.asarray((C[np.where(obs[a.pert_col].values == a.ctrl)[0]]
                                     .mean(axis=0))).ravel() >= 1.0)[0]

    def null_gene(p):
        if any(p.startswith(px) for px in a.null_prefix):
            rng = np.random.default_rng(_seed(a.dataset, "null", p))
            return genes[expressed[rng.integers(0, expressed.size)]]
        return None

    pairs, cells, ctrl = run_one(C, L, obs, genes, a.ct_col, a.pert_col, a.ctrl, "data", a.n_boot,
                                 null_gene)
    pairs.to_csv(os.path.join(a.out, "pairs.csv"), index=False)
    cells.to_csv(os.path.join(a.out, "cells.csv.gz"), index=False)
    ctrl.to_csv(os.path.join(a.out, "controls_calibration.csv"), index=False)
    info = {"dataset": a.dataset, "h5ad": a.h5ad, "n_obs": int(C.shape[0]),
            "n_var": int(C.shape[1]),
            "n_pairs_scored": int((pairs.get("status") == "ok").sum()) if len(pairs) else 0,
            "n_boot": a.n_boot, "kappa_grid": [float(KAPPAS[0]), float(KAPPAS[-2]), 0.02],
            "lambdas": list(LAMBDAS)}
    del C
    if a.null_h5ad:
        obs2, genes2, C2, L2 = load_counts(a.null_h5ad, a.ct_col, a.pert_col)
        assert np.array_equal(obs2.index.values, obs.index.values), "null h5ad obs_names differ"
        assert np.array_equal(genes2, genes), "null h5ad var differs"
        p2, c2, _ = run_one(C2, L2, obs2, genes2, a.ct_col, a.pert_col, a.ctrl, REDRAWN_TAG, 0,
                            None)
        p2.to_csv(os.path.join(a.out, "pairs_redrawn_calibration.csv"), index=False)
        info["null_h5ad"] = a.null_h5ad
    info["elapsed_s"] = round(time.time() - t0)
    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[{a.dataset}] done in {time.time()-t0:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
