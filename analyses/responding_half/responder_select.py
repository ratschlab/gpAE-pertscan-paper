"""Cross-fitted selection of each pair's top half by perturbation score, for the responder mode of
the scorer.

Per cell type, every scored arm (a perturbation with at least --min-pert-cells cells) and every null
draw (a random group of n cells from the guide pool, --B draws per size) is split into two random
folds. The cells of one fold are ranked by the perturbation score computed on the --n-top genes with
the largest |Welch t| between the other fold and the cell type's controls (mean of |x - mu_ctrl| /
sd_ctrl over those genes); the top ceil(n_fold x --keep-frac) cells of each fold are kept. The
selection does not depend on the method. --keep-frac 1 keeps every cell (a control of the scoring
machinery). Expression: raw counts are detected and normalised to log1p(CP10K); other values are
used as they are.

Output per cell type: <out>/<cell type>.npz (non-alphanumeric characters as "_") with
  cell_names   obs_names of the cell type's cells (the positions below index this array)
  arm_names    scored arms
  arm_offsets, arm_sel   the selected positions of every arm, concatenated (sorted within an arm)
  arm_n        the arms' sizes
  null_sizes   the sizes with a null (the arm sizes and the silhouette grid)
  null_<n>     (B, k_n) int32: the selected positions of every draw of size n
and <out>/selection_meta.json.

Example (Frangieh):
  python -m analyses.responding_half.responder_select --data frangieh_model_input.h5ad \
      --ct-col cell_type --pert-col perturbation --control control \
      --cell-types untreated IFNg coculture --out selection/frangieh --keep-frac 0.5
"""
import argparse
import json
import math
import os
import time
import zlib

import anndata as ad
import numpy as np
import scipy.sparse as sp


def safe(s):
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))


def crc(s):
    return zlib.crc32(str(s).encode()) & 0xFFFFFFFF


class CT:
    def __init__(self, X, is_ctrl, n_top, keep_frac):
        self.X = X.tocsr().astype(np.float64)
        self.n_top = n_top
        self.keep_frac = keep_frac
        Xc = self.X[np.where(is_ctrl)[0]]
        nc = Xc.shape[0]
        mu = np.asarray(Xc.mean(axis=0)).ravel()
        ex2 = np.asarray(Xc.multiply(Xc).mean(axis=0)).ravel()
        var_pop = np.clip(ex2 - mu ** 2, 0, None)
        self.mu = mu
        self.sd = np.sqrt(var_pop)
        self.sd[self.sd == 0] = 1.0                       # sigma = 0 -> 1
        self.var_c = var_pop * nc / max(nc - 1, 1)        # ddof=1 for Welch
        self.nc = nc

    def top_genes(self, rows):
        Xf = self.X[rows]
        n = Xf.shape[0]
        m = np.asarray(Xf.mean(axis=0)).ravel()
        ex2 = np.asarray(Xf.multiply(Xf).mean(axis=0)).ravel()
        v = np.clip(ex2 - m ** 2, 0, None) * n / max(n - 1, 1)
        den = np.sqrt(v / n + self.var_c / self.nc)
        t = np.zeros_like(m)
        ok = den > 0
        t[ok] = (m[ok] - self.mu[ok]) / den[ok]
        k = min(self.n_top, t.size)
        return np.argpartition(-np.abs(t), k - 1)[:k]

    def score(self, rows, genes):
        sub = self.X[rows][:, genes].toarray()
        return np.mean(np.abs(sub - self.mu[genes]) / self.sd[genes], axis=1)

    def select(self, rows, rng):
        rows = np.asarray(rows)
        if self.keep_frac >= 1.0:
            return np.sort(rows)
        perm = rng.permutation(rows)
        h = len(perm) // 2
        folds = (perm[:h], perm[h:])
        keep = []
        for f in (0, 1):
            score_rows, gene_rows = folds[f], folds[1 - f]
            g = self.top_genes(gene_rows)
            s = self.score(score_rows, g)
            k = int(math.ceil(len(score_rows) * self.keep_frac))
            order = np.argsort(-s, kind="stable")[:k]
            keep.append(score_rows[order])
        return np.sort(np.concatenate(keep))


def sil_grid_sizes(uniq, grid):
    # the size grid of the scorer's silhouette null (scoring/benchmark_permutation_null.py)
    if len(uniq) <= grid:
        return uniq
    return np.unique(np.round(np.geomspace(uniq.min(), uniq.max(), grid)).astype(int))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ct-col", required=True)
    ap.add_argument("--pert-col", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--cell-types", nargs="+", required=True)
    ap.add_argument("--cells", default=None, help="restrict to these obs_names (one per line)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-top", type=int, default=25)
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--sil-grid", type=int, default=25)
    ap.add_argument("--keep-frac", type=float, default=0.5)
    ap.add_argument("--min-pert-cells", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "selection_meta.json")):
        raise SystemExit(f"FATAL: {a.out} already holds a selection -- refusing to overwrite")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    adata = ad.read_h5ad(a.data, backed="r")
    obs = adata.obs
    keep = np.ones(adata.n_obs, bool)
    if a.cells:
        names = set(open(a.cells).read().split())
        keep = obs.index.isin(names)
        print(f"[select] restricting to {keep.sum()} of {adata.n_obs} cells ({len(names)} listed)",
              flush=True)
        assert keep.sum() == len(names), "listed cells missing from the file"
    meta = {"args": vars(a), "cell_types": {}}
    for ct in a.cell_types:
        ct_rows = np.where(keep & (obs[a.ct_col].astype(str).values == ct))[0]
        names = obs.index.values[ct_rows]
        pert = obs[a.pert_col].astype(str).values[ct_rows]
        is_ctrl = pert == a.control
        t1 = time.time()
        if a.keep_frac >= 1.0:          # keep-all control: no expression needed
            X = sp.csr_matrix((len(ct_rows), 1))
            norm = "not loaded (keep_frac 1)"
        else:
            X = adata.X[ct_rows]
            X = X if sp.issparse(X) else sp.csr_matrix(X)
            X = X.tocsr()
            mx = float(X.data.max()) if X.nnz else 0.0
            if mx > 30 and np.allclose(X.data[:100000], np.round(X.data[:100000])):
                rs = np.asarray(X.sum(axis=1)).ravel(); rs[rs == 0] = 1
                X = sp.diags(1e4 / rs) @ X; X.data = np.log1p(X.data); X = X.tocsr()
                norm = f"counts detected (max {mx:.0f}) -> log1p(CP10K)"
            else:
                norm = f"used as is (max {mx:.2f})"
        print(f"[select] {ct}: {len(ct_rows)} cells, {is_ctrl.sum()} controls, X {X.shape} "
              f"nnz {X.nnz} (load {time.time()-t1:.0f}s); X {norm}; expm1 row sums of 5 cells "
              f"{np.expm1(X[:5].toarray()).sum(1).round(0) if a.keep_frac < 1 else '-'}",
              flush=True)
        C = CT(X, is_ctrl, a.n_top, a.keep_frac) if a.keep_frac < 1.0 else None
        del X
        pool = np.where(~is_ctrl)[0]
        arms = sorted(set(pert[~is_ctrl]))
        arm_names, arm_n, sel_list = [], [], []
        for p in arms:
            rows = np.where(pert == p)[0]
            if len(rows) < a.min_pert_cells:
                continue
            rng = np.random.default_rng([a.seed, crc(ct), crc(p)])
            arm_names.append(p); arm_n.append(len(rows))
            sel_list.append(np.sort(rows) if C is None else C.select(rows, rng))
        arm_n = np.array(arm_n)
        offsets = np.concatenate([[0], np.cumsum([len(s) for s in sel_list])]).astype(np.int64)
        uniq = np.unique(arm_n)
        sizes = np.unique(np.concatenate([uniq, sil_grid_sizes(uniq, a.sil_grid)]))
        out = {"cell_names": names.astype(str), "arm_names": np.array(arm_names, dtype=str),
               "arm_n": arm_n, "arm_offsets": offsets,
               "arm_sel": np.concatenate(sel_list).astype(np.int32), "null_sizes": sizes}
        t2 = time.time()
        for j, n in enumerate(sizes):
            n = int(n)
            draws = []
            for b in range(a.B):
                rng = np.random.default_rng([a.seed, crc(ct), n, b])
                idx = rng.choice(pool, size=n, replace=False)
                draws.append(np.sort(idx) if C is None else C.select(idx, rng))
            out[f"null_{n}"] = np.stack(draws).astype(np.int32)
            if j % 25 == 0:
                print(f"[select]   {ct}: null size {n} ({j+1}/{len(sizes)}), "
                      f"{time.time()-t2:.0f}s", flush=True)
        np.savez_compressed(os.path.join(a.out, f"{safe(ct)}.npz"), **out)
        frac = float(np.mean([len(s) / n for s, n in zip(sel_list, arm_n)]))
        meta["cell_types"][ct] = {"n_cells": int(len(ct_rows)), "n_ctrl": int(is_ctrl.sum()),
                                  "X": norm, "n_pool": int(len(pool)), "n_arms": len(arm_names),
                                  "n_null_sizes": int(len(sizes)), "mean_frac_selected": frac}
        print(f"[select] {ct} done in {time.time()-t1:.0f}s: {meta['cell_types'][ct]}", flush=True)
    with open(os.path.join(a.out, "selection_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"[select] all done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
