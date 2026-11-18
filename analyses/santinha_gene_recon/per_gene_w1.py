#!/usr/bin/env python
"""Per-gene W1 and per-gene 1-D energy distance of reconstructions (Fig. 6b), on the uniform
10,000 cells of the reconstruction benchmark.

Reads the decodes read-only and writes small per-gene arrays (CPU). Per gene, original x against
reconstruction y (row i of y reconstructs cell i):
  W1      mean_k |x_(k) - y_(k)| on the sorted values, with the scorer's function
          (scoring.evaluate.compute_1d_wasserstein_per_gene), checked against a float64 version
          and, when a score folder is given, against its saved wasserstein_per_gene.npy
  energy  2 d_xy - d_xx - d_yy, the paired U-statistic of the 1-D energy distance (d_xx, d_yy over
          the n(n-1) pairs of distinct cells, d_xy over the pairs i != j, as matched pairs are not
          independent): 0 in expectation for equal marginals, so it has no positive floor and can
          be slightly negative; checked against an exact float64 sum for a spread of genes
Floor (--floor-data): per-gene W1 and energy (unpaired) between two disjoint uniform 10,000-cell
draws of the whole cohort, --floor-reps times; the mean over the repeats and the first repeat.
Also per decode the zero fraction and, with --quantiles NAME, 101 quantiles per gene; for the
original, the per-gene mean, variance and zero fraction.

Outputs in --out (refuses to overwrite): {w1,energy,zerofrac,quantiles}_<name>.npy,
pergene_summary.tsv, gene_stats_original.tsv, zerofrac_original.npy, floor_*.npy and
floor_summary.tsv (with --floor-data), MANIFEST.json and COMPLETE.

Example (one NAME=DECODE_DIR[@SCORE_DIR] per decode, with the tags of scoring/reconstruction/):
    python -m analyses.santinha_gene_recon.per_gene_w1 --out per_gene_w1 \\
        --decode gpAE-NB=decode/santinha__gpae_nb__s42@scores/santinha__gpae_nb__s42 \\
                 PCA=decode/santinha__pca__fixed42@scores/santinha__pca__fixed42 \\
        --quantiles PCA --floor-data santinha_model_input.h5ad --floor-reps 5 --floor-seed 20261102
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

QLEVELS = np.linspace(0.0, 1.0, 101)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dense(M):
    return np.asarray(M.toarray() if hasattr(M, "toarray") else M, dtype=np.float32)


# ------------------------------------------------------------------------- 1-D energy distance
def energy_1d(X, Y, paired, chunk=256):
    """Per-column 1-D energy distance, U-statistic form (see module doc). X (n, G), Y (m, G); paired
    needs n == m."""
    n, G = X.shape
    m = Y.shape[0]
    assert Y.shape[1] == G
    if paired:
        assert n == m
    wx = 2.0 * np.arange(1, n + 1) - n - 1
    wy = 2.0 * np.arange(1, m + 1) - m - 1
    lab = np.r_[np.ones(n), np.zeros(m)]
    out = np.empty(G, dtype=np.float64)
    for g0 in range(0, G, chunk):
        g1 = min(g0 + chunk, G)
        xc = np.asarray(X[:, g0:g1], dtype=np.float64)
        yc = np.asarray(Y[:, g0:g1], dtype=np.float64)
        xs = np.sort(xc, axis=0)
        ys = np.sort(yc, axis=0)
        sxx = 2.0 * (wx @ xs)                    # sum over ordered pairs i != i' of |x_i - x_i'|
        syy = 2.0 * (wy @ ys)
        z = np.vstack([xs, ys])
        o = np.argsort(z, axis=0, kind="stable")
        zs = np.take_along_axis(z, o, axis=0)
        ls = lab[o]
        cx = np.cumsum(ls, axis=0)               # x elements at or before each position
        cy = np.cumsum(1.0 - ls, axis=0)
        coef = ls * (2.0 * cy - m) + (1.0 - ls) * (2.0 * cx - n)
        sxy = (zs * coef).sum(axis=0)            # sum over all n*m cross pairs of |x_i - y_j|
        if paired:
            d = np.abs(xc - yc).sum(axis=0)      # the matched pairs (i = j), dropped
            out[g0:g1] = (2.0 * (sxy - d) - sxx - syy) / (n * (n - 1))
        else:
            out[g0:g1] = 2.0 * sxy / (n * m) - sxx / (n * (n - 1)) - syy / (m * (m - 1))
    return out


def energy_brute(x, y, paired, blk=500):
    """Exact float64 reference over all pairs (one gene)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, m = len(x), len(y)

    def s(a, b):
        t = 0.0
        for i in range(0, len(a), blk):
            t += np.abs(a[i:i + blk, None] - b[None, :]).sum()
        return t
    sxy, sxx, syy = s(x, y), s(x, x), s(y, y)
    if paired:
        sxy -= np.abs(x - y).sum()
        return (2.0 * sxy - sxx - syy) / (n * (n - 1))
    return 2.0 * sxy / (n * m) - sxx / (n * (n - 1)) - syy / (m * (m - 1))


def check_genes(X):
    """A spread of genes for the brute-force check: by zero fraction and mean (deterministic)."""
    zf = (X == 0).mean(0)
    mu = X.mean(0)
    pick = set()
    for v in (zf, mu):
        o = np.argsort(v, kind="stable")
        for q in (0.0, 0.25, 0.5, 0.75, 0.97, 1.0):
            pick.add(int(o[min(int(q * (len(o) - 1)), len(o) - 1)]))
    return sorted(pick)


def w1_sorted(X, Y):
    """W1 per column for equal sizes, float64 (reference for the scorer's float32 function)."""
    xs = np.sort(np.asarray(X, np.float64), 0)
    ys = np.sort(np.asarray(Y, np.float64), 0)
    return np.mean(np.abs(xs - ys), axis=0)


# ------------------------------------------------------------------------------------------- main
def main(a):
    t0 = time.time()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=False)
    import anndata as ad
    from scoring.evaluate import compute_1d_wasserstein_per_gene
    man = dict(started=time.ctime(), python=sys.version.split()[0], numpy=np.__version__,
               decodes={}, checks={})

    # ---------------- unit fixtures (independent of the data): fast vs brute force, ties included
    rng = np.random.default_rng(7)
    for paired, (n, m) in ((True, (300, 300)), (False, (300, 211))):
        U = np.where(rng.random((n, 9)) < 0.6, 0.0, rng.gamma(2.0, 0.7, (n, 9)))
        V = np.where(rng.random((m, 9)) < 0.5, 0.0, rng.gamma(2.2, 0.6, (m, 9)))
        V[:, 3] = U[:m, 3] if paired else V[:, 3]
        fast = energy_1d(U, V, paired, chunk=4)
        ref = np.array([energy_brute(U[:, j], V[:, j], paired) for j in range(9)])
        assert np.allclose(fast, ref, rtol=1e-9, atol=1e-12), (paired, np.abs(fast - ref).max())
    same = rng.normal(size=(400, 3))
    assert np.allclose(energy_1d(same, same, True), 0.0, atol=1e-12)
    man["checks"]["fixtures"] = ("fast 1-D energy == brute force (paired and unpaired, ties) "
                                 "and E(X, X) = 0")
    log("fixtures OK")

    X = None
    cells = genes = None
    rows = []
    for spec in a.decode:
        name, rest = spec.split("=", 1)
        ddir, sdir = (rest.split("@", 1) + [None])[:2] if "@" in rest else (rest, None)
        ddir = os.path.abspath(ddir)
        meta = json.load(open(os.path.join(ddir, "COMPLETE.json")))
        assert meta.get("status") == "COMPLETE", (name, meta.get("status"))
        hc, hg = sha(os.path.join(ddir, "cells.tsv")), sha(os.path.join(ddir, "genes.tsv"))
        assert hc == meta["cells_sha256"] and hg == meta["genes_sha256"], name
        assert a.expect_cells in (None, hc), (name, "cells differ")
        assert a.expect_genes in (None, hg), (name, "genes differ")
        osha = sha(os.path.join(ddir, "original.h5ad"))
        rsha = sha(os.path.join(ddir, "reconstructed.h5ad"))
        assert osha == meta["original_sha256"], (name, "original sha256")
        assert rsha == meta["reconstruction_sha256"], (name, "reconstruction sha256")
        cl = [line.rstrip("\n") for line in open(os.path.join(ddir, "cells.tsv"))]
        gl = [line.rstrip("\n") for line in open(os.path.join(ddir, "genes.tsv"))]
        if cells is None:
            cells, genes = cl, gl
        assert cl == cells and gl == genes, name
        O = ad.read_h5ad(os.path.join(ddir, "original.h5ad"))
        R = ad.read_h5ad(os.path.join(ddir, "reconstructed.h5ad"))
        assert list(O.obs_names) == cells and list(R.obs_names) == cells, name
        assert list(O.var_names) == genes and list(R.var_names) == genes, name
        xo = dense(O.X)
        if X is None:
            X = xo
        else:
            assert np.array_equal(xo, X), f"{name}: original differs from the first decode's"
        Y = dense(R.X)
        del O, R, xo
        assert np.isfinite(Y).all() and Y.shape == X.shape
        log(f"{name}: loaded {Y.shape} from {ddir}")
        # W1: the scorer's own function (+ its saved array) and a float64 reference
        w_ev = np.asarray(compute_1d_wasserstein_per_gene(X, Y), dtype=np.float64)
        w_64 = w1_sorted(X, Y)
        d64 = float(np.abs(w_ev - w_64).max())
        assert d64 < 1e-5, (name, d64)
        dsaved = None
        if sdir:
            w_saved = np.load(os.path.join(sdir, "wasserstein_per_gene.npy")).astype(np.float64)
            dsaved = float(np.abs(w_ev - w_saved).max())
            assert dsaved < 1e-6, (name, dsaved)
        # energy, paired U-statistic, + brute-force check on a spread of genes
        e = energy_1d(X, Y, paired=True)
        gidx = check_genes(X)
        ref = np.array([energy_brute(X[:, g], Y[:, g], True) for g in gidx])
        derr = float(np.abs(e[gidx] - ref).max())
        assert np.allclose(e[gidx], ref, rtol=1e-8, atol=1e-11), (name, derr)
        np.save(os.path.join(out, f"w1_{name}.npy"), w_ev.astype(np.float32))
        np.save(os.path.join(out, f"energy_{name}.npy"), e)
        np.save(os.path.join(out, f"zerofrac_{name}.npy"), (Y == 0).mean(0).astype(np.float32))
        if name in (a.quantiles or []):
            q = np.quantile(Y, QLEVELS, axis=0).astype(np.float32)
            np.save(os.path.join(out, f"quantiles_{name}.npy"), q)
        run = meta.get("run", {})
        man["decodes"][name] = dict(decode=ddir, score=sdir, original_sha256=osha,
                                    reconstruction_sha256=rsha, readout=meta.get("readout"),
                                    method=run.get("method"), seed=run.get("seed"))
        rows.append(dict(name=name, w1_mean=float(w_ev.mean()), w1_median=float(np.median(w_ev)),
                         energy_mean=float(e.mean()), energy_median=float(np.median(e)),
                         energy_frac_negative=float((e < 0).mean()), w1_vs_float64_maxdiff=d64,
                         w1_vs_saved_maxdiff=dsaved, energy_vs_bruteforce_maxdiff=derr,
                         n_bruteforce_genes=len(gidx)))
        log(f"{name}: W1 mean {w_ev.mean():.5f} (vs saved {dsaved}); "
            f"energy median {np.median(e):.3g}, brute-force max diff {derr:.2g}")
        del Y
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(out, "pergene_summary.tsv"), sep="\t", index=False,
                              float_format="%.8g")
    stats = pd.DataFrame(dict(gene=genes, mean_lognorm=X.mean(0), var_lognorm=X.var(0),
                              zero_frac=(X == 0).mean(0)))
    stats.to_csv(os.path.join(out, "gene_stats_original.tsv"), sep="\t", index=False,
                 float_format="%.9g")
    np.save(os.path.join(out, "zerofrac_original.npy"), (X == 0).mean(0).astype(np.float32))

    # ---------------- floor: two disjoint uniform 10,000-cell draws of the whole cohort
    if a.floor_data:
        F = ad.read_h5ad(a.floor_data)
        assert a.floor_expect_cells in (None, F.n_obs), F.n_obs
        assert list(F.var_names) == genes, "floor data genes != decode genes"
        fi = F.obs_names.get_indexer(cells)
        assert (fi >= 0).all(), "decode cells missing from the floor data"
        XF = dense(F.X)
        del F
        dx = float(np.abs(XF[fi] - X).max())
        man["checks"]["cohort_X_vs_decode_original_maxabs"] = dx
        assert dx < 1e-5, f"cohort X of the 10,000 cells != decode original (max |d| {dx})"
        log(f"floor data {a.floor_data}: {XF.shape}; X of the 10,000 decode cells == "
            f"decode original (max |d| {dx:.2g})")
        frng = np.random.default_rng(a.floor_seed)
        W, E, reps = [], [], []
        nf = a.floor_n
        for r in range(a.floor_reps):
            p = frng.permutation(XF.shape[0])
            A, B = XF[p[:nf]], XF[p[nf:2 * nf]]
            w = np.asarray(compute_1d_wasserstein_per_gene(A, B), dtype=np.float64)
            e = energy_1d(A, B, paired=False)
            if r == 0:
                gidx = check_genes(A)[:6]
                ref = np.array([energy_brute(A[:, g], B[:, g], False) for g in gidx])
                assert np.allclose(e[gidx], ref, rtol=1e-8, atol=1e-11), \
                    np.abs(e[gidx] - ref).max()
            W.append(w)
            E.append(e)
            reps.append(dict(rep=r, w1_mean=float(w.mean()), w1_median=float(np.median(w)),
                             energy_mean=float(e.mean()), energy_median=float(np.median(e)),
                             energy_frac_negative=float((e < 0).mean())))
            log(f"floor rep {r}: W1 mean {w.mean():.5f} median {np.median(w):.5f}; "
                f"energy mean {e.mean():.3g} median {np.median(e):.3g}")
        np.save(os.path.join(out, "floor_w1.npy"), np.mean(W, axis=0))
        np.save(os.path.join(out, "floor_energy.npy"), np.mean(E, axis=0))
        np.save(os.path.join(out, "floor_w1_rep0.npy"), W[0])
        np.save(os.path.join(out, "floor_energy_rep0.npy"), E[0])
        pd.DataFrame(reps).to_csv(os.path.join(out, "floor_summary.tsv"), sep="\t", index=False,
                                  float_format="%.8g")
        man["floor"] = dict(data=os.path.abspath(a.floor_data), data_md5=sha(a.floor_data, "md5"),
                            n=nf, reps=a.floor_reps, seed=a.floor_seed,
                            cohort_cells=int(XF.shape[0]))
    man["elapsed_s"] = time.time() - t0
    man["finished"] = time.ctime()
    with open(os.path.join(out, "MANIFEST.json"), "w") as fh:
        json.dump(man, fh, indent=2, default=str)
    with open(os.path.join(out, "COMPLETE"), "w") as fh:
        fh.write("ok\n")
    log(f"DONE in {man['elapsed_s']:.0f} s -> {out}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--decode", nargs="+", required=True, help="NAME=DECODE_DIR[@SCORE_DIR]")
    ap.add_argument("--quantiles", nargs="*", default=[],
                    help="decodes whose per-gene quantiles to save")
    ap.add_argument("--expect-cells", default=None,
                    help="sha256 of every decode's cells.tsv (optional check)")
    ap.add_argument("--expect-genes", default=None,
                    help="sha256 of every decode's genes.tsv (optional check)")
    ap.add_argument("--floor-data", default=None,
                    help="h5ad of the whole cohort, for the sampling floor")
    ap.add_argument("--floor-expect-cells", type=int, default=None,
                    help="cells of --floor-data (optional check)")
    ap.add_argument("--floor-n", type=int, default=10000)
    ap.add_argument("--floor-reps", type=int, default=5)
    ap.add_argument("--floor-seed", type=int, default=20261102)
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
