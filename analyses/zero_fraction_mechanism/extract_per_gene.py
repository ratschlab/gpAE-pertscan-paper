"""Per-gene distribution statistics of reconstruction fits (the input of Extended Data Fig. 6).

Every row of --manifest is one decoded fit of the reconstruction benchmark
(scoring/reconstruction/): a decode folder with original.h5ad and reconstructed.h5ad on the shared
uniform 10,000 cells of its dataset, or the CP10K-renormalised twin of a CRPS-class fit (variant
'renorm'). For each fit, and once per dataset for the original, this writes per-gene statistics:
  zf, mean, var, skew, exkurt, bc   zero fraction (x <= 0) and moments of all values (skew and
                                    exkurt bias-corrected as scipy's bias=False; bc = sample
                                    bimodality coefficient)
  npos, mean_pos, sd_pos, skew_pos  the positive part (x > 0)
  w1, w1_pos                        W1 to the original (sorted values, checked against the scorer's
                                    wasserstein_per_gene.npy where it exists) and between the
                                    positive parts (200 mid-point quantile levels each)
Seed 42 only: per-cell values of candidate genes (--candidates, plus the 25 most CRPS-favoured and
the 8 most NB-favoured genes of each comparison in the seed-42 W1 arrays) for the original and
every seed-42 fit. Datasets in --pair-shift: per (cell type, perturbation) pair with at least 10
sampled perturbed cells and 10 sampled controls, the per-gene mean shift (perturbed minus
controls) for the original and every fit (not used by the paper's figures).

Manifest columns (make_manifest.py writes one): dataset, method, seed, variant (raw or renorm),
tag, decode_dir, score_npy, cells_sha256, genes_sha256. Outputs in --out (refuses to overwrite):
orig/<dataset>.npz, fits/<dataset>__<method>__s<seed>__<variant>.npz, values/<dataset>.npz,
shifts/, summary.tsv, MANIFEST.json and COMPLETE (last).

Example:
    python -m analyses.zero_fraction_mechanism.extract_per_gene --manifest manifest.tsv \\
        --out extraction/ --candidates analyses/zero_fraction_mechanism/candidate_genes.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

K_POS = 200
MIN_CELLS = 10
TOPS = (50, 200)
CMP = [("NB-VAE", "CRPS"), ("gpAE-NB", "gpAE-CRPS"), ("scVI-NB", "CRPS"), ("scVI-NB", "gpAE-CRPS")]
N_FAV, N_UNFAV = 25, 8
PAIR_COLS = {"santinha": ("cell_types_broad", "perturbation", "control")}


def log(*a):
    print(f"[extract {time.strftime('%H:%M:%S')}]", *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dense(M):
    if hasattr(M, "toarray"):
        M = M.toarray()
    return np.ascontiguousarray(np.asarray(M, dtype=np.float32))


def gene_stats(X):
    """X (n, G) float32 -> (dict of (G,) arrays, sorted copy of X, positive-part quantiles).

    The quantiles have shape (K_POS, G) and are NaN for genes without positive values.
    """
    n, G = X.shape
    s = {"zf": (X <= 0).mean(0)}
    x = X.astype(np.float64)
    mu = x.mean(0)
    x -= mu
    m2 = np.einsum("ij,ij->j", x, x) / n
    m3 = np.einsum("ij,ij,ij->j", x, x, x) / n
    m4 = np.einsum("ij,ij,ij,ij->j", x, x, x, x) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        g1 = m3 / m2 ** 1.5
        g2 = m4 / m2 ** 2 - 3.0
        G1 = g1 * np.sqrt(n * (n - 1.0)) / (n - 2.0)
        G2 = ((n + 1.0) * g2 + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
        bc = (G1 ** 2 + 1.0) / (G2 + 3.0 * (n - 1.0) ** 2 / ((n - 2.0) * (n - 3.0)))
    s.update(mean=mu, var=m2 * n / (n - 1.0), skew=G1, exkurt=G2, bc=bc)
    del x
    M = X > 0
    npos = M.sum(0).astype(np.float64)
    x = np.where(M, X, 0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        mp = x.sum(0) / npos
        x -= mp
        x *= M
        v2 = np.einsum("ij,ij->j", x, x)
        v3 = np.einsum("ij,ij,ij->j", x, x, x)
        sdp = np.sqrt(v2 / np.maximum(npos - 1.0, 1.0))
        skp = (v3 / npos) / (v2 / npos) ** 1.5
    del x, M
    s.update(npos=npos, mean_pos=mp, sd_pos=sdp, skew_pos=skp)
    Xs = np.sort(X, axis=0)
    n0 = n - npos.astype(np.int64)
    u = (np.arange(K_POS) + 0.5) / K_POS
    idx = n0[None, :] + np.floor(u[:, None] * npos[None, :]).astype(np.int64)
    idx = np.minimum(idx, n - 1)
    Q = np.take_along_axis(Xs, idx, axis=0).astype(np.float64)
    Q[:, npos == 0] = np.nan
    return s, Xs, Q


def w1_sorted(Xs_a, Xs_b):
    return np.abs(Xs_a.astype(np.float64) - Xs_b).mean(0)


def select_candidates(w1, genes):
    """The N_FAV most CRPS-favoured and N_UNFAV most NB-favoured genes of each comparison.

    w1: {method[_renorm]: (G,) array} of the seed-42 fits.
    """
    out = set()
    for ref, crps in CMP:
        for var in ("", "_renorm"):
            if ref in w1 and crps + var in w1:
                d = w1[ref] - w1[crps + var]
                o = np.argsort(d)
                out.update(genes[o[::-1][:N_FAV]].tolist())
                out.update(genes[o[:N_UNFAV]].tolist())
    return out


def pair_design(obs, ds):
    ct_col, pert_col, ctrl = PAIR_COLS[ds]
    ct = obs[ct_col].astype(str).to_numpy()
    pe = obs[pert_col].astype(str).to_numpy()
    rows, A = [], []
    for c in sorted(set(ct)):
        ctrl_idx = np.where((ct == c) & (pe == ctrl))[0]
        if len(ctrl_idx) < MIN_CELLS:
            continue
        for p in sorted(set(pe[ct == c]) - {ctrl}):
            pidx = np.where((ct == c) & (pe == p))[0]
            if len(pidx) < MIN_CELLS:
                continue
            a = np.zeros(len(ct), np.float64)
            a[pidx] = 1.0 / len(pidx)
            a[ctrl_idx] = -1.0 / len(ctrl_idx)
            rows.append(dict(cell_type=c, perturbation=p, n_pert=len(pidx), n_ctrl=len(ctrl_idx)))
            A.append(a)
    return pd.DataFrame(rows), np.vstack(A)


def shift_summary(S_o, S_r, meta):
    out = []
    for i in range(S_o.shape[0]):
        o, r = S_o[i], S_r[i]
        d = dict(meta)
        d["pair"] = i
        d["r_all"] = float(np.corrcoef(o, r)[0, 1])
        for k in TOPS:
            top = np.argsort(-np.abs(o))[:k]
            oo, rr = o[top], r[top]
            d[f"r_top{k}"] = float(np.corrcoef(oo, rr)[0, 1])
            d[f"sign_top{k}"] = float(np.mean(np.sign(oo) == np.sign(rr)))
            d[f"slope_top{k}"] = float(np.dot(oo, rr) / np.dot(oo, oo))
            d[f"mae_top{k}"] = float(np.mean(np.abs(oo - rr)))
        d["norm_ratio"] = float(np.linalg.norm(r) / np.linalg.norm(o))
        out.append(d)
    return out


def main(a):
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    import anndata as ad
    man = pd.read_csv(a.manifest, sep="\t")
    cand_given = json.load(open(a.candidates)) if a.candidates else {}
    for sub in ("fits", "orig", "values", "shifts"):
        os.makedirs(os.path.join(a.out, sub))
    record = dict(manifest=os.path.abspath(a.manifest), manifest_sha256=sha(a.manifest),
                  started=time.strftime("%Y-%m-%dT%H:%M:%S"), anndata=ad.__version__,
                  numpy=np.__version__, K_POS=K_POS, MIN_CELLS=MIN_CELLS, fits=[])
    summary = []
    pair_rows = []
    for ds, sub in man.groupby("dataset", sort=False):
        sub = sub.sort_values(["seed", "method", "variant"])
        d0 = sub.iloc[0]
        o = ad.read_h5ad(os.path.join(d0.decode_dir, "original.h5ad"))
        genes = np.asarray(o.var_names.astype(str))
        cells = list(o.obs_names)
        hc = sha(os.path.join(d0.decode_dir, "cells.tsv"))
        hg = sha(os.path.join(d0.decode_dir, "genes.tsv"))
        assert hc == d0.cells_sha256 and hg == d0.genes_sha256, (ds, "hashes vs manifest")
        Xo = dense(o.X)
        log(f"{ds}: original {Xo.shape} (from {d0.tag})")
        so, Xs_o, Q_o = gene_stats(Xo)
        so32 = {k: v.astype(np.float32) for k, v in so.items()}
        np.savez_compressed(os.path.join(a.out, "orig", f"{ds}.npz"), genes=genes,
                            cells=np.asarray(cells), **so32)
        pair_meta = None
        if ds in a.pair_shift:
            pairs, A = pair_design(o.obs, ds)
            S_o = A @ Xo.astype(np.float64)
            pairs.to_csv(os.path.join(a.out, "shifts", f"{ds}__pairs.tsv"), sep="\t", index=False)
            np.save(os.path.join(a.out, "shifts", f"{ds}__orig.npy"), S_o.astype(np.float32))
            pair_meta = (pairs, A, S_o)
            log(f"{ds}: {len(pairs)} pairs with >= {MIN_CELLS} sampled perturbed cells "
                "and controls")
        obs_keep = {f"obs__{c}": o.obs[c].astype(str).to_numpy() for c in o.obs.columns
                    if o.obs[c].dtype.name in ("category", "object") and o.obs[c].nunique() < 500}
        del o
        w1_s42 = {}
        for _, r in sub.iterrows():
            t0 = time.time()
            for f, h in ((os.path.join(r.decode_dir, "cells.tsv"), r.cells_sha256),
                         (os.path.join(r.decode_dir, "genes.tsv"), r.genes_sha256)):
                assert sha(f) == h, (r.tag, f)
            R = ad.read_h5ad(os.path.join(r.decode_dir, "reconstructed.h5ad"))
            assert list(R.obs_names) == cells, r.tag
            assert np.array_equal(np.asarray(R.var_names.astype(str)), genes), r.tag
            X = dense(R.X)
            del R
            s, Xs, Q = gene_stats(X)
            s["w1"] = w1_sorted(Xs_o, Xs)
            with np.errstate(invalid="ignore"):
                s["w1_pos"] = (np.nanmean(np.abs(Q_o - Q), axis=0) if np.isfinite(Q).any()
                               else np.full(len(genes), np.nan))
            chk = np.nan
            if isinstance(r.score_npy, str) and os.path.exists(r.score_npy):
                ref = np.load(r.score_npy)
                assert ref.shape == s["w1"].shape, (r.tag, "score shape")
                chk = float(np.max(np.abs(ref - s["w1"])))
            key = f"{ds}__{r.method}__s{r.seed}__{r.variant}"
            np.savez_compressed(os.path.join(a.out, "fits", key + ".npz"),
                                **{k: v.astype(np.float32) for k, v in s.items()})
            if pair_meta is not None:
                pairs, A, S_o = pair_meta
                S_r = A @ X.astype(np.float64)
                if r.seed == 42:
                    np.save(os.path.join(a.out, "shifts", key + ".npy"), S_r.astype(np.float32))
                ids = dict(dataset=ds, method=r.method, seed=r.seed, variant=r.variant)
                pair_rows += shift_summary(S_o, S_r, ids)
            if r.seed == 42:
                w1_s42[r.method + ("_renorm" if r.variant == "renorm" else "")] = s["w1"]
            summary.append(dict(dataset=ds, method=r.method, seed=r.seed, variant=r.variant,
                                tag=r.tag, w1_mean=float(s["w1"].mean()), w1_check_maxabs=chk,
                                zf_mean=float(s["zf"].mean()),
                                seconds=round(time.time() - t0, 1)))
            rsha = sha(os.path.join(r.decode_dir, "reconstructed.h5ad"))
            record["fits"].append(dict(key=key, tag=r.tag, decode_dir=r.decode_dir,
                                       reconstructed_sha256=rsha, w1_check_maxabs=chk))
            log(f"{key}: W1 {s['w1'].mean():.6f} (check {chk:.2e}), "
                f"zf {s['zf'].mean():.4f}, {time.time() - t0:.0f}s")
            del X, Xs, Q
        # candidate genes: the given list and a selection from the seed-42 W1 arrays
        cand = set(cand_given.get(ds, [])) | select_candidates(w1_s42, genes)
        cand = [g for g in genes if g in cand]
        if cand:
            gi = np.array([np.where(genes == g)[0][0] for g in cand])
            payload = dict(genes=np.asarray(cand), cells=np.asarray(cells), orig=Xo[:, gi],
                           **obs_keep)
            for _, r in sub[sub.seed == 42].iterrows():
                R = ad.read_h5ad(os.path.join(r.decode_dir, "reconstructed.h5ad"))
                name = r.method + ("_renorm" if r.variant == "renorm" else "")
                payload[f"x__{name}"] = dense(R.X[:, gi])
                del R
            np.savez_compressed(os.path.join(a.out, "values", f"{ds}.npz"), **payload)
            log(f"{ds}: values for {len(cand)} candidate genes")
        del Xo, Xs_o, Q_o
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "summary.tsv"), sep="\t", index=False)
    if pair_rows:
        pd.DataFrame(pair_rows).to_csv(os.path.join(a.out, "shifts", "pair_summary.tsv"),
                                       sep="\t", index=False)
    record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(record, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    open(os.path.join(a.out, "COMPLETE"), "w").write("ok\n")
    log("COMPLETE")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="one row per fit (see the module docstring)")
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--candidates", default=None,
                    help="JSON {dataset: [genes]} of genes whose values to keep")
    ap.add_argument("--pair-shift", nargs="*", default=[],
                    help="datasets for the per-pair shift analysis")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
