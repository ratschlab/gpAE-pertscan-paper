"""Per-gene extraction from the Santinha seed-42 reconstructions (Fig. 6a, 6d, 6e).

Reads the decodes of the reconstruction benchmark (scoring/reconstruction/; one predictive draw of
every fit on the same uniform 10,000 cells) read-only, and writes small per-gene tables:
  w1_<fit>.npy           the scorer's per-gene W1 (float32), checked against a recomputation
  quantiles_<fit>.npy    101 quantiles (levels 0, 0.01, ..., 1) of every gene; also of the original
  gene_stats.tsv         per gene: mean, variance and detection (10,000 cells, cohort), mean counts
  gof_<fit>_<cells>.tsv  NB goodness of fit of each --nb-fits fit on the 10,000 cells and on the
                         cohort: KS distance D of randomised PIT values from Uniform(0, 1), its p
                         and BH q, residual moments, zero fractions, mean squared Pearson residual
  theta_<fit>.npy        the NB fit's per-gene dispersion
  values_selected.npz    per-cell values (counts, original, every fit, NB means) of the candidate
                         genes (--genes) and of rule-based selections
NB goodness of fit: mu = the decoder mean at the posterior-mean latent with the observed library,
theta = the gene's dispersion and u = F(y - 1) + V * P(y) per count y, with V ~ Uniform(0, 1)
(numpy default_rng(0), genes in chunks of 400). The model is re-encoded from the training counts,
and its latent must equal the latent the decode used (tolerance 2e-4).

Each --fit is NAME=DECODE_DIR@SCORE_DIR; the decode's COMPLETE.json names the fit's training data,
latent, checkpoint and config. Output in --out (refuses to overwrite): the files above,
MANIFEST.json and COMPLETE.

Example:
    python -m analyses.santinha_gene_recon.extract_genes --out extract/ \\
        --genes analyses/santinha_gene_recon/candidate_genes.txt --nb-fits gpAE-NB NB-VAE \\
        --fit gpAE-NB=recon/decode/santinha__gpae_nb__s42@recon/scores/santinha__gpae_nb__s42 ...
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

QLEVELS = np.linspace(0.0, 1.0, 101)
QQ_GENES = ["Lncpint", "Cdh6", "Sh3bgrl2"]     # Fig. 6a (high, moderate, low mean expression)
E_GENES = ["Pcdh15", "A230006K03Rik"]          # Fig. 6e
MIN_DETECT = 0.02
GOF_SEED, GOF_CHUNK = 0, 400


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


def zinb_gof(counts, mu, theta, pi, seed=GOF_SEED, chunk=GOF_CHUNK):
    """Randomised-PIT goodness of fit of a zero-inflated NB per gene (pi = 0: the NB)."""
    from scipy.stats import nbinom, kstwobign
    from scipy.special import ndtri
    n, G = counts.shape
    rng = np.random.default_rng(seed)
    D = np.empty(G, np.float32)
    ks_p = np.empty(G, np.float32)
    r_mean = np.empty(G, np.float32)
    r_var = np.empty(G, np.float32)
    obs0 = np.empty(G, np.float32)
    exp0 = np.empty(G, np.float32)
    disp_fit = np.empty(G, np.float32)
    idx0 = np.arange(0, n) / n
    idx1 = np.arange(1, n + 1) / n
    for s in range(0, G, chunk):
        e = min(s + chunk, G)
        y = counts[:, s:e]
        m = np.clip(mu[:, s:e], 1e-8, None)
        th = np.clip(theta[:, s:e], 1e-6, None)
        z = np.clip(pi[:, s:e], 0.0, 1 - 1e-7)
        p = th / (th + m)
        nb0 = np.power(p, th)
        F_nb_below = np.where(y > 0, nbinom.cdf(y - 1, th, p), 0.0)
        pmf_nb_y = nbinom.pmf(y, th, p)
        Fz_below = np.where(y > 0, z + (1 - z) * F_nb_below, 0.0)
        pz_y = np.where(y == 0, z + (1 - z) * nb0, (1 - z) * pmf_nb_y)
        V = rng.random(y.shape, dtype=np.float32)
        u = np.clip(Fz_below + V * pz_y, 1e-7, 1 - 1e-7)
        us = np.sort(u, axis=0)
        D[s:e] = np.maximum((idx1[:, None] - us).max(0), (us - idx0[:, None]).max(0))
        ks_p[s:e] = kstwobign.sf(np.sqrt(n) * D[s:e])
        r = ndtri(u)
        r_mean[s:e] = r.mean(0)
        r_var[s:e] = r.var(0)
        obs0[s:e] = (y == 0).mean(0)
        exp0[s:e] = (z + (1 - z) * nb0).mean(0)
        mean_z = (1 - z) * m
        var_z = (1 - z) * m * (1 + m * (z + 1.0 / th))
        pear = (y - mean_z) / np.sqrt(np.clip(var_z, 1e-8, None))
        disp_fit[s:e] = (pear ** 2).mean(0)
        if s % 2000 == 0:
            log(f"  gof genes {s}/{G}")
    return dict(D_ks=D, ks_p=ks_p, resid_mean=r_mean, resid_var=r_var, obs0=obs0, exp0=exp0,
                disp_fit=disp_fit)


def bh_fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = (p[order] * n) / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[order][::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def nb_params(model, counts, batch=4096):
    """Decoder mean at the posterior-mean latent with the observed library, the per-gene dispersion,
    and the latent, for a gpAE NB model."""
    import torch
    n, G = counts.shape
    mu = np.empty((n, G), np.float32)
    theta = None
    lat = np.empty((n, model.latent_dim), np.float32)
    with torch.no_grad():
        for s in range(0, n, batch):
            e = min(s + batch, n)
            xb = torch.from_numpy(counts[s:e]).float()
            bi = torch.zeros(xb.shape[0], 1, dtype=torch.long)
            inf = model.vae.inference(xb, bi)
            gen = model.vae.generative(inf["qz"].loc, inf["library"], bi)
            px = gen["px"]
            mu[s:e] = px.mean.float().numpy()
            lat[s:e] = inf["qz"].loc.float().numpy()
            th = px.theta
            if th.dim() == 2:
                th = th[0]
            th = th.float().numpy()
            assert theta is None or np.array_equal(theta, th), "theta is not gene-wise"
            theta = th
    return mu, theta, lat


def parse_fits(specs):
    """NAME=DECODE_DIR@SCORE_DIR -> {name: (decode dir, score dir)}"""
    out = {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        dec, sco = rest.split("@", 1)
        out[name] = (Path(dec), Path(sco))
    return out


def main(a):
    t0 = time.time()
    fits = parse_fits(a.fit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(started=time.ctime(), python=sys.version.split()[0], inputs={}, notes=[])
    import anndata as ad
    import torch
    import yaml
    from gpae.utils.loading import load_model
    from scoring.evaluate import compute_1d_wasserstein_per_gene
    torch.set_num_threads(a.threads)
    manifest["versions"] = dict(numpy=np.__version__, anndata=ad.__version__,
                                torch=torch.__version__,
                                pandas=pd.__version__)

    # ---------------- per-fit arrays, all on the same 10,000 cells
    comp = {k: json.loads((d / "COMPLETE.json").read_text()) for k, (d, _) in fits.items()}
    cells = genes = None
    X = {}
    for k, (d, _) in fits.items():
        c = comp[k]
        cl = [line.rstrip("\n") for line in open(d / "cells.tsv")]
        gl = [line.rstrip("\n") for line in open(d / "genes.tsv")]
        if a.expect_cells:
            assert sha(d / "cells.tsv") == a.expect_cells, k
            assert sha(d / "genes.tsv") == a.expect_genes, k
        if cells is None:
            cells, genes = cl, gl
        assert cl == cells and gl == genes, k
        rec_sha = sha(d / "reconstructed.h5ad")
        if "reconstruction_sha256" in c:
            assert rec_sha == c["reconstruction_sha256"], (k, "reconstruction sha")
        else:
            manifest["notes"].append(f"{k}: COMPLETE.json has no reconstruction_sha256 "
                                     "(renormalised decode)")
        r = ad.read_h5ad(d / "reconstructed.h5ad")
        assert list(r.obs_names) == cells and list(r.var_names) == genes, k
        X[k] = dense(r.X)
        assert np.isfinite(X[k]).all()
        if "orig" not in X:
            osha = sha(d / "original.h5ad")
            assert osha == c["original_sha256"], (k, "original sha")
            o = ad.read_h5ad(d / "original.h5ad")
            assert list(o.obs_names) == cells and list(o.var_names) == genes
            X["orig"] = dense(o.X)
            obs = o.obs.copy()
            manifest["inputs"]["original"] = dict(path=str(d / "original.h5ad"), sha256=osha)
        manifest["inputs"][k] = dict(decode=str(d), sha256=rec_sha, readout=c.get("readout"),
                                     checkpoint=c.get("run", {}).get("checkpoint"))
        log(f"loaded {k}: {X[k].shape}")
    G = len(genes)
    xo = X["orig"]

    # ---------------- W1: recompute and compare with the scorer's saved arrays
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
    log("W1 check passed")

    # ---------------- per-gene statistics and quantiles
    gs = pd.DataFrame(dict(gene=genes, mean_lognorm=xo.mean(0), var_lognorm=xo.var(0),
                           detect_frac=(xo > 0).mean(0)))
    np.save(out / "quantiles_orig.npy", np.quantile(xo, QLEVELS, axis=0).astype(np.float32))
    for k in fits:
        np.save(out / f"quantiles_{k}.npy", np.quantile(X[k], QLEVELS, axis=0).astype(np.float32))
    log("quantiles saved")

    # ---------------- counts of the same cells (training data), and of the whole cohort
    c0 = comp[a.nb_fits[0]]
    data_path = a.data or c0["run"]["data"]
    md5 = sha(data_path, "md5")
    assert md5 == c0["input_md5"], ("data md5", md5)
    manifest["inputs"]["data"] = dict(path=data_path, md5=md5)
    log("reading data file", data_path)
    data = ad.read_h5ad(data_path)
    assert data.obs_names.is_unique and list(data.var_names) == genes, "data genes != decode genes"
    # the cohort the decode sampled from (cell order)
    coh = ad.read_h5ad(c0["run"]["latent"], backed="r")
    cohort = list(coh.obs_names)
    coh.file.close()
    manifest["inputs"]["cohort_latent"] = dict(path=c0["run"]["latent"], n=len(cohort))
    pos10 = data.obs_names.get_indexer(cells)
    assert (pos10 >= 0).all()
    posC = data.obs_names.get_indexer(cohort)
    assert (posC >= 0).all()
    cnt10 = dense(data.layers["counts"][pos10])
    lib = cnt10.sum(1, keepdims=True)
    # the counts must give the decode's original
    xchk = np.log1p(cnt10 / np.clip(lib, 1, None) * 1e4)
    dmax = float(np.max(np.abs(xchk - xo)))
    manifest["counts_vs_original_max_abs_diff"] = dmax
    assert dmax < 1e-3, ("counts do not reproduce original X", dmax)
    gs["detect_frac_counts"] = (cnt10 > 0).mean(0)
    gs["mean_counts"] = cnt10.mean(0)
    xC = data.X[posC]
    gs["mean_lognorm_cohort"] = np.asarray(xC.mean(0)).ravel()
    cntC = dense(data.layers["counts"][posC])
    gs["detect_frac_cohort"] = (cntC > 0).mean(0)
    del xC
    log(f"counts: 10k {cnt10.shape}, cohort {cntC.shape}; counts->X max diff {dmax:.2e}")

    # ---------------- NB goodness of fit, each NB fit, on the 10,000 cells and on the cohort
    mu10 = {}
    for name in a.nb_fits:
        c = comp[name]
        run = c["run"]
        ck_sha = sha(run["checkpoint"])
        assert ck_sha == c["checkpoint_sha256"], (name, "checkpoint sha")
        cfg = yaml.safe_load(Path(run["config"]).read_text())
        if run.get("config_sha256"):
            assert sha(run["config"]) == run["config_sha256"], (name, "config sha")
        model, _ = load_model(run["checkpoint"], cfg, G, "cpu")
        assert cfg["model"].get("backbone") == "nb_vae", name
        manifest["inputs"][f"{name}_model"] = dict(
            checkpoint=run["checkpoint"], sha256=ck_sha, config=run["config"],
            likelihood=cfg["model"].get("likelihood", "nb"),
            dispersion=cfg["model"].get("dispersion", "gene"))
        # this fit's cohort latent, same cells and order
        cl = ad.read_h5ad(run["latent"], backed="r")
        assert list(cl.obs_names) == cohort, (name, "cohort order differs")
        lat_ref = dense(cl.X)
        cl.file.close()
        cpos = {cn: i for i, cn in enumerate(cohort)}
        for cell_set, cnt in (("10k", cnt10), ("cohort", cntC)):
            log(f"NB parameters {name} on {cell_set} ({cnt.shape[0]} cells)")
            mu, theta, lat = nb_params(model, cnt)
            ref = lat_ref[[cpos[cn] for cn in cells]] if cell_set == "10k" else lat_ref
            err = float(np.max(np.abs(lat - ref)))
            manifest[f"latent_replay_{name}_{cell_set}"] = err
            assert np.allclose(lat, ref, rtol=2e-4, atol=2e-4), \
                (name, cell_set, "latent replay", err)
            if cell_set == "10k":
                mu10[name] = mu
                np.save(out / f"theta_{name}.npy", theta)
            th_full = np.broadcast_to(theta[None, :], cnt.shape)
            pi0 = np.broadcast_to(np.float32(0.0), cnt.shape)       # NB: no zero inflation
            gof = zinb_gof(cnt, mu, th_full, pi0)
            df = pd.DataFrame(dict(gene=genes, detect_frac=(cnt > 0).mean(0), D_ks=gof["D_ks"],
                                   ks_p=gof["ks_p"], ks_q=bh_fdr(gof["ks_p"]),
                                   resid_mean=gof["resid_mean"], resid_var=gof["resid_var"],
                                   obs0_frac=gof["obs0"], exp0_frac=gof["exp0"],
                                   excess_zero=gof["obs0"] - gof["exp0"], disp_fit=gof["disp_fit"],
                                   theta=theta, mean_mu=mu.mean(0)))
            df.to_csv(out / f"gof_{name}_{cell_set}.tsv", sep="\t", index=False)
            log(f"  gof_{name}_{cell_set}.tsv: median D {np.median(gof['D_ks']):.4f}; "
                f"KS rejected (q < .05) {(df.ks_q < 0.05).sum()}/{G}")
            del mu
        del model
    gs.to_csv(out / "gene_stats.tsv", sep="\t", index=False)

    # ---------------- gene selections, and per-cell values for them
    sel = {"qq_genes": QQ_GENES, "e_genes": E_GENES}
    rules = (("rule_qq_10k", gs.mean_lognorm.to_numpy()),
             ("rule_qq_cohort", gs.mean_lognorm_cohort.to_numpy()))
    for lab, mv in rules:
        order = np.argsort(mv)
        # genes at the 98th, 50th and 12th expression percentile
        expr = order[mv[order] > 0]

        def at(f):
            return genes[int(expr[int(round(f * (len(expr) - 1)))])]
        sel[lab] = [at(0.98), at(0.50), at(0.12)]
    w = {k: np.load(out / f"w1_{k}.npy").astype(np.float64) for k in fits}
    elig = gs.detect_frac.to_numpy() >= MIN_DETECT
    for lab, nb, crps in (("weighted", "gpAE-NB", "gpAE-CRPS"), ("unweighted", "NB-VAE", "CRPS")):
        if nb not in w or crps not in w:
            continue
        dW = w[nb] - w[crps]
        idx = np.where(elig)[0]
        o = idx[np.argsort(dW[idx])]
        sel[f"top_crps_fav_{lab}"] = [genes[i] for i in o[::-1][:12]]
        sel[f"top_nb_fav_{lab}"] = [genes[i] for i in o[:12]]
    cand = [line.strip() for line in open(a.genes) if line.strip()]
    allsel = []
    for g in cand + [g for v in sel.values() for g in v]:
        if g in genes and g not in allsel:
            allsel.append(g)
    gidx = np.array([genes.index(g) for g in allsel])
    payload = dict(genes=np.array(allsel), cells=np.array(cells), counts=cnt10[:, gidx],
                   orig=xo[:, gidx])
    for k in fits:
        payload[f"x__{k}"] = X[k][:, gidx]
    for name in mu10:
        payload[f"mu__{name}"] = mu10[name][:, gidx]
    for col in obs.columns:
        if obs[col].dtype.name in ("category", "object") and obs[col].nunique() < 500:
            payload[f"obs__{col}"] = obs[col].astype(str).to_numpy()
    np.savez_compressed(out / "values_selected.npz", **payload)
    manifest["selections"] = sel
    manifest["n_selected_genes"] = len(allsel)
    manifest["elapsed_s"] = time.time() - t0
    manifest["finished"] = time.ctime()
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out / "COMPLETE").write_text("ok\n")
    log(f"done in {manifest['elapsed_s']:.0f} s -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fit", nargs="+", required=True,
                    help="NAME=DECODE_DIR@SCORE_DIR, one per fit")
    ap.add_argument("--nb-fits", nargs="+", default=["gpAE-NB", "NB-VAE"],
                    help="fits that get the NB goodness of fit")
    ap.add_argument("--genes", required=True, help="candidate genes, one per line")
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--data", default=None,
                    help="training data h5ad (default: run.data of the decode record)")
    ap.add_argument("--expect-cells", default=None,
                    help="sha256 of every decode's cells.tsv (optional check)")
    ap.add_argument("--expect-genes", default=None,
                    help="sha256 of every decode's genes.tsv (optional check)")
    ap.add_argument("--threads", type=int, default=8)
    main(ap.parse_args())
