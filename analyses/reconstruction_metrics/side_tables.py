"""Side tables of the reconstruction benchmark, which back choices the paper describes
(renormalising CRPS-class draws; the size of W1 against its sampling floor).

No number of the paper depends on them. Outputs in --out-dir, numbers to 6 significant digits:
  top_weighted_w1_{by_fit,summary}.tsv: per fit and summarised over fits, the scorer's per-gene W1
      averaged over all genes, over the 5%, 10% and 25% of genes with the largest gpAE gene weight
      of the dataset and over the other 90%
  top_weighted_gene_sets.tsv: size, boundary weights, ties and W1 floor of these gene sets
  crps_renorm_top_weighted_{by_fit,summary}.tsv: the top-10% W1 of each CRPS-class fit on its raw
      and on its CP10K-renormalised draws
  crps_vs_counts_pairs.tsv: cross-seed fit pairs (5 x 5) in which a CRPS-class fit (raw or CP10K
      draws) beats each count model
  w1_floor.tsv: each dataset's W1 sampling floor (w1_floor.py) and its share of the methods' W1
The top sets follow the scorer's rule: the last int(G * share) genes of np.argsort(weights).

Inputs: --tables, reconstruction_by_fit.tsv and crps_renorm_by_fit.tsv
(scoring/reconstruction/build_tables.py); --scores-dir, <tag>/wasserstein_per_gene.npy;
--decode-dir, <tag>/genes.tsv (the gene order); --weights-dir, <dataset>_recon_weights_u.npy (the
gpAE gene weights in the decode's gene order) and <dataset>_gene_weights_u_genes.csv (a check);
--floor-dir (optional), w1_floor.py's <dataset>.json and <dataset>_pergene_{ctrl,cohort10k}.npy.

Example:
    python -m analyses.reconstruction_metrics.side_tables --tables recon/tables \\
        --scores-dir recon/scores --decode-dir recon/decode --weights-dir weights \\
        --floor-dir floor --out-dir recon/side_tables
"""
import argparse
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

METRICS = ["wasserstein_all", "wasserstein_median", "mean_pearson_nonzero_genes", "icc_a1",
           "icc_31", "mantel_r", "knn_jaccard", "energy_distance"]
LABEL = {"wasserstein_all": "W1_mean", "wasserstein_median": "W1_median",
         "mean_pearson_nonzero_genes": "pearson_r_cell", "icc_a1": "ICC_A1", "icc_31": "ICC_3_1",
         "mantel_r": "mantel_r", "knn_jaccard": "knn_jaccard", "energy_distance": "energy"}
DS_ORDER = ["replogle_essential", "k562", "frangieh", "shi", "shi_D", "santinha",
            "replogle_genome_wide", "gwps"]
M_ORDER = ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "MSE-AE", "scVI-NB", "scVI-ZINB",
           "ContrastiveVI", "ContrastiveVI+", "contrastiveVI+"]
SHARES = (0.05, 0.10, 0.25)
COUNT_MODELS = ("NB-VAE", "gpAE-NB", "scVI-NB", "scVI-ZINB", "ContrastiveVI")
LOWER_BETTER = {"W1_mean", "W1_median", "energy"}


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def order(df):
    df = df.copy()
    df["_d"] = df.dataset.map({d: i for i, d in enumerate(DS_ORDER)})
    df["_m"] = df.method.map({d: i for i, d in enumerate(M_ORDER)})
    by = ["_d", "_m"] + (["seed"] if "seed" in df.columns else [])
    return df.sort_values(by).drop(columns=["_d", "_m"])


def summarize(df, cols, keys=("dataset", "method")):
    """Mean, s.d., median, min and max of each column per dataset and method."""
    rows = []
    for k, g in df.groupby(list(keys)):
        d = dict(zip(keys, k), n_fits=len(g), seeds=",".join(str(s) for s in sorted(g.seed)))
        for c in cols:
            v = g[c].astype(float).dropna().to_numpy()
            if not len(v):
                continue
            d[f"{c}_mean"], d[f"{c}_sd"] = v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan)
            d[f"{c}_median"], d[f"{c}_min"], d[f"{c}_max"] = np.median(v), v.min(), v.max()
        rows.append(d)
    return order(pd.DataFrame(rows))


def dataset_genes(ds, fits, decode_dir):
    """The dataset's gene order: genes.tsv of a decode whose sha256 is the dataset's genes hash."""
    h = fits[fits.dataset == ds].genes_sha256.unique()
    assert len(h) == 1, (ds, "fits on different genes")
    for tag in fits[fits.dataset == ds].tag:
        p = os.path.join(decode_dir, tag, "genes.tsv")
        if os.path.exists(p) and sha_file(p) == h[0]:
            return pd.read_csv(p, header=None)[0].astype(str).to_numpy()
    raise SystemExit(f"no genes.tsv with the {ds} genes hash under {decode_dir}")


def gene_weights(ds, genes, weights_dir):
    w = np.load(os.path.join(weights_dir, f"{ds}_recon_weights_u.npy")).astype(np.float64)
    assert len(w) == len(genes), (ds, len(w), len(genes))
    named = pd.read_csv(os.path.join(weights_dir, f"{ds}_gene_weights_u_genes.csv"))
    pos = pd.Index(genes).get_indexer(named.gene.astype(str))
    assert (pos >= 0).all()
    assert np.allclose(w[pos], named.weight.to_numpy(), rtol=1e-5, atol=1e-4), \
        f"{ds}: weights and gene order differ"
    return w


def per_gene_w1(scores_dir, tag):
    return np.load(os.path.join(scores_dir, tag, "wasserstein_per_gene.npy"))


def top_weighted(fits, scores_dir, decode_dir, weights_dir, floor_dir):
    """The top-weighted W1 tables and the gene sets."""
    rows, sets, floors = [], {}, {}
    for ds in fits.dataset.unique():
        w = gene_weights(ds, dataset_genes(ds, fits, decode_dir), weights_dir)
        srt = np.argsort(w)                          # the scorer's rule
        sets[ds] = {}
        for share in SHARES:
            n = max(1, int(len(w) * share))
            thr, below = w[srt[-n]], w[srt[-n - 1]]
            sets[ds][share] = dict(idx=srt[-n:], n=n, w_min_in=float(thr), w_max_out=float(below),
                                   boundary_tie=bool(thr == below),
                                   n_at_wmax=int((w >= w.max() - 1e-3).sum()))
        for kind in ("ctrl", "cohort10k"):
            f = os.path.join(floor_dir, f"{ds}_pergene_{kind}.npy") if floor_dir else ""
            if floor_dir and os.path.exists(f):
                floors[(ds, kind)] = np.load(f)
    for r in fits.itertuples():
        pg = per_gene_w1(scores_dir, r.tag)
        d = dict(dataset=r.dataset, method=r.method, seed=r.seed, cls=r.cls,
                 W1_all=float(pg.mean()))
        assert abs(d["W1_all"] - float(r.wasserstein_all)) < 1e-6, (r.dataset, r.method, r.seed)
        mask10 = np.zeros(len(pg), bool)
        for share in SHARES:
            s = sets[r.dataset][share]
            d[f"W1_top{int(share * 100)}pct"] = float(pg[s["idx"]].mean())
            if share == 0.10:
                mask10[s["idx"]] = True
        d["W1_rest90pct"] = float(pg[~mask10].mean())
        d["ratio_top10_to_all"] = d["W1_top10pct"] / d["W1_all"]
        rows.append(d)
    out = order(pd.DataFrame(rows))
    summ = summarize(out, ["W1_all", "W1_top5pct", "W1_top10pct", "W1_top25pct", "W1_rest90pct",
                           "ratio_top10_to_all"])
    gs = []
    for ds, v in sets.items():
        for share, s in v.items():
            d = dict(dataset=ds, pct=share, n_genes_top=s["n"], weight_min_in_set=s["w_min_in"],
                     weight_max_outside=s["w_max_out"], boundary_tie=s["boundary_tie"],
                     n_genes_at_wmax=s["n_at_wmax"])
            for kind in ("ctrl", "cohort10k"):
                if (ds, kind) in floors:
                    f = floors[(ds, kind)]
                    d[f"floor_{kind}_all"] = float(f.mean())
                    d[f"floor_{kind}_top"] = float(f[s["idx"]].mean())
            gs.append(d)
    return out, summ, pd.DataFrame(gs), sets


def renorm_top_weighted(ren, tw, sets, scores_dir):
    """Top-10% W1 of every CP10K-renormalised CRPS-class fit, with the raw draws' value."""
    rows = []
    for r in ren.itertuples():
        pg = per_gene_w1(scores_dir, r.tag)
        q = tw[(tw.dataset == r.dataset) & (tw.method == r.method) & (tw.seed == r.seed)]
        rows.append(dict(dataset=r.dataset, method=r.method, seed=r.seed, tag=r.tag,
                         W1_top10pct_raw=float(q.W1_top10pct.iloc[0]) if len(q) else np.nan,
                         W1_top10pct_renorm=float(pg[sets[r.dataset][0.10]["idx"]].mean())))
    out = order(pd.DataFrame(rows))
    return out, summarize(out, ["W1_top10pct_raw", "W1_top10pct_renorm"])


def crps_vs_counts(fits, ren):
    """Cross-seed tallies of CRPS-class fits (raw and CP10K) against each count model."""
    tal = []
    for ds in ren.dataset.unique():
        for bm in ("CRPS", "gpAE-CRPS"):
            b = ren[(ren.dataset == ds) & (ren.method == bm)]
            if not len(b):
                continue
            for am in COUNT_MODELS:
                a = fits[(fits.dataset == ds) & (fits.method == am)]
                if not len(a):
                    continue
                d = dict(dataset=ds, crps_method=bm, vs=am, n_crps=len(b), n_vs=len(a))
                for m in ("wasserstein_all", "wasserstein_median", "energy_distance",
                          "mean_pearson_nonzero_genes", "icc_31", "mantel_r", "knn_jaccard"):
                    L = LABEL[m]
                    for kind in ("raw", "renorm"):
                        bv = b[f"{L}_{kind}"].to_numpy()[:, None]
                        av = a[m].astype(float).to_numpy()[None, :]
                        win = (bv < av) if L in LOWER_BETTER else (bv > av)
                        d[f"{L}_{kind}_crps_better"] = f"{int(win.sum())}/{win.size}"
                    d[f"{L}_median_crps_raw"] = float(np.median(b[f"{L}_raw"]))
                    d[f"{L}_median_crps_renorm"] = float(np.median(b[f"{L}_renorm"]))
                    d[f"{L}_median_vs"] = float(np.median(a[m].astype(float)))
                tal.append(d)
    return pd.DataFrame(tal)


def floor_table(fits, floor_dir):
    """w1_floor.py's summaries, with the cohort floor as a share of each method's median W1."""
    rows = []
    for f in sorted(glob.glob(os.path.join(floor_dir, "*.json"))):
        s = json.load(open(f))
        ds = s["dataset"]
        c = s["ctrl_split"]
        at_m = c["ladder"][str(c["m_half"])]
        d = dict(dataset=ds, n_cohort=s["n_cohort"], n_ctrl=s["n_ctrl"], m_half=c["m_half"],
                 floor_ctrl_W1_mean_at_m=at_m["W1_mean"],
                 floor_ctrl_W1_median_at_m=at_m["W1_median"],
                 loglog_slope=c["loglog_slope"], floor_ctrl_extrap10k_fitted=c["extrap_10k_fitted"],
                 floor_ctrl_extrap10k_sqrt=c["extrap_10k_sqrt"],
                 floor_cohort10k_W1_mean=s["cohort_10k_split"]["W1_mean"],
                 floor_cohort10k_W1_mean_sd=s["cohort_10k_split"]["W1_mean_sd"],
                 floor_cohort10k_W1_median=s["cohort_10k_split"]["W1_median"])
        g = fits[fits.dataset == ds]
        for m in ("NB-VAE", "gpAE-NB", "CRPS", "gpAE-CRPS", "scVI-NB", "scVI-ZINB"):
            v = g[g.method == m].wasserstein_all.astype(float)
            if len(v):
                d[f"median_W1_{m}"] = float(np.median(v))
                d[f"cohort10k_floor_pct_of_{m}"] = \
                    100 * d["floor_cohort10k_W1_mean"] / float(np.median(v))
        rows.append(d)
    out = pd.DataFrame(rows)
    out["_d"] = out.dataset.map({d: i for i, d in enumerate(DS_ORDER)})
    return out.sort_values("_d").drop(columns="_d")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", required=True,
                    help="folder with reconstruction_by_fit.tsv and crps_renorm_by_fit.tsv")
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--decode-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--floor-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    fits = pd.read_csv(os.path.join(a.tables, "reconstruction_by_fit.tsv"), sep="\t")
    ren = pd.read_csv(os.path.join(a.tables, "crps_renorm_by_fit.tsv"), sep="\t")

    def write(t, name):
        t.to_csv(os.path.join(a.out_dir, name), sep="\t", index=False, float_format="%.6g")
    tw, tw_summary, gene_sets, sets = top_weighted(fits, a.scores_dir, a.decode_dir, a.weights_dir,
                                                   a.floor_dir)
    write(tw, "top_weighted_w1_by_fit.tsv")
    write(tw_summary, "top_weighted_w1_summary.tsv")
    write(gene_sets, "top_weighted_gene_sets.tsv")
    rtw, rtw_summary = renorm_top_weighted(ren, tw, sets, a.scores_dir)
    write(rtw, "crps_renorm_top_weighted_by_fit.tsv")
    write(rtw_summary, "crps_renorm_top_weighted_summary.tsv")
    write(crps_vs_counts(fits, ren), "crps_vs_counts_pairs.tsv")
    if a.floor_dir:
        write(floor_table(fits, a.floor_dir), "w1_floor.tsv")
    print(f"top-weighted rows {len(tw)}; CP10K rows {len(rtw)} -> {a.out_dir}")


if __name__ == "__main__":
    main()
