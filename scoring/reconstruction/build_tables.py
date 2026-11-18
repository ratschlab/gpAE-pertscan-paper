"""Reconstruction tables from the score folders of score_reconstruction.py.

Reads every <scores-dir>/<tag>/COMPLETE.json (one decoded fit each; the dataset, method and seed
are in the file) and, if --decode-dir is given, the decode record <decode-dir>/<tag>/COMPLETE.json
(latent replay error, checkpoint sha256, and for a renormalised CRPS fit the per-cell sums before
renormalising). Writes into --out-dir:
- reconstruction_by_fit.tsv: one row per fit: the eight metrics (W1 mean and median, per-cell
  Pearson r, ICC(A,1), ICC(3,1), Mantel r, kNN Jaccard, energy distance), the cell and gene
  hashes of the decoded subset, the method class (A = count models, B = CRPS-class models,
  C = MSE-AE);
- reconstruction_summary.tsv: per dataset and method, mean, s.d. (ddof 1), median, min and max
  of every metric over the fits (seeds);
- cell_gene_hash_check.tsv: the number of distinct cell and gene hashes per dataset (1 when every
  method decoded the same cells and genes);
- crps_renorm_by_fit.tsv, crps_renorm_summary.tsv: when renormalised CRPS fits are present (tags
  ending in __renorm, from crps_renorm.py), each metric before (raw) and after (renorm) and the
  difference.
Numbers are written with 6 significant digits (Fig. 6c, Supplementary Tables 12 and 13).

Example:
  python -m scoring.reconstruction.build_tables --scores-dir scores --decode-dir decode \\
      --out-dir tables/reconstruction
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METRICS = ["wasserstein_all", "wasserstein_median", "mean_pearson_nonzero_genes", "icc_a1",
           "icc_31", "mantel_r", "knn_jaccard", "energy_distance"]
LABEL = {"wasserstein_all": "W1_mean", "wasserstein_median": "W1_median",
         "mean_pearson_nonzero_genes": "pearson_r_cell", "icc_a1": "ICC_A1", "icc_31": "ICC_3_1",
         "mantel_r": "mantel_r", "knn_jaccard": "knn_jaccard", "energy_distance": "energy"}
DS_ORDER = ["replogle_essential", "frangieh", "shi", "santinha", "replogle_genome_wide",
            "k562", "shi_D", "k562_gwps"]           # the last three: labels in stored scores
M_ORDER = ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "MSE-AE", "scVI-NB", "scVI-ZINB",
           "ContrastiveVI", "ContrastiveVI+", "contrastiveVI+", "PCA"]
CLASS = {"gpAE-NB": "A", "NB-VAE": "A", "scVI-NB": "A", "scVI-ZINB": "A", "ContrastiveVI": "A",
         "ContrastiveVI+": "A", "contrastiveVI+": "A", "gpAE-CRPS": "B", "CRPS": "B",
         "MSE-AE": "C"}


def jl(p):
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except json.JSONDecodeError:
        return None


def order(df):
    df = df.copy()
    df["_d"] = df.dataset.map({d: i for i, d in enumerate(DS_ORDER)})
    df["_m"] = df.method.map({d: i for i, d in enumerate(M_ORDER)})
    by = ["_d", "_m"] + (["seed"] if "seed" in df.columns else [])
    return df.sort_values(by).drop(columns=["_d", "_m"])


def summary(df):
    """Mean, s.d., median, min, max of every metric per (dataset, method)."""
    rows = []
    for (ds, m), g in df.groupby(["dataset", "method"]):
        d = dict(dataset=ds, method=m, cls=CLASS.get(m), n_fits=len(g),
                 seeds=",".join(str(s) for s in sorted(g.seed)))
        for k in METRICS:
            v = g[k].astype(float).to_numpy()
            d[f"{LABEL[k]}_mean"] = v.mean()
            d[f"{LABEL[k]}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
            d[f"{LABEL[k]}_median"] = np.median(v)
            d[f"{LABEL[k]}_min"] = v.min()
            d[f"{LABEL[k]}_max"] = v.max()
        rows.append(d)
    s = pd.DataFrame(rows)
    s["_d"] = s.dataset.map({d: i for i, d in enumerate(DS_ORDER)})
    s["_m"] = s.method.map({d: i for i, d in enumerate(M_ORDER)})
    return s.sort_values(["_d", "_m"]).drop(columns=["_d", "_m"])


def summarize_columns(df, cols, keys=("dataset", "method")):
    """The same statistics for any list of columns (NaN values left out)."""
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


def read_fits(scores_dir, decode_dir=None):
    fits, renorm = [], []
    for f in sorted(glob.glob(os.path.join(scores_dir, "*", "COMPLETE.json"))):
        tag = os.path.basename(os.path.dirname(f))
        sc = jl(f)
        dc = (jl(os.path.join(decode_dir, tag, "COMPLETE.json")) if decode_dir else None) or {}
        d = dict(dataset=sc["dataset"], method=sc["method"], seed=int(sc["seed"]),
                 cls=CLASS.get(sc["method"]), n_cells=sc["n_cells"], n_genes=sc["n_genes"],
                 **{m: sc[m] for m in METRICS},
                 latent_replay_max_abs_error=dc.get("latent_replay_max_abs_error"),
                 cells_sha256=sc["cells_sha256"], genes_sha256=sc["genes_sha256"],
                 checkpoint_sha256=dc.get("checkpoint_sha256"), tag=tag)
        if tag.endswith("__renorm"):
            if "renorm" in dc:
                d["renorm"] = dc["renorm"]
            renorm.append(d)
        else:
            fits.append(d)
    return fits, renorm


def renorm_table(df, renorm):
    rows = []
    for s in renorm:
        o = df[(df.dataset == s["dataset"]) & (df.method == s["method"]) & (df.seed == s["seed"])]
        if not len(o):
            continue
        o = o.iloc[0]
        assert s["cells_sha256"] == o.cells_sha256
        d = dict(dataset=s["dataset"], method=s["method"], seed=s["seed"], tag=s["tag"])
        if "renorm" in s:
            r = s["renorm"]
            d.update(sum_expm1_before_min=r["sum_expm1_before"]["min"],
                     sum_expm1_before_median=r["sum_expm1_before"]["median"],
                     sum_expm1_before_max=r["sum_expm1_before"]["max"],
                     original_sum_expm1_min=r["original_sum_expm1"]["min"],
                     original_sum_expm1_max=r["original_sum_expm1"]["max"])
        for m in METRICS:
            d[f"{LABEL[m]}_raw"] = float(o[m])
            d[f"{LABEL[m]}_renorm"] = float(s[m])
            d[f"{LABEL[m]}_delta"] = float(s[m]) - float(o[m])
        rows.append(d)
    return order(pd.DataFrame(rows)) if rows else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scores-dir", required=True,
                    help="folder of score folders (<tag>/COMPLETE.json)")
    ap.add_argument("--decode-dir", default=None,
                    help="folder of decode folders (<tag>/COMPLETE.json), for the decode record")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    fits, renorm = read_fits(a.scores_dir, a.decode_dir)
    if not fits:
        raise SystemExit(f"no score folders under {a.scores_dir}")
    os.makedirs(a.out_dir, exist_ok=True)
    df = order(pd.DataFrame(fits))
    dup = df.duplicated(["dataset", "method", "seed"], keep=False)
    if dup.any():
        raise SystemExit("two fits of the same dataset, method and seed:\n"
                         + df[dup][["dataset", "method", "seed", "tag"]].to_string())
    df.to_csv(os.path.join(a.out_dir, "reconstruction_by_fit.tsv"), sep="\t", index=False,
              float_format="%.6g")
    df.groupby("dataset")[["cells_sha256", "genes_sha256"]].nunique().to_csv(
        os.path.join(a.out_dir, "cell_gene_hash_check.tsv"), sep="\t")
    summary(df).to_csv(os.path.join(a.out_dir, "reconstruction_summary.tsv"), sep="\t",
                       index=False, float_format="%.6g")
    rn = renorm_table(df, renorm)
    if rn is not None:
        rn.to_csv(os.path.join(a.out_dir, "crps_renorm_by_fit.tsv"), sep="\t", index=False,
                  float_format="%.6g")
        cols = [f"{LABEL[m]}_{k}" for m in METRICS for k in ("raw", "renorm")]
        summarize_columns(rn, cols).to_csv(os.path.join(a.out_dir, "crps_renorm_summary.tsv"),
                                           sep="\t", index=False, float_format="%.6g")
    print(f"[reconstruction] {len(df)} fits, {len(renorm)} renormalised fits -> {a.out_dir}")


if __name__ == "__main__":
    main()
