"""Reconstruction fidelity of every method: Fig. 6c, Supplementary Tables 12a-c and 13.

Every fit was decoded on the same uniform 10,000 cells of its dataset with one predictive draw and
scored with the reconstruction scorer (scoring/reconstruction/): per-cell Pearson r, mean and
median per-gene W1, energy distance, Mantel r, kNN Jaccard, ICC(3,1) and ICC(A,1). CRPS-class fits
(gpAE-CRPS, CRPS) are scored on their draws renormalised to 10,000 counts per cell (CP10K) in every
metric. This script summarises the five fits (seeds 42, 1, 2, 3, 4) of each dataset and method.

  Fig. 6c            median, range, mean and s.d. over the five fits; % better than scVI-NB; mean
                     and geometric mean of the dataset medians (the bar)
  Supp. Table 12a-c  the same per dataset, method and metric, with the printed strings and the
                     bold rule (best value at the printed precision, ties bold)
  Supp. Table 13     cross-seed fit pairs (of 25) in which the CRPS-class fit is better (the
                     zero-fraction row: analyses/zero_fraction_mechanism/)
  text_numbers.tsv   the numbers the main text quotes from these tables

Inputs (deposit root, listed in inputs.tsv): the per-fit scores reconstruction_by_fit.tsv and
crps_renorm_by_fit.tsv (Shi, Santinha, Frangieh, Replogle essential; raw and CP10K draws) with
their five-fit summaries reconstruction_summary.tsv and crps_renorm_summary.tsv (read by Fig. 6c);
pca_recon_scores.tsv (PCA, one fit per dataset); genome_wide/<fit>/COMPLETE.json (the scorer's
record of each Replogle genome-wide fit); and reconstruction_by_fit_97.csv, an upstream table that
the per-fit table is checked against (the code that made it is not in this repository).

Example (from the repository root):
    python -m analyses.reconstruction_metrics.summarise --inputs <deposit root> --out-dir out/recon
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
D = "analyses/reconstruction_metrics/"
BY_FIT, RENORM_BY_FIT = D + "reconstruction_by_fit.tsv", D + "crps_renorm_by_fit.tsv"
SUMMARY, RENORM_SUMMARY = D + "reconstruction_summary.tsv", D + "crps_renorm_summary.tsv"
UPSTREAM, PCA_SCORES = D + "reconstruction_by_fit_97.csv", D + "pca_recon_scores.tsv"
GENOME_WIDE = D + "genome_wide/*/COMPLETE.json"

# data keys of the score tables -> dataset keys of this repository and names in the paper
FOUR = ["shi_D", "santinha", "frangieh", "k562"]
GW = "gwps"
FIVE = FOUR + [GW]
DS_KEY = {"shi_D": "shi", "santinha": "santinha", "frangieh": "frangieh",
          "k562": "replogle_essential", GW: "replogle_genome_wide"}
DS_NAME = {"shi_D": "Shi", "santinha": "Santinha", "frangieh": "Frangieh",
           "k562": "Replogle essential", GW: "Replogle genome-wide"}
SEEDS = [42, 1, 2, 3, 4]
CRPS_CLASS = {"gpAE-CRPS", "CRPS"}
CP10K = "CP10K-renormalised CRPS draws"
# the scorer's readout of a CP10K-renormalised decode
RENORM_MARK = "RENORMALISED post hoc to CP10K"

# metric key -> (column of the scorer and the per-fit table, column stem of the summaries and of
# the CP10K tables, lower is better)
METRICS = {"pearson": ("mean_pearson_nonzero_genes", "pearson_r_cell", False),
           "w1": ("wasserstein_all", "W1_mean", True),
           "energy": ("energy_distance", "energy", True),
           "mantel": ("mantel_r", "mantel_r", False),
           "knn": ("knn_jaccard", "knn_jaccard", False),
           "icc31": ("icc_31", "ICC_3_1", False),
           "icca1": ("icc_a1", "ICC_A1", False),
           "w1med": ("wasserstein_median", "W1_median", True)}
FIG6C_METRICS = ["pearson", "w1", "energy", "mantel", "knn"]
FIG6C_ROWS = ["gpAE-CRPS", "gpAE-NB", "scVI-NB", "scVI-ZINB", "MSE-AE", "PCA"]    # drawn rows
FIG6C_DRAWN = ["pearson", "w1", "energy"]                                          # drawn metrics
REF = "scVI-NB"
CLOSER_REFS = ["gpAE-NB", "scVI-NB", "scVI-ZINB"]     # the other distributional decoders
PCA_READOUT = "PCA projection (50 PCs, the Fig 4 fit), clipped at 0; one deterministic fit"
READOUT = {"A": "count posterior-predictive (CP10K)", "C": "MSE point decoder"}
GW_READOUT = {"gpAE-NB": READOUT["A"], "NB-VAE": READOUT["A"], "scVI-NB": READOUT["A"],
              "scVI-ZINB": READOUT["A"], "ContrastiveVI": READOUT["A"],
              "contrastiveVI+": READOUT["A"], "gpAE-CRPS": CP10K, "CRPS": CP10K,
              "MSE-AE": READOUT["C"], "PCA": PCA_READOUT}

TABLE_METHODS = ["gpAE-CRPS", "gpAE-NB", "CRPS", "NB-VAE", "scVI-NB", "scVI-ZINB",
                 "ContrastiveVI", "contrastiveVI+", "MSE-AE"]
TABLE_METRIC_NAME = {"pearson": "per-cell Pearson r", "w1": "mean W1", "w1med": "median W1",
                     "energy": "energy distance", "mantel": "Mantel r", "knn": "kNN Jaccard",
                     "icc31": "ICC(3,1)", "icca1": "ICC(A,1)"}
TABLE_PARTS = {"12a": ["shi_D", "santinha"], "12b": ["frangieh", "k562"], "12c": [GW]}
NOT_RECONSTRUCTED = "no reconstruction of this dataset"
RAW_ONLY = "raw draws only, no CP10K-renormalised score"

MATCHED = [("CRPS", "NB-VAE"), ("gpAE-CRPS", "gpAE-NB")]
EXTERNAL = [("CRPS", "scVI-NB"), ("CRPS", "scVI-ZINB"), ("gpAE-CRPS", "scVI-NB"),
            ("gpAE-CRPS", "scVI-ZINB")]
GROUPS = [("matched likelihood", MATCHED), ("external baselines", EXTERNAL)]
# win-table metric -> (metric key, higher is better, name in the table); the zero-fraction row,
# between mean W1 and energy distance, comes from analyses/zero_fraction_mechanism/
WIN_METRICS = {"Pearson": ("pearson", True, "Pearson r"), "W1": ("w1", False, "mean W_1"),
               "energy": ("energy", False, "energy"), "Mantel": ("mantel", True, "Mantel r")}


# ----------------------------------------------------------------------------------- inputs
def genome_wide_fits(paths):
    """One row per Replogle genome-wide fit: method, seed, variant (raw or renorm) and the eight
    metrics, from the scorer's COMPLETE.json. Every fit must be on the same cells and genes."""
    rows = []
    for p in paths:
        js = json.loads(Path(p).read_text())
        assert js["status"] == "COMPLETE" and js["dataset"] == GW, p
        renorm = RENORM_MARK in js["readout"]
        r = dict(method=js["method"], seed=int(js["seed"]), variant="renorm" if renorm else "raw",
                 n_cells=int(js["n_cells"]), n_genes=int(js["n_genes"]),
                 cells_sha256=js["cells_sha256"], genes_sha256=js["genes_sha256"])
        r.update({k: float(js[col]) for k, (col, _, _) in METRICS.items()})
        rows.append(r)
    f = pd.DataFrame(rows)
    assert f.cells_sha256.nunique() == 1 and f.genes_sha256.nunique() == 1, \
        "genome-wide fits on different cells or genes"
    assert not f.duplicated(["method", "seed", "variant"]).any(), \
        "a genome-wide fit is listed twice"
    return f


def plotted(f, method):
    """The five fits (seeds 42, 1, 2, 3, 4, in this order) of `method` in the paper's readout
    (CRPS-class: CP10K-renormalised draws), or None if not all five are there. PCA: its one fit."""
    if method == "PCA":
        s = f[(f.method == "PCA") & (f.variant == "raw")]
        return s if len(s) == 1 else None
    variant = "renorm" if method in CRPS_CLASS else "raw"
    s = f[(f.method == method) & (f.variant == variant)]
    if sorted(s.seed) != sorted(SEEDS):
        return None
    return s.set_index("seed").loc[SEEDS].reset_index()


def check_upstream_rows(fits, upstream):
    """Check that the Frangieh, Replogle essential and seven Shi seed-42 rows of the per-fit table
    equal the upstream table's rows to six significant digits; returns the number of rows."""
    m = upstream.merge(fits, on=["dataset", "method", "seed"], suffixes=("_up", ""))
    assert len(m) == len(upstream) == 97, (len(m), len(upstream))
    for col, _, _ in METRICS.values():
        assert all(f"{a:.6g}" == f"{b:.6g}" for a, b in zip(m[col], m[f"{col}_up"])), col
    return len(m)


# ----------------------------------------------------------------------------------- Fig. 6c
def fig6c_values(summ, rsumm, pca, gw):
    """Long table: dataset, method, metric, readout, n, median, min, max, mean, sd. The four
    datasets from the five-fit summaries, PCA from its one fit, Replogle genome-wide from the
    scorer's records."""
    s = summ.set_index(["dataset", "method"])
    r = rsumm.set_index(["dataset", "method"])
    rows = []
    for ds, m in s.index:
        for key in FIG6C_METRICS:
            stem = METRICS[key][1]
            if m in CRPS_CLASS:
                src, pre, readout = r, f"{stem}_renorm", CP10K
                n = int(r.loc[(ds, m), "n_fits"])
            else:
                src, pre, readout = s, stem, READOUT[s.loc[(ds, m), "cls"]]
                n = int(s.loc[(ds, m), "n_fits"])
            x = src.loc[(ds, m)]
            rows.append(dict(dataset=ds, method=m, metric=key, readout=readout, n=n,
                             median=x[f"{pre}_median"], min=x[f"{pre}_min"], max=x[f"{pre}_max"],
                             mean=x[f"{pre}_mean"], sd=x[f"{pre}_sd"]))
    p = pca[pca.variant == "pca"]
    assert sorted(p.dataset) == sorted(FOUR), p.dataset.tolist()
    for _, row in p.iterrows():
        for key in FIG6C_METRICS:
            x = float(row[METRICS[key][0]])
            rows.append(dict(dataset=row.dataset, method="PCA", metric=key, readout=PCA_READOUT,
                             n=1, median=x, min=x, max=x, mean=x, sd=np.nan))
    for m, readout in GW_READOUT.items():
        sel = plotted(gw, m)
        if sel is None:
            continue
        for key in FIG6C_METRICS:
            x = sel[key].to_numpy(float)
            rows.append(dict(dataset=GW, method=m, metric=key, readout=readout, n=len(x),
                             median=float(np.median(x)), min=float(x.min()), max=float(x.max()),
                             mean=float(x.mean()),
                             sd=float(x.std(ddof=1)) if len(x) > 1 else np.nan))
    v = pd.DataFrame(rows)
    assert ((v["n"] == 5) | ((v["method"] == "PCA") & (v["n"] == 1))).all()
    return v


def normalise(v):
    """% better than scVI-NB (same dataset, medians): (ref - x) / ref if lower is better, else
    (x - ref) / ref."""
    out = []
    for (ds, key), g in v.groupby(["dataset", "metric"]):
        ref = g[g.method == REF]["median"].iloc[0]
        lower = METRICS[key][2]
        for _, row in g.iterrows():
            def t(x):
                return 100.0 * ((ref - x) / ref if lower else (x - ref) / ref)
            a, b = t(row["min"]), t(row["max"])
            out.append(dict(dataset=ds, method=row.method, metric=key, ref_median=ref,
                            median=t(row["median"]), min=min(a, b), max=max(a, b)))
    return pd.DataFrame(out)


def geomean(x):
    """The bar of Fig. 6c: geometric mean of a method's five dataset medians."""
    return float(np.exp(np.mean(np.log(np.asarray(x, float)))))


def fig6c_table(v):
    """Fig. 6c's table: the values with % better than scVI-NB and the means of the dataset
    medians."""
    nv = normalise(v).rename(columns={"median": "pct_better_median", "min": "pct_better_min",
                                      "max": "pct_better_max"})
    out = v.merge(nv, on=["dataset", "method", "metric"], how="left")
    v4 = v[v.dataset.isin(FOUR)]
    means = v4.groupby(["method", "metric"])["median"].mean()
    means = means.rename("mean_of_dataset_medians").reset_index()
    out = out.merge(means, on=["method", "metric"], how="left")
    v5 = v[v.dataset.isin(FIVE)]
    m5 = v5.groupby(["method", "metric"])["median"].agg(["mean", "size"]).reset_index()
    m5["mean_of_five_dataset_medians"] = np.where(m5["size"] == len(FIVE), m5["mean"], np.nan)
    g5 = v5.groupby(["method", "metric"])["median"].agg(lambda x: geomean(x.to_numpy(float)))
    m5 = m5.merge(g5.rename("g").reset_index(), on=["method", "metric"])
    m5["geomean_of_five_dataset_medians"] = np.where(m5["size"] == len(FIVE), m5["g"], np.nan)
    keep = ["method", "metric", "mean_of_five_dataset_medians", "geomean_of_five_dataset_medians"]
    out = out.merge(m5[keep], on=["method", "metric"], how="left")
    out.insert(1, "dataset_key", out["dataset"].map(DS_KEY))
    out["dataset"] = out["dataset"].map(DS_NAME)
    out["drawn_in_fig6c"] = out.method.isin(FIG6C_ROWS) & out.metric.isin(FIG6C_DRAWN)
    return out


def fig6c_text_numbers(v):
    """gpAE-CRPS energy distance, % closer than scVI-NB, per dataset and its range over the five
    datasets; the smallest ratio of the MSE-AE or PCA energy distance to the
    largest energy distance of the distributional decoders (gpAE-CRPS, gpAE-NB, scVI-NB,
    scVI-ZINB)."""
    e = v[v.metric == "energy"].pivot_table(index="dataset", columns="method", values="median")
    dist = ["gpAE-CRPS", "gpAE-NB", "scVI-NB", "scVI-ZINB"]
    closer = "gpAE-CRPS energy distance, % closer than scVI-NB"
    ratio = ("smallest MSE-AE or PCA energy distance over the largest distributional-decoder "
             "energy distance")
    rows, pct, fold = [], [], []
    for ds in FIVE:
        r = e.loc[ds]
        p = float(100 * (1 - r["gpAE-CRPS"] / r["scVI-NB"]))
        have = [m for m in dist if np.isfinite(r.get(m, np.nan))]
        f = float(min(r["MSE-AE"], r["PCA"]) / max(r[m] for m in have))
        pct.append(p)
        fold.append(f)
        rows.append(("Fig. 6c", f"{closer}, {DS_NAME[ds]}", p))
        rows.append(("Fig. 6c", f"{ratio}, {DS_NAME[ds]}", f))
    rows.append(("Fig. 6c", f"{closer}, smallest over the five datasets", min(pct)))
    rows.append(("Fig. 6c", f"{closer}, largest over the five datasets", max(pct)))
    rows.append(("Fig. 6c", f"{ratio}, smallest over the five datasets", min(fold)))
    return rows


def closer_by_comparator(v):
    """gpAE-CRPS energy distance, % closer than gpAE-NB, than scVI-ZINB and than the closest of
    gpAE-NB, scVI-NB and scVI-ZINB, per dataset and its range over the datasets (the scVI-NB rows
    are those of fig6c_text_numbers). Negative: gpAE-CRPS is farther from the original."""
    e = v[v.metric == "energy"].pivot_table(index="dataset", columns="method", values="median")
    words = {4: "four", 5: "five"}
    rows = []
    for ref in ("gpAE-NB", "scVI-ZINB", "closest"):
        name = "the closest of gpAE-NB, scVI-NB and scVI-ZINB" if ref == "closest" else ref
        q = f"gpAE-CRPS energy distance, % closer than {name}"
        pct = []
        for ds in FIVE:
            r = e.loc[ds]
            if ref == "closest":
                x = min(r[m] for m in CLOSER_REFS if np.isfinite(r.get(m, np.nan)))
            elif np.isfinite(r.get(ref, np.nan)):
                x = r[ref]
            else:
                continue
            p = float(100 * (1 - r["gpAE-CRPS"] / x))
            pct.append(p)
            rows.append(("Fig. 6c", f"{q}, {DS_NAME[ds]}", p))
        n = words.get(len(pct), str(len(pct)))
        rows.append(("Fig. 6c", f"{q}, smallest over the {n} datasets", min(pct)))
        rows.append(("Fig. 6c", f"{q}, largest over the {n} datasets", max(pct)))
    return rows


def mean_closer_by_comparator(v):
    """gpAE-CRPS energy distance, % closer than each of scVI-NB, gpAE-NB and scVI-ZINB, averaged
    over the datasets, and the range of these three averages (main text "on average 37-48%")."""
    e = v[v.metric == "energy"].pivot_table(index="dataset", columns="method", values="median")
    words = {4: "four", 5: "five"}
    rows, means = [], []
    for ref in ("scVI-NB", "gpAE-NB", "scVI-ZINB"):
        pct = [float(100 * (1 - e.loc[ds, "gpAE-CRPS"] / e.loc[ds, ref])) for ds in FIVE
               if np.isfinite(e.loc[ds].get(ref, np.nan))]
        n = words.get(len(pct), str(len(pct)))
        means.append(float(np.mean(pct)))
        rows.append(("main text, Fig. 6c",
                     f"gpAE-CRPS energy distance, % closer than {ref}, mean over the {n} datasets",
                     means[-1]))
    q = ("gpAE-CRPS energy distance, % closer than scVI-NB, gpAE-NB or scVI-ZINB, mean over the "
         "datasets")
    rows.append(("main text, Fig. 6c", f"{q}, smallest of the three", min(means)))
    rows.append(("main text, Fig. 6c", f"{q}, largest of the three", max(means)))
    return rows


# ----------------------------------------------------------------------------------- Supp. Table 12
def five_fit_rows(fits, ren, summ, rsumm, gw):
    """Median, min, max, mean and s.d. over the five fits per dataset, method and metric. The four
    datasets from the per-fit tables (their medians agree with the five-fit summaries); Replogle
    genome-wide from the scorer's records, with n = 0 and the reason where a method has no five
    fits in the paper's readout."""
    s = summ.set_index(["dataset", "method"])
    rs = rsumm.set_index(["dataset", "method"])
    out = []
    for ds in FOUR:
        for m in TABLE_METHODS:
            for key, (col, stem, lower) in METRICS.items():
                if m in CRPS_CLASS:
                    x = ren[(ren.dataset == ds) & (ren.method == m)][f"{stem}_renorm"]
                    ref, readout = rs.loc[(ds, m), f"{stem}_renorm_median"], CP10K
                else:
                    x = fits[(fits.dataset == ds) & (fits.method == m)][col]
                    ref, readout = s.loc[(ds, m), f"{stem}_median"], "as scored"
                x = x.to_numpy(float)
                assert len(x) == 5, (ds, m, key, len(x))
                # the per-fit tables carry 6 significant digits; the summaries' medians agree
                assert np.isclose(np.median(x), ref, rtol=2e-5, atol=1e-9), \
                    (ds, m, key, np.median(x), ref)
                out.append(dict(dataset=ds, method=m, metric=key, lower_is_better=lower,
                                readout=readout, n=5, median=float(np.median(x)),
                                min=float(x.min()), max=float(x.max()), mean=float(x.mean()),
                                sd=float(x.std(ddof=1))))
    for m in TABLE_METHODS:
        sel = plotted(gw, m)
        for key, (_, _, lower) in METRICS.items():
            if sel is None:
                raw_only = m in CRPS_CLASS and len(gw[gw.method == m])
                out.append(dict(dataset=GW, method=m, metric=key, lower_is_better=lower,
                                readout=RAW_ONLY if raw_only else NOT_RECONSTRUCTED, n=0,
                                median=np.nan, min=np.nan, max=np.nan, mean=np.nan, sd=np.nan))
                continue
            x = sel[key].to_numpy(float)
            out.append(dict(dataset=GW, method=m, metric=key, lower_is_better=lower,
                            readout=CP10K if m in CRPS_CLASS else "as scored", n=5,
                            median=float(np.median(x)), min=float(x.min()), max=float(x.max()),
                            mean=float(x.mean()), sd=float(x.std(ddof=1))))
    return pd.DataFrame(out)


def printed(key, v):
    """A value as Supplementary Table 12 prints it: W1 to 4 decimals; energy distance to 2
    decimals from 1, 3 from 0.1, else 4; every other metric to 3 decimals."""
    if key in ("w1", "w1med"):
        return f"{v:.4f}"
    if key == "energy":
        return f"{v:.2f}" if v >= 1 else (f"{v:.3f}" if v >= 0.1 else f"{v:.4f}")
    return f"{v:.3f}"


def supp_table_12(rows):
    """The five-fit rows with the printed median and range and the bold rule: bold = the best
    printed value per dataset and metric among the methods with values (ties are all bold)."""
    t = rows.copy()
    t["printed_median"] = [printed(k, v) if n else ""
                           for k, v, n in zip(t.metric, t["median"], t.n)]
    t["printed_range"] = [f"{printed(k, a)}–{printed(k, b)}" if n else ""
                          for k, a, b, n in zip(t.metric, t["min"], t["max"], t.n)]
    bold = []
    for r in t.itertuples(index=False):
        g = t[(t.dataset == r.dataset) & (t.metric == r.metric) & (t.n > 0)]["median"]
        best = printed(r.metric, g.min() if r.lower_is_better else g.max())
        bold.append(bool(r.n > 0 and r.printed_median == best))
    t["bold"] = bold
    t.insert(3, "metric_name", t.metric.map(TABLE_METRIC_NAME))
    t.insert(1, "dataset_key", t.dataset.map(DS_KEY))
    t["dataset"] = t.dataset.map(DS_NAME)
    t["method"] = t.method.replace({"contrastiveVI+": "ContrastiveVI+"})
    return t.rename(columns={"n": "n_fits"})


# ----------------------------------------------------------------------------------- Supp. Table 13
def fit_values(fits, ren, ds, method, key):
    """The five fits of a method (seeds in increasing order) in the paper's readout."""
    col, stem, _ = METRICS[key]
    if method in CRPS_CLASS:
        v = ren[(ren.dataset == ds) & (ren.method == method)].set_index("seed")[f"{stem}_renorm"]
    else:
        v = fits[(fits.dataset == ds) & (fits.method == method)].set_index("seed")[col]
    assert len(v) == 5, (ds, method, key)
    return v.sort_index().to_numpy(float)


def wins(va, vb, higher_is_better):
    """Cross-seed fit pairs (all 5 x 5) in which the CRPS-class fit (va) beats the reference
    (vb)."""
    d = (va[:, None] - vb[None, :]) * (1 if higher_is_better else -1)
    return int((d > 0).sum()), int(d.size)


def supp_table_13(fits, ren, gw):
    """Win counts per contrast, metric and dataset; empty, with the reason, where a model has no
    five fits."""
    rows = []
    for group, contrasts in GROUPS:
        for a, b in contrasts:
            for mk, (key, hib, name) in WIN_METRICS.items():
                for ds in FIVE:
                    base = dict(group=group, contrast=f"{a} vs {b}", crps_class=a, reference=b,
                                metric=name, metric_key=mk, dataset=DS_NAME[ds],
                                dataset_key=DS_KEY[ds])
                    if ds != GW:
                        va = fit_values(fits, ren, ds, a, key)
                        vb = fit_values(fits, ren, ds, b, key)
                        n, size = wins(va, vb, hib)
                        rows.append(dict(base, crps_better_pairs=n, n_pairs=size, note=""))
                        continue
                    why = []
                    for x in (a, b):
                        if plotted(gw, x) is None:
                            raw = x in CRPS_CLASS and len(gw[gw.method == x]) > 0
                            why.append(f"no CP10K-renormalised score of {x}" if raw
                                       else f"no reconstruction of {x}")
                    if why:
                        rows.append(dict(base, crps_better_pairs=None, n_pairs=0,
                                         note="; ".join(why)))
                        continue
                    va = plotted(gw, a)[key].to_numpy(float)
                    vb = plotted(gw, b)[key].to_numpy(float)
                    n, size = wins(va, vb, hib)
                    rows.append(dict(base, crps_better_pairs=n, n_pairs=size, note=""))
    t = pd.DataFrame(rows)
    t["crps_better_pairs"] = t.crps_better_pairs.astype("Int64")
    return t


def wins_text_numbers(t):
    """Main text: CRPS reconstructs with a lower energy distance than NB-VAE (pairs of 25)."""
    s = t[(t.contrast == "CRPS vs NB-VAE") & (t.metric_key == "energy")]
    q = "CRPS vs NB-VAE, energy distance: fit pairs (of 25) with CRPS better"
    return [("main text, Supplementary Table 13", f"{q}, {r.dataset}", int(r.crps_better_pairs))
            for r in s.itertuples()]


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fits = pd.read_csv(inp.path(BY_FIT), sep="\t")
    ren = pd.read_csv(inp.path(RENORM_BY_FIT), sep="\t")
    summ = pd.read_csv(inp.path(SUMMARY), sep="\t")
    rsumm = pd.read_csv(inp.path(RENORM_SUMMARY), sep="\t")
    pca = pd.read_csv(inp.path(PCA_SCORES), sep="\t")
    gw = genome_wide_fits(inp.glob(GENOME_WIDE))
    n_up = check_upstream_rows(fits, pd.read_csv(inp.path(UPSTREAM)))

    v = fig6c_values(summ, rsumm, pca, gw)
    fig6c_table(v).to_csv(out / "fig6c.tsv", sep="\t", index=False)
    t12 = supp_table_12(five_fit_rows(fits, ren, summ, rsumm, gw))
    for part, dss in TABLE_PARTS.items():
        sel = t12[t12.dataset_key.isin([DS_KEY[d] for d in dss])]
        sel.to_csv(out / f"supp_table_{part}.tsv", sep="\t", index=False)
    t13 = supp_table_13(fits, ren, gw)
    t13.to_csv(out / "supp_table_13.tsv", sep="\t", index=False)
    text = pd.DataFrame(fig6c_text_numbers(v) + wins_text_numbers(t13) + closer_by_comparator(v)
                        + mean_closer_by_comparator(v),
                        columns=["item", "quantity", "value"], dtype=object)
    text.to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print(f"{len(gw)} genome-wide fits; {n_up} upstream rows checked; wrote fig6c.tsv, "
          f"supp_table_12a-c.tsv, supp_table_13.tsv and text_numbers.tsv to {out}")


if __name__ == "__main__":
    main()
