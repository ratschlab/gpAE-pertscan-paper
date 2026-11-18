"""Why the hurdle-CRPS decoder reconstructs zero fractions better than the negative-binomial
decoder: Extended Data Fig. 6a-d and the zero-fraction row of Supplementary Table 13.

Reads the per-gene extraction of every reconstruction fit (extract_per_gene.py; five datasets,
seven methods, seeds 42, 1, 2, 3, 4; CRPS-class fits also on CP10K-renormalised draws) and compares
CRPS with NB-VAE and gpAE-CRPS with gpAE-NB, which differ only in the likelihood. Per gene and
contrast, dW1 is the median over the 25 cross-seed fit pairs of W1(NB-class) - W1(CRPS-class,
CP10K), > 0 when the CRPS-class fit is closer; zf_miss is |zf(fit) - zf(original)| and sd_miss
|ln(sd_pos(fit) / sd_pos(original))| of the NB-class fit (var_miss: total variance), each the
median over its 5 fits. rho is the Spearman correlation of one fit pair's per-gene W1 advantage
with the miss of its NB-class fit; the figure shows the median and range over the 25 pairs.

  Extended Data Fig. 6a  dW1 against zf_miss per gene; equal-count binned medians; rho
  Extended Data Fig. 6b  rho of dW1 with zf_miss and with sd_miss
  Extended Data Fig. 6c  zero-fraction error of each fit, mean over genes of |zf(fit) - zf(orig)|
  Extended Data Fig. 6d  example genes chosen by a preset rule, with their seed-42 histograms
  Supp. Table 13         cross-seed fit pairs (of 25) in which the CRPS-class fit has the lower
                         zero-fraction error
  text_numbers.tsv       the numbers the main text and the caption quote

Inputs (deposit root, listed in inputs.tsv): extract_per_gene.py's output of all fits in one
folder (extraction/orig/, extraction/fits/ and extraction/values/).

Example (from the repository root):
    python -m analyses.zero_fraction_mechanism.summarise --inputs <deposit root> --out-dir out/zf
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
D = "analyses/zero_fraction_mechanism/extraction/"
DATASETS = ["shi", "santinha", "frangieh", "replogle_essential", "replogle_genome_wide"]
FOUR = DATASETS[:4]
DS_NAME = {"shi": "Shi", "santinha": "Santinha", "frangieh": "Frangieh",
           "replogle_essential": "Replogle essential",
           "replogle_genome_wide": "Replogle genome-wide"}
SEEDS = [42, 1, 2, 3, 4]
CRPS_CLASS = ("CRPS", "gpAE-CRPS")
CONTRASTS = [("CRPS", "NB-VAE"), ("gpAE-CRPS", "gpAE-NB")]
EXTERNAL = [("CRPS", "scVI-NB"), ("gpAE-CRPS", "scVI-NB"), ("CRPS", "scVI-ZINB"),
            ("gpAE-CRPS", "scVI-ZINB")]
ZF_METHODS = ["gpAE-CRPS", "CRPS", "gpAE-NB", "NB-VAE", "scVI-NB", "scVI-ZINB"]   # 6c rows
# Supplementary Table 13: groups and contrasts in the table's order
WIN_GROUPS = [("matched likelihood", [("CRPS", "NB-VAE"), ("gpAE-CRPS", "gpAE-NB")]),
              ("external baselines", [("CRPS", "scVI-NB"), ("CRPS", "scVI-ZINB"),
                                      ("gpAE-CRPS", "scVI-NB"), ("gpAE-CRPS", "scVI-ZINB")])]
# example rule (Extended Data Fig. 6d)
EX_MIN_WINS, EX_TYPICAL, EX_ZF_RANGE = 24, (0.5, 1.25), (0.05, 0.5)
HIST_BINS = 40


# ----------------------------------------------------------------------------------- the store
class Store:
    """The extraction: originals, fits and the seed-42 values, all as float64."""

    def __init__(self, inp):
        self.genes, self.orig, self.fits, self.value_files = {}, {}, {}, {}
        for p in inp.glob(D + "orig/*.npz"):
            z = np.load(p, allow_pickle=True)
            self.genes[p.stem] = z["genes"].astype(str)
            self.orig[p.stem] = {k: z[k].astype(np.float64) for k in z.files
                                 if k not in ("genes", "cells")}
        for p in inp.glob(D + "fits/*.npz"):
            ds, m, s, v = p.name[:-4].split("__")
            key = (ds, m, int(s[1:]), v)
            assert key not in self.fits, key
            z = np.load(p)
            self.fits[key] = {k: z[k].astype(np.float64) for k in z.files}
        for p in inp.glob(D + "values/*.npz"):
            self.value_files.setdefault(p.name.split("__")[0], []).append(p)
        assert sorted(self.orig) == sorted(DATASETS), sorted(self.orig)

    def fit(self, ds, m, seed, variant="raw"):
        return self.fits[(ds, m, seed, variant)]

    def value_genes(self, ds):
        """Genes whose seed-42 per-cell values were extracted (any value file of the dataset)."""
        return set(np.concatenate([np.load(p, allow_pickle=True)["genes"].astype(str)
                                   for p in self.value_files.get(ds, [])]))

    def column(self, ds, key, gene):
        """A gene's per-cell values under key ('orig' or 'x__<method>[_renorm]'); the value files
        holding it must agree."""
        cols = []
        for p in self.value_files.get(ds, []):
            z = np.load(p, allow_pickle=True)
            g = z["genes"].astype(str)
            if key in z.files and gene in set(g):
                cols.append(z[key][:, np.where(g == gene)[0][0]].astype(np.float64))
        assert cols, (ds, key, gene)
        for c in cols[1:]:
            assert np.array_equal(c, cols[0]), (ds, key, gene, "value files disagree")
        return cols[0]


def _rho(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[m], y[m]).correlation)


def advantage(S, ds, crps, ref):
    """(25, genes) per-gene W1 advantage of every cross-seed pair; pair k = 5 i + j for CRPS-class
    seed i and NB-class seed j."""
    A = np.stack([S.fit(ds, crps, s, "renorm")["w1"] for s in SEEDS])
    B = np.stack([S.fit(ds, ref, s, "raw")["w1"] for s in SEEDS])
    return (B[None, :, :] - A[:, None, :]).reshape(25, -1)


def log_ratio_miss(S, ds, ref, stat):
    """|ln(stat(fit) / stat(original))| of the five NB-class fits; NaN where it is not finite."""
    o = S.orig[ds]
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.stack([np.abs(np.log(S.fit(ds, ref, s, "raw")[stat] / o[stat])) for s in SEEDS])
    m[~np.isfinite(m)] = np.nan
    return m


# ----------------------------------------------------------------------------------- a, b
def mechanism(S):
    """Per-gene table, rho per cross-seed pair, and the median and range of rho over the 25
    pairs."""
    genes_rows, rho_rows = [], []
    for ds in DATASETS:
        o = S.orig[ds]
        for crps, ref in CONTRASTS:
            Dw = advantage(S, ds, crps, ref)
            zf = np.stack([np.abs(S.fit(ds, ref, s, "raw")["zf"] - o["zf"]) for s in SEEDS])
            sd = log_ratio_miss(S, ds, ref, "sd_pos")
            var = log_ratio_miss(S, ds, ref, "var")
            for k in range(25):
                i, j = divmod(k, 5)
                rho_rows.append(dict(dataset=ds, crps=crps, ref=ref, seed_crps=SEEDS[i],
                                     seed_ref=SEEDS[j], rho_zf=_rho(zf[j], Dw[k]),
                                     rho_sd=_rho(sd[j], Dw[k]), rho_var=_rho(var[j], Dw[k])))
            with warnings.catch_warnings():     # genes without non-zero values have no spread
                warnings.simplefilter("ignore", RuntimeWarning)
                sd_miss, var_miss = np.nanmedian(sd, 0), np.nanmedian(var, 0)
            genes_rows.append(pd.DataFrame(dict(
                dataset=ds, crps=crps, ref=ref, gene=S.genes[ds], dW1=np.median(Dw, 0),
                crps_better_pairs=(Dw > 0).sum(0), zf_miss=np.median(zf, 0), sd_miss=sd_miss,
                var_miss=var_miss, mean_lognorm=o["mean"], zf_orig=o["zf"])))
    genes = pd.concat(genes_rows, ignore_index=True)
    rho = pd.DataFrame(rho_rows)
    summ = rho.groupby(["dataset", "crps", "ref"], sort=False)[["rho_zf", "rho_sd", "rho_var"]]
    summ = summ.agg(["median", "min", "max"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return genes, rho, summ.reset_index()


def binned_median(x, y, nbin=10, tail_qs=(0.95, 0.98, 0.995, 0.999, 1.0), min_n=3, xmax=None):
    """Equal-count bins (deciles of x plus upper-tail quantiles); per bin with more than min_n
    genes, the median x and median y; bins whose median x lies beyond xmax are dropped."""
    edges = np.unique(np.concatenate([np.linspace(0.0, 0.9, nbin), np.asarray(tail_qs, float)]))
    qs = np.quantile(x, edges)
    mids, med = [], []
    for i in range(len(qs) - 1):
        m = (x >= qs[i]) & (x <= qs[i + 1])
        if m.sum() > min_n:
            mx = np.median(x[m])
            if xmax is not None and mx > xmax:
                continue
            mids.append(mx)
            med.append(np.median(y[m]))
    return np.array(mids), np.array(med)


def panel_a(genes, summ):
    """Extended Data Fig. 6a per dataset: binned medians of dW1 against the zero-fraction miss
    (percentage points) for both contrasts, rho, the genes and the genes beyond the drawn axes.
    The x axis ends at 1.04 x the 99.5th percentile of both contrasts' misses, the y axis at the
    0.25th and 99.75th percentiles of the CRPS vs NB-VAE advantages (padded by 8% of their span,
    at least +-0.004).

    `genes` is the per-gene table as written (ed_fig6a_genes.tsv.gz, 6 significant digits), the
    figure's source data. Zero fractions are counts over 10,000 cells, so many genes share a miss;
    the bins depend on these ties, and the table's 6 digits hold them exactly where the float32
    extraction does not."""
    rows = []
    for ds in DATASETS:
        L = genes[(genes.dataset_key == ds) & (genes.crps_class == "CRPS")]
        P = genes[(genes.dataset_key == ds) & (genes.crps_class == "gpAE-CRPS")]
        xl, yl = L.zf_miss.to_numpy() * 100, L.dW1.to_numpy()
        xp, yp = P.zf_miss.to_numpy() * 100, P.dW1.to_numpy()
        xmax = float(np.quantile(np.concatenate([xl, xp]), 0.995)) * 1.04
        lo, hi = np.quantile(yl, [0.0025, 0.9975])
        pad = 0.08 * (hi - lo)
        ylim = (min(lo - pad, -0.004), max(hi + pad, 0.004))
        inside = (xl <= xmax) & (yl >= ylim[0]) & (yl <= ylim[1])
        for (crps, ref), xx, yy in ((CONTRASTS[0], xl, yl), (CONTRASTS[1], xp, yp)):
            mids, med = binned_median(xx, yy, xmax=xmax)
            rows += [dict(dataset=ds, contrast=f"{crps} vs {ref}", quantity="binned_median",
                          zf_miss_pp=float(a), value=float(b)) for a, b in zip(mids, med)]
        for crps, ref in CONTRASTS:
            r = summ[(summ.dataset == ds) & (summ.crps == crps)].iloc[0]
            rows.append(dict(dataset=ds, contrast=f"{crps} vs {ref}", quantity="rho_zf_median",
                             value=float(r.rho_zf_median)))
        rows.append(dict(dataset=ds, contrast="CRPS vs NB-VAE", quantity="n_genes", value=len(xl)))
        rows.append(dict(dataset=ds, contrast="CRPS vs NB-VAE", quantity="n_genes_beyond_axes",
                         value=int((~inside).sum())))
        axes = (("x_axis_end_pp", xmax), ("y_axis_low", ylim[0]), ("y_axis_high", ylim[1]))
        rows += [dict(dataset=ds, contrast="", quantity=q, value=v) for q, v in axes]
    return pd.DataFrame(rows, columns=["dataset", "contrast", "quantity", "zf_miss_pp", "value"])


def external_rho(S):
    """rho of the per-gene W1 advantage of a CRPS-class fit (CP10K) over an scVI fit with that
    scVI fit's zero-fraction miss, per cross-seed pair; median and range over the 25 pairs (main
    text)."""
    rows = []
    for ds in DATASETS:
        o = S.orig[ds]
        for crps, ref in EXTERNAL:
            rr = []
            for sa in SEEDS:
                for sb in SEEDS:
                    d = S.fit(ds, ref, sb, "raw")["w1"] - S.fit(ds, crps, sa, "renorm")["w1"]
                    rr.append(_rho(np.abs(S.fit(ds, ref, sb, "raw")["zf"] - o["zf"]), d))
            rows.append(dict(dataset=ds, crps=crps, ref=ref, rho_zf_median=float(np.median(rr)),
                             rho_zf_min=float(np.min(rr)), rho_zf_max=float(np.max(rr))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- c
def zf_errors(S):
    """Zero-fraction error of every raw fit: mean over genes of |zf(fit) - zf(original)|.
    Renormalising to CP10K keeps the zeros, so the raw fits stand for the CRPS-class fits too."""
    rows = []
    for (ds, m, s, v), f in S.fits.items():
        if v == "raw":
            err = np.mean(np.abs(f["zf"] - S.orig[ds]["zf"]))
            rows.append(dict(dataset=ds, method=m, seed=s, mae_zf=err))
        else:
            assert np.array_equal(f["zf"], S.fit(ds, m, s, "raw")["zf"]), (ds, m, s)
    t = pd.DataFrame(rows)
    t["_d"] = t.dataset.map(DATASETS.index)
    return t.sort_values(["_d", "method", "seed"]).drop(columns="_d").reset_index(drop=True)


def panel_c(zf):
    """Extended Data Fig. 6c: per dataset and method, median and range of the five fits' errors
    (percentage points); the bar is the mean of the dataset medians."""
    rows = []
    for m in ZF_METHODS:
        meds = []
        for ds in DATASETS:
            v = zf[(zf.dataset == ds) & (zf.method == m)].mae_zf.to_numpy() * 100
            assert len(v) == 5, (ds, m)
            meds.append(float(np.median(v)))
            rows.append(dict(dataset=DS_NAME[ds], dataset_key=ds, method=m,
                             zf_error_pp_median=meds[-1], zf_error_pp_min=float(v.min()),
                             zf_error_pp_max=float(v.max())))
        rows.append(dict(dataset=f"mean of {len(DATASETS)}", dataset_key="", method=m,
                         zf_error_pp_median=float(np.mean(meds)), zf_error_pp_min=np.nan,
                         zf_error_pp_max=np.nan))
    return pd.DataFrame(rows)


def zf_wins(zf):
    """Supplementary Table 13, zero-fraction row: fit pairs (of 25) in which the CRPS-class fit
    misses less."""
    rows = []
    for group, contrasts in WIN_GROUPS:
        for a, b in contrasts:
            for ds in DATASETS:
                z = zf[zf.dataset == ds]
                va = z[z.method == a].set_index("seed").mae_zf.reindex(SEEDS).to_numpy()
                vb = z[z.method == b].set_index("seed").mae_zf.reindex(SEEDS).to_numpy()
                assert np.isfinite(va).all() and np.isfinite(vb).all(), (ds, a, b)
                dd = vb[None, :] - va[:, None]
                rows.append(dict(group=group, contrast=f"{a} vs {b}", crps_class=a, reference=b,
                                 metric="zero fraction", metric_key="zf", dataset=DS_NAME[ds],
                                 dataset_key=ds, crps_better_pairs=int((dd > 0).sum()),
                                 n_pairs=int(dd.size), note=""))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- d
def examples(S):
    """One CRPS vs NB-VAE example gene per dataset and direction. A gene qualifies if its seed-42
    values were extracted, the CRPS fit is better in at least 24 (or NB-VAE in at least 24, that
    is CRPS in at most 1) of the 25 pairs, its seed-42 advantage is 0.5-1.25 times its median
    advantage (the histogram is typical), and, for CRPS-favoured genes, the original zero fraction
    is in [0.05, 0.5]; the gene with the largest median advantage in that direction is taken."""
    rows = []
    crps, ref = CONTRASTS[0]
    for ds in DATASETS:
        have = S.value_genes(ds)
        genes, ozf = S.genes[ds], S.orig[ds]["zf"]
        A = np.stack([S.fit(ds, crps, s, "renorm")["w1"] for s in SEEDS])
        B = np.stack([S.fit(ds, ref, s, "raw")["w1"] for s in SEEDS])
        Dw = (B[None] - A[:, None]).reshape(25, -1)
        med, nwin = np.median(Dw, 0), (Dw > 0).sum(0)
        i42 = SEEDS.index(42)
        d42 = B[i42] - A[i42]
        with np.errstate(divide="ignore", invalid="ignore"):
            typical = (d42 / med >= EX_TYPICAL[0]) & (d42 / med <= EX_TYPICAL[1])
        hv = np.array([g in have for g in genes])
        for direction in ("CRPS better", "NB-VAE better"):
            if direction == "CRPS better":
                zf_ok = (ozf >= EX_ZF_RANGE[0]) & (ozf <= EX_ZF_RANGE[1])
                ok = hv & (nwin >= EX_MIN_WINS) & typical & zf_ok
                order = [i for i in np.argsort(-med) if ok[i] and med[i] > 0]
            else:
                ok = hv & (nwin <= 25 - EX_MIN_WINS) & typical
                order = [i for i in np.argsort(med) if ok[i] and med[i] < 0]
            r = dict(dataset=ds, crps=crps, ref=ref, direction=direction, n_eligible=len(order))
            if order:
                p = order[0]
                r.update(gene=genes[p], median_dW1=float(med[p]), seed42_dW1=float(d42[p]),
                         crps_better_pairs=int(nwin[p]), zf_orig=float(ozf[p]),
                         zf_crps_42=float(S.fit(ds, crps, 42, "raw")["zf"][p]),
                         zf_ref_42=float(S.fit(ds, ref, 42, "raw")["zf"][p]),
                         mean_lognorm=float(S.orig[ds]["mean"][p]))
            rows.append(r)
    return pd.DataFrame(rows)


def choose_shown(ex):
    """The four examples Extended Data Fig. 6d shows, from the picks of the four datasets other
    than Replogle genome-wide. CRPS better: the two picks whose seed-42 NB-VAE draw misses the
    original zero fraction by the most more than the CRPS draw (zf_gain). NB-VAE better: the pick
    whose CRPS draw misses the zero fraction most (crps_miss), and the pick with the largest NB-VAE
    advantage among those whose zero fractions both agree with the original within 0.01."""
    ex = ex[ex.dataset.isin(FOUR)]
    c = ex[ex.direction == "CRPS better"].copy()
    c["zf_gain"] = (c.zf_ref_42 - c.zf_orig).abs() - (c.zf_crps_42 - c.zf_orig).abs()
    top = c.sort_values("zf_gain", ascending=False).head(2)
    n = ex[ex.direction == "NB-VAE better"].copy()
    n["crps_miss"] = (n.zf_crps_42 - n.zf_orig).abs()
    over = n.sort_values("crps_miss", ascending=False).head(1)
    agree = n[((n.zf_crps_42 - n.zf_orig).abs() < 0.01) & ((n.zf_ref_42 - n.zf_orig).abs() < 0.01)]
    agree = agree[~agree.gene.isin(over.gene)].sort_values("median_dW1").head(1)
    return pd.concat([top, over, agree])


def histograms(S, shown):
    """Seed-42 density histograms of the shown genes: 40 equal bins on [0, the largest value of
    the three samples]; the first bin holds the zeros. Also each sample's zero fraction (share of
    values <= 0)."""
    hist, zfs = [], []
    for e in shown.itertuples():
        xs = {"original": S.column(e.dataset, "orig", e.gene),
              "CRPS (CP10K)": S.column(e.dataset, "x__CRPS_renorm", e.gene),
              "NB-VAE": S.column(e.dataset, "x__NB-VAE", e.gene)}
        hi = max(x.max() for x in xs.values())
        edges = np.linspace(0, hi, HIST_BINS + 1)
        for sample, x in xs.items():
            h, _ = np.histogram(x, bins=edges, density=True)
            hist += [dict(dataset=e.dataset, gene=e.gene, sample=sample, bin_left=edges[i],
                          bin_right=edges[i + 1], density=h[i]) for i in range(HIST_BINS)]
        names = ("orig_shown", "crps_shown", "nbvae_shown")
        zfs.append({f"zf_{k}": float(np.mean(x <= 0)) for k, x in zip(names, xs.values())})
    return pd.DataFrame(hist), pd.DataFrame(zfs, index=shown.index)


# ----------------------------------------------------------------------------------- text
def text_numbers(summ, ext, zf, wins_zf):
    rows = []

    def ends(v):
        return (("smallest", float(np.min(v))), ("largest", float(np.max(v))))
    for lab, dss in (("four datasets", FOUR), ("five datasets", DATASETS)):
        s = summ[summ.dataset.isin(dss)]
        for col, what in (("rho_zf_median", "zero-fraction miss"),
                          ("rho_sd_median", "spread of non-zero values")):
            q = f"rho of dW1 with the NB decoder's {what} (medians over 25 pairs, both contrasts)"
            rows += [("main text, Extended Data Fig. 6b", f"{q}, {end} over the {lab}", v)
                     for end, v in ends(s[col])]
        e = ext[ext.dataset.isin(dss) & (ext.ref == "scVI-ZINB")]
        q = ("rho of the CRPS-class W1 advantage with scVI-ZINB's zero-fraction miss (medians over "
             "25 pairs)")
        rows += [("main text", f"{q}, {end} over the {lab}", v) for end, v in ends(e.rho_zf_median)]
    med = zf.groupby(["dataset", "method"]).mae_zf.median().unstack() * 100
    above = [ds for ds in DATASETS if med.loc[ds, "scVI-ZINB"] > med.loc[ds, "scVI-NB"]]
    q = "scVI-ZINB minus scVI-NB zero-fraction error (pp, medians of five fits)"
    for ds in DATASETS:
        diff = float(med.loc[ds, "scVI-ZINB"] - med.loc[ds, "scVI-NB"])
        rows.append(("Extended Data Fig. 6c", f"{q}, {DS_NAME[ds]}", diff))
    rows.append(("main text, Extended Data Fig. 6c", "datasets in which scVI-ZINB's zero-fraction "
                 "error exceeds scVI-NB's (medians of five fits)", len(above)))
    rows.append(("main text, Extended Data Fig. 6c", "datasets compared", len(DATASETS)))
    mse = zf[zf.method == "MSE-AE"].mae_zf.to_numpy() * 100
    q = "MSE-AE zero-fraction error (pp)"
    rows.append(("Extended Data Fig. 6c caption", f"{q}, smallest over its 25 fits",
                 float(mse.min())))
    rows.append(("Extended Data Fig. 6c caption", f"{q}, largest over its 25 fits",
                 float(mse.max())))
    w = wins_zf[wins_zf.contrast == "CRPS vs NB-VAE"]
    q = "CRPS vs NB-VAE, zero-fraction error: fit pairs (of 25) with CRPS better"
    rows += [("main text, Supplementary Table 13", f"{q}, {r.dataset}", int(r.crps_better_pairs))
             for r in w.itertuples()]
    return pd.DataFrame(rows, columns=["item", "quantity", "value"], dtype=object)


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    S = Store(Inputs(HERE, a.inputs))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def names(t):
        return t.assign(dataset=t.dataset.map(DS_NAME))

    genes, rho, summ = mechanism(S)
    # the per-gene table of Extended Data Fig. 6a, at 6 significant digits; the panel is computed
    # from it as written (see panel_a)
    genes_path = out / "ed_fig6a_genes.tsv.gz"
    genes.insert(1, "dataset_key", genes.dataset)
    names(genes).rename(columns={"crps": "crps_class", "ref": "reference"}).to_csv(
        genes_path, sep="\t", index=False, float_format="%.6g",
        compression={"method": "gzip", "mtime": 0})
    names(panel_a(pd.read_csv(genes_path, sep="\t"), summ)).to_csv(out / "ed_fig6a.tsv", sep="\t",
                                                                   index=False)
    names(summ).to_csv(out / "ed_fig6b.tsv", sep="\t", index=False)
    names(rho).to_csv(out / "ed_fig6b_rho_by_pair.tsv", sep="\t", index=False)
    ext = external_rho(S)
    names(ext).to_csv(out / "rho_zero_fraction_scvi.tsv", sep="\t", index=False)

    zf = zf_errors(S)
    names(zf).assign(zf_error_pp=zf.mae_zf * 100).to_csv(out / "ed_fig6c_by_fit.tsv", sep="\t",
                                                         index=False)
    panel_c(zf).to_csv(out / "ed_fig6c.tsv", sep="\t", index=False)
    wins = zf_wins(zf)
    wins.to_csv(out / "supp_table_13_zero_fraction.tsv", sep="\t", index=False)

    ex = examples(S)
    shown = choose_shown(ex)
    hist, zfs = histograms(S, shown)
    ex["shown_in_ed_fig6d"] = ex.index.isin(shown.index)
    ex = ex.join(shown[["zf_gain", "crps_miss"]]).join(zfs)
    names(ex).to_csv(out / "ed_fig6d.tsv", sep="\t", index=False)
    names(hist).to_csv(out / "ed_fig6d_histograms.tsv", sep="\t", index=False)

    text_numbers(summ, ext, zf, wins).to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print(f"wrote the tables of Extended Data Fig. 6a-d, the zero-fraction row of Supplementary "
          f"Table 13 and text_numbers.tsv to {out}")


if __name__ == "__main__":
    main()
