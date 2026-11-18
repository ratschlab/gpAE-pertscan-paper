"""Per-gene reconstructions of Santinha: Fig. 6a, 6b, 6d and 6e.

Santinha, seed 42, the uniform 10,000 cells of the reconstruction benchmark (one predictive draw
per cell; gpAE-CRPS on its draws renormalised to 10,000 counts per cell, CP10K):

  Fig. 6a  101 matched quantiles (levels 0, 0.01, ..., 1) of observed and reconstructed log-norm
           expression of Lncpint, Cdh6 and Sh3bgrl2 (high, moderate and low mean expression) for
           gpAE-CRPS, gpAE-NB, scVI-NB and MSE-AE
  Fig. 6b  per-gene W1 between observed and reconstructed marginals (6,968 genes) of gpAE-CRPS,
           gpAE-NB, scVI-NB, scVI-ZINB, MSE-AE and PCA (the Fig. 4 PCA fit, clipped at 0); the
           broken axis ends at the 99.5th percentile of all six methods' values
  Fig. 6d  per gene, the CRPS advantage dW1 = W1(gpAE-NB) - W1(gpAE-CRPS) against the NB misfit D
           (KS distance of randomised PIT values from Uniform(0, 1) under the gpAE-NB fit), genes
           detected in at least 2% of the cells; Spearman rho and equal-count binned medians
  Fig. 6e  observed and reconstructed density histograms (40 edges on [0, max]) of Pcdh15 and
           A230006K03Rik, with their dW1 and D

Inputs (deposit root, listed in inputs.tsv), from extract_genes.py, extract_quantiles.py and
per_gene_w1.py: extract/{gene_stats.tsv, quantiles_<method>.npy, w1_<method>.npy,
gof_gpAE-NB_10k.tsv, values_selected.npz} (gpAE models, MSE-AE), extract_scvi/quantiles_*.npy
(scVI-NB) and per_gene_w1/{gene_stats_original.tsv, w1_<method>.npy} (the methods of Fig. 6b).

Example (from the repository root):
    python -m analyses.santinha_gene_recon.summarise --inputs <deposit root> \\
        --out-dir out/santinha_recon
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
D = "analyses/santinha_gene_recon/"
EXTRACT, EXTRACT_SCVI, PER_GENE = D + "extract/", D + "extract_scvi/", D + "per_gene_w1/"
QLEVELS = np.linspace(0.0, 1.0, 101)
QQ_GENES = [("Lncpint", "high"), ("Cdh6", "moderate"), ("Sh3bgrl2", "low")]
QQ_METHODS = ["gpAE-CRPS", "gpAE-NB", "scVI-NB", "MSE-AE"]
ECDF_METHODS = ["gpAE-CRPS", "gpAE-NB", "scVI-NB", "scVI-ZINB", "MSE-AE", "PCA"]
ECDF_LEFT_END, ECDF_RIGHT_START = 0.05, 0.10          # the broken x axis of Fig. 6b
E_GENES = ["Pcdh15", "A230006K03Rik"]
MIN_DETECT = 0.02                                       # Fig. 6d: genes detected in >= 2% of cells
RHO_BOOT, RHO_BOOT_SEED = 2000, 0                      # bootstrap of rho over genes


def array_key(method):
    """gpAE-CRPS and CRPS are read on their CP10K-renormalised draws."""
    return method + "_renorm" if method in ("gpAE-CRPS", "CRPS") else method


# ----------------------------------------------------------------------------------- a
def fig6a(inp):
    """Long table: gene, expression level, method, quantile level, observed and reconstructed
    quantile."""
    gs = pd.read_csv(inp.path(EXTRACT + "gene_stats.tsv"), sep="\t")
    genes = gs.gene.tolist()
    qo = np.load(inp.path(EXTRACT + "quantiles_orig.npy"))
    qe = np.load(inp.path(EXTRACT_SCVI + "quantiles_orig.npy"))
    assert np.array_equal(qo, qe), "the originals of the two extractions differ"
    q = {}
    for m in QQ_METHODS:
        folder = EXTRACT_SCVI if m.startswith("scVI") else EXTRACT
        q[m] = np.load(inp.path(folder + f"quantiles_{array_key(m)}.npy"))
    rows = []
    for gene, level in QQ_GENES:
        j = genes.index(gene)
        for m in QQ_METHODS:
            rows.append(pd.DataFrame(dict(gene=gene, expression=level,
                                          mean_lognorm=gs.mean_lognorm[j],
                                          detect_frac=gs.detect_frac[j], method=m,
                                          quantile_level=QLEVELS, observed=qo[:, j],
                                          reconstructed=q[m][:, j])))
    return pd.concat(rows, ignore_index=True)


# ----------------------------------------------------------------------------------- b
def fig6b(inp):
    """Per-gene W1 of the six methods (wide), and per method its median, mean, the share of genes
    at or below the left axis end (0.05) and in the axis gap (0.05, 0.10); the right axis end."""
    genes = pd.read_csv(inp.path(PER_GENE + "gene_stats_original.tsv"), sep="\t").gene
    w = {m: np.load(inp.path(PER_GENE + f"w1_{array_key(m)}.npy")) for m in ECDF_METHODS}
    table = pd.DataFrame(dict(gene=genes, **w))
    d = {m: v.astype(np.float64) for m, v in w.items()}
    allw = np.concatenate([d[m] for m in ECDF_METHODS])
    rows = []
    for m in ECDF_METHODS:
        x = d[m]
        gap = (x > ECDF_LEFT_END) & (x < ECDF_RIGHT_START)
        rows.append(dict(method=m, n_genes=len(x), median=float(np.median(x)),
                         mean=float(np.mean(x)),
                         frac_at_most_left_end=float((x <= ECDF_LEFT_END).mean()),
                         frac_in_axis_gap=float(gap.mean())))
    right_end = float(np.nanpercentile(allw, 99.5))
    return table, pd.DataFrame(rows), right_end


# ----------------------------------------------------------------------------------- d
def per_gene_table(inp):
    """Per gene: mean expression and detection, the W1 of gpAE-CRPS (CP10K) and gpAE-NB, dW1,
    eligibility, and the gpAE-NB goodness of fit (D_ks, its p and BH q, zero fractions, mean
    squared Pearson residual)."""
    gs = pd.read_csv(inp.path(EXTRACT + "gene_stats.tsv"), sep="\t")
    g = pd.read_csv(inp.path(EXTRACT + "gof_gpAE-NB_10k.tsv"), sep="\t")
    assert list(g.gene) == list(gs.gene)
    w_crps = np.load(inp.path(EXTRACT + "w1_gpAE-CRPS_renorm.npy")).astype(np.float64)
    w_nb = np.load(inp.path(EXTRACT + "w1_gpAE-NB.npy")).astype(np.float64)
    df = pd.DataFrame(dict(gene=gs.gene, mean_lognorm=gs.mean_lognorm, detect_frac=gs.detect_frac,
                           w1_crps=w_crps, w1_ref=w_nb))
    df["dW1"] = df.w1_ref - df.w1_crps
    for c in ("D_ks", "ks_p", "ks_q", "obs0_frac", "exp0_frac", "excess_zero", "disp_fit"):
        df[c] = g[c].to_numpy()
    df["eligible"] = df.detect_frac >= MIN_DETECT
    return df


def partial_spearman(x, y, z):
    """Spearman correlation of x and y after regressing the ranks of both on the ranks of z."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)

    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        beta, *_ = np.linalg.lstsq(b1, a, rcond=None)
        # numpy's matmul can warn spuriously here (some BLAS builds); the result is finite
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            return a - b1 @ beta
    r, _ = spearmanr(resid(rx, rz), resid(ry, rz))
    return r


def binned_median(x, y, nbin=10, tail_qs=(0.95, 0.98, 0.995, 0.999, 1.0), min_n=3):
    """Equal-count bins (deciles of x plus upper-tail quantiles); per bin with more than min_n
    genes, the median x and median y."""
    edges = np.unique(np.concatenate([np.linspace(0.0, 0.9, nbin), np.asarray(tail_qs, float)]))
    qs = np.quantile(x, edges)
    mids, med = [], []
    for i in range(len(qs) - 1):
        m = (x >= qs[i]) & (x <= qs[i + 1])
        if m.sum() > min_n:
            mids.append(np.median(x[m]))
            med.append(np.median(y[m]))
    return np.array(mids), np.array(med)


def boot_rho_ci(x, y, n=RHO_BOOT, seed=RHO_BOOT_SEED):
    """95% interval of Spearman rho over n bootstrap resamples of the genes."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(x))
    rs = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        rs.append(spearmanr(x[b], y[b])[0])
    return np.quantile(rs, [0.025, 0.975])


def fig6d(df):
    """Binned medians and the summary numbers of the panel (eligible genes)."""
    el = df[df.eligible]
    x, y, cv = el.D_ks.to_numpy(), el.dW1.to_numpy(), el.mean_lognorm.to_numpy()
    mids, med = binned_median(x, y)
    ci = boot_rho_ci(x, y)
    summary = [("spearman_rho", spearmanr(x, y)[0]), ("rho_ci95_low", ci[0]),
               ("rho_ci95_high", ci[1]),
               ("partial_rho_given_mean_expression", partial_spearman(y, x, cv)),
               ("n_genes", len(df)), ("n_eligible", len(el)), ("median_dW1_eligible", np.median(y)),
               ("mean_dW1_eligible", np.mean(y)), ("frac_crps_better", (y > 0).mean()),
               ("median_D", np.median(x)), ("n_ks_rejected_q05", int((df.ks_q < 0.05).sum())),
               ("rho_with_zero_misfit", spearmanr(np.abs(el.excess_zero), y)[0]),
               ("rho_with_overdispersion", spearmanr(el.disp_fit, y)[0])]
    return (pd.DataFrame(dict(D_ks=mids, dW1=med)),
            pd.DataFrame(summary, columns=["quantity", "value"], dtype=object))


# ----------------------------------------------------------------------------------- e
def fig6e(inp, df):
    """Density histograms (40 edges on [0, the largest value of the three samples]) and the numbers
    the panel annotates, per gene."""
    v = np.load(inp.path(EXTRACT + "values_selected.npz"), allow_pickle=True)
    sel = list(v["genes"])
    df = df.set_index("gene")
    hist, ann = [], []
    for g in E_GENES:
        j = sel.index(g)
        xs = {"original": v["orig"][:, j],
              "gpAE-CRPS (CP10K)": v[f"x__{array_key('gpAE-CRPS')}"][:, j],
              "gpAE-NB": v["x__gpAE-NB"][:, j]}
        edges = np.linspace(0, max(max(x.max() for x in xs.values()), 1e-3), 40)
        for sample, x in xs.items():
            h, _ = np.histogram(x, bins=edges, density=True)
            hist.append(pd.DataFrame(dict(gene=g, sample=sample, bin_left=edges[:-1],
                                          bin_right=edges[1:], density=h)))
        r = df.loc[g]
        ann.append(dict(gene=g, dW1=float(r.dW1), D=float(r.D_ks), w1_crps=float(r.w1_crps),
                        w1_nb=float(r.w1_ref), detect=float(r.detect_frac),
                        mean_lognorm=float(r.mean_lognorm),
                        zero_frac_orig=float((xs["original"] == 0).mean()),
                        zero_frac_crps=float((xs["gpAE-CRPS (CP10K)"] == 0).mean()),
                        zero_frac_nb=float((xs["gpAE-NB"] == 0).mean())))
    return pd.concat(hist, ignore_index=True), pd.DataFrame(ann)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig6a(inp).to_csv(out / "fig6a.tsv", sep="\t", index=False)
    w1, w1_summary, right_end = fig6b(inp)
    w1.to_csv(out / "fig6b.tsv", sep="\t", index=False)
    w1_summary.to_csv(out / "fig6b_summary.tsv", sep="\t", index=False)
    df = per_gene_table(inp)
    df.rename(columns={"w1_crps": "w1_gpae_crps", "w1_ref": "w1_gpae_nb"}).to_csv(
        out / "fig6d.tsv", sep="\t", index=False)
    binned, d_summary = fig6d(df)
    binned.to_csv(out / "fig6d_binned_median.tsv", sep="\t", index=False)
    d_summary.to_csv(out / "fig6d_summary.tsv", sep="\t", index=False)
    hist, ann = fig6e(inp, df)
    hist.to_csv(out / "fig6e.tsv", sep="\t", index=False)
    ann.to_csv(out / "fig6e_annotations.tsv", sep="\t", index=False)
    rho = dict(d_summary.values)["spearman_rho"]
    text = [("Fig. 6b", "right end of the broken x axis: 99.5th percentile of the six methods' "
                        "per-gene W1", right_end),
            ("Fig. 6b", "genes", len(w1)),
            ("Fig. 6d", "Spearman rho of dW1 with the NB misfit D (eligible genes)", rho),
            ("Fig. 6d", "genes detected in at least 2% of the cells", int(df.eligible.sum()))]
    text += [("Fig. 6e", f"{q} of {r.gene}", getattr(r, q)) for r in ann.itertuples()
             for q in ("dW1", "D")]
    pd.DataFrame(text, columns=["item", "quantity", "value"], dtype=object).to_csv(
        out / "text_numbers.tsv", sep="\t", index=False)
    print(f"wrote fig6a.tsv, fig6b*.tsv, fig6d*.tsv, fig6e*.tsv and text_numbers.tsv to {out}")


if __name__ == "__main__":
    main()
