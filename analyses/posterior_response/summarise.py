"""Source data of Extended Data Fig. 3a (Replogle essential), 3b and 3c.

Reads only the files listed in inputs.tsv, from a data-deposit root, and writes:
  - ed3a_replogle_essential_umap_summary.tsv (Extended Data Fig. 3a, Replogle essential block):
    cells in each UMAP, shown and coloured by the perturbation score, median score and median
    pseudo-posterior;
  - ed3a_replogle_essential_umap_cells.tsv.gz: the 40,000 shown cells of each column with UMAP
    coordinates, perturbation score (empty for grey cells) and pseudo-posterior;
  - ed3b_rho_by_tier.tsv (Extended Data Fig. 3b): per dataset and tier, the pairs' Spearman rho
    between cross-fitted perturbation score and gpAE's stored pseudo-posterior (n, median,
    quartiles);
  - ed3c_delta_by_tier.tsv (Extended Data Fig. 3c): per dataset, contrast and tier, the per-pair
    difference gpAE minus its unweighted counterpart (drawn: metric rho, variant mean2);
  - ed3c_delta_mean_ci.tsv: mean difference per tier with a pair-bootstrap 95% CI (not drawn);
  - text_numbers.tsv: the numbers printed in the caption of Extended Data Fig. 3a.

Example (from the repository root):
  python -m analyses.posterior_response.summarise --inputs <deposit root> --out-dir <dir>
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
D = "analyses/posterior_response"
DATASETS = ["santinha", "shi", "frangieh", "replogle_essential", "replogle_genome_wide"]
NAME = {"santinha": "Santinha", "shi": "Shi", "frangieh": "Frangieh",
        "replogle_essential": "Replogle essential", "replogle_genome_wide": "Replogle genome-wide"}
TIERS = ["ND", "WEAK", "MID", "STRONG"]
TIER_TABLE = {"santinha": "labels/tables/santinha/tiers.csv", "shi": "labels/tables/shi/tiers.csv",
              "frangieh": "labels/tables/frangieh/tiers.csv",
              "replogle_essential": "labels/tables/replogle_essential/tiers.csv",
              "replogle_genome_wide": "labels/tables/replogle_genome_wide/tiers_detail.csv"}
GENOME_WIDE_PAIRS = 8916
# Extended Data Fig. 3c: the models, the contrasts drawn (top, bottom row) and the further contrasts
# of the CI table
MODELS = ["gpAE-NB", "NB-VAE", "scVI-NB", "gpAE-CRPS", "CRPS", "MSE-AE"]
CONTRASTS = [("gpAE-NB", "NB-VAE"), ("gpAE-NB", "scVI-NB"), ("gpAE-CRPS", "CRPS"),
             ("gpAE-CRPS", "MSE-AE")]
EXTRA_CONTRASTS = [("gpAE-CRPS", "scVI-NB")]
PANEL_CONTRASTS = [("gpAE-NB", "NB-VAE"), ("gpAE-CRPS", "CRPS")]
# the bootstrap of the CI table: one stream (seed 0) for the four datasets, its own for genome-wide
CI_GROUPS = (["santinha", "shi", "frangieh", "replogle_essential"], ["replogle_genome_wide"])
BOOT_B, BOOT_SEED = 10000, 0
# Extended Data Fig. 3a, Replogle essential block
UMAP_MODELS = [("CRPS", "crps_unw"), ("gpAE-CRPS", "gpae_crps"), ("NB-VAE", "nbvae_unw"),
               ("gpAE-NB", "gpae_nb")]
# the same 40,000 cells in every column, drawn with default_rng(0)
N_SHOW, SHOW_SEED = 40000, 0
SCORE_CLIP = (0.8, 1.4)             # colour scale of the perturbation score (caption)


# ---------------------------------------------------------------------------------------- tiers
def tier_table(inp, ds):
    """(ct, pert) -> tier. Santinha: its 12 validated pairs by DEG count, ND the other 72."""
    t = pd.read_csv(inp.path(TIER_TABLE[ds]))[["ct", "pert", "tier"]]
    if ds == "santinha":
        assert t.tier.value_counts().to_dict() == {"ND": 72, "MID": 5, "STRONG": 4, "WEAK": 3}
    if ds == "replogle_genome_wide":
        assert len(t) == GENOME_WIDE_PAIRS and set(t.tier) == set(TIERS)
    return t


# ----------------------------------------------------------------------- per-pair metric tables
def pair_metrics(inp, ds):
    """The per-pair metric table of a dataset (pair_metrics.py --mode reruns). The four datasets'
    tables are read with pandas' default float parser and the genome-wide table with the round-trip
    parser, as the figure's numbers were computed from them."""
    f = inp.path(f"{D}/pair_metrics/pair_metrics_{ds}.tsv.gz")
    if ds == "replogle_genome_wide":
        m = pd.read_csv(f, sep="\t", float_precision="round_trip")
        n = m.groupby(["model", "variant"]).size()
        want = {(mo, v) for mo in MODELS for v in ("42", "43", "mean2")} | \
            {("gpAE-NB", "stored"), ("gpAE-CRPS", "stored")}
        assert set(n.index) == want and (n == GENOME_WIDE_PAIRS).all(), n
        t = m[["ct", "pert", "tier"]].drop_duplicates().merge(
            tier_table(inp, ds), on=["ct", "pert"], how="outer", suffixes=("", "_t"),
            validate="one_to_one")
        assert len(t) == GENOME_WIDE_PAIRS and (t.tier == t.tier_t).all(), "tiers != tier table"
        return m
    return pd.read_csv(f, sep="\t")


# ------------------------------------------------------------------------ Extended Data Fig. 3b
def stored_rho(inp, ds, backbone):
    """Per pair: rho between the cross-fitted perturbation score and gpAE's stored pseudo-posterior,
    with the tier. Santinha, Shi, Frangieh, Replogle essential: the per-pair table of the
    pseudo-posterior analysis (column rho_r_z_pos); Replogle genome-wide: the variant `stored` of
    its per-pair metric table."""
    if ds == "replogle_genome_wide":
        m = pair_metrics(inp, ds)
        j = m[(m.model == {"nb": "gpAE-NB",
                           "crps": "gpAE-CRPS"}[backbone]) & (m.variant == "stored")]
        j = j[["ct", "pert", "tier", "rho", "n"]].rename(columns={"rho": "rho_r_z_pos",
                                                                  "n": "n_pos"})
        assert len(j) == GENOME_WIDE_PAIRS and not j.duplicated(["ct", "pert"]).any()
        return j
    t = pd.read_csv(inp.path(f"{D}/pseudo_posterior_per_pair/per_pair_{ds}.csv"))
    t = t[t.backbone == backbone][["ct", "pert", "pos", "tier", "rho_r_z_pos", "n_pos"]].rename(
        columns={"tier": "tier_table"})
    tt = tier_table(inp, ds)
    j = t.merge(tt, on=["ct", "pert"], how="left", validate="one_to_one")
    assert j.tier.notna().all() and len(j) == len(tt)
    if ds == "santinha":
        assert ((j.tier != "ND") == j.pos.astype(bool)).all(), "Santinha tiers != validated pairs"
    else:
        assert (j.tier == j.tier_table).all(), f"{ds}: tiers differ from the per-pair table"
    return j


def ed3b(inp):
    rows = []
    for backbone, model in (("nb", "gpAE-NB"), ("crps", "gpAE-CRPS")):
        for ds in DATASETS:
            j = stored_rho(inp, ds, backbone)
            for tr in TIERS:
                v = j[j.tier == tr].rho_r_z_pos.dropna().values
                rows.append(dict(model=model, dataset=NAME[ds], tier=tr, n=len(v),
                                 median=float(np.median(v)), q25=float(np.quantile(v, .25)),
                                 q75=float(np.quantile(v, .75)),
                                 n_nan=int(j[j.tier == tr].rho_r_z_pos.isna().sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------ Extended Data Fig. 3c
def deltas(inp, metric="rho", variant="mean2", datasets=DATASETS,
           contrasts=CONTRASTS + EXTRA_CONTRASTS):
    """Per dataset x contrast x pair: metric(gpAE) - metric(comparator), with the tier."""
    out = []
    for ds in datasets:
        m = pair_metrics(inp, ds)
        w = m[m.variant == variant].pivot_table(index=["ct", "pert", "tier"], columns="model",
                                                values=metric).reset_index()
        for a, b in contrasts:
            d = w[["ct", "pert", "tier"]].copy()
            d["a"], d["b"] = w[a], w[b]
            d["delta"] = w[a] - w[b]
            d["dataset"], d["contrast"] = ds, f"{a} - {b}"
            out.append(d)
    return pd.concat(out, ignore_index=True)


def delta_rows(inp, metric, variant):
    """The drawn contrasts per dataset and tier: n, median, mean, pairs above 0, and the median of
    each arm."""
    D_ = deltas(inp, metric, variant, DATASETS, contrasts=PANEL_CONTRASTS)
    rows = []
    for ds in DATASETS:
        dd = D_[D_.dataset == ds]
        for a, b in PANEL_CONTRASTS:
            for t in TIERS:
                s = dd[(dd.contrast == f"{a} - {b}") & (dd.tier == t)]
                v = s.delta.dropna().values
                rows.append(dict(metric=metric, variant=variant, dataset=NAME[ds],
                                 contrast=f"{a} - {b}",
                                 tier=t, n=len(v), n_nan=int(s.delta.isna().sum()),
                                 median=float(np.median(v)) if len(v) else np.nan,
                                 mean=float(np.mean(v)) if len(v) else np.nan,
                                 n_pos=int((v > 0).sum()),
                                 frac_pos=float((v > 0).mean()) if len(v) else np.nan,
                                 median_a=float(np.nanmedian(s.a)),
                                 median_b=float(np.nanmedian(s.b))))
    return rows


def ci_table(inp, metric="rho", variant="mean2", B=BOOT_B, seed=BOOT_SEED, datasets=CI_GROUPS[0]):
    """Mean paired difference per dataset x contrast x tier with a pair-bootstrap 95% CI (B
    resamples of the tier's pairs), and the specificity: mean difference over WEAK + MID + STRONG
    minus mean difference over ND (the two groups resampled separately)."""
    D_ = deltas(inp, metric, variant, datasets)
    rng = np.random.default_rng(seed)
    rows = []

    def boot_means(v):
        out = np.empty(B)
        for i in range(0, B, 1000):
            k = min(1000, B - i)
            out[i:i + k] = v[rng.integers(0, len(v), size=(k, len(v)))].mean(axis=1)
        return out
    for (ds, c), g in D_.groupby(["dataset", "contrast"], sort=False):
        bt = {}
        for t in TIERS:
            v = g[g.tier == t].delta.dropna().values
            bt[t] = boot_means(v)
            lo, hi = np.quantile(bt[t], [0.025, 0.975])
            rows.append(dict(metric=metric, variant=variant, dataset=NAME[ds], contrast=c, tier=t,
                             n=len(v), mean=float(v.mean()), ci_lo=float(lo), ci_hi=float(hi),
                             median=float(np.median(v)), n_pos=int((v > 0).sum())))
        pos = g[g.tier != "ND"].delta.dropna().values
        bp = boot_means(pos)
        spec = bp - bt["ND"]
        lo, hi = np.quantile(spec, [0.025, 0.975])
        nd = g[g.tier == "ND"].delta.dropna().values
        rows.append(dict(metric=metric, variant=variant, dataset=NAME[ds], contrast=c,
                         tier="specificity (WEAK+MID+STRONG - ND)", n=len(pos),
                         mean=float(pos.mean() - nd.mean()), ci_lo=float(lo), ci_hi=float(hi),
                         median=np.nan, n_pos=np.nan))
    return rows


def ed3c(inp):
    rows = []
    for metric, variant in (("rho", "mean2"), ("rho", "42"), ("rho", "43"), ("auc", "mean2")):
        rows += delta_rows(inp, metric, variant)
    ci = [r for grp in CI_GROUPS for met in ("rho", "auc") for r in ci_table(inp, met,
                                                                             datasets=grp)]
    return pd.DataFrame(rows), pd.DataFrame(ci)


# ------------------------------------------------------------------------ Extended Data Fig. 3a
def ed3a(inp):
    """Replogle essential block: one joint UMAP per model (fit on every cell), the same 40,000 cells
    shown in every column; score of the cells of ED pairs; pseudo-posterior: gpAE's stored one, the
    unweighted models' classifier re-run (stream 42)."""
    def coords(key):
        f = inp.path(f"{D}/umap/replogle_essential/umap_{key}_joint.tsv.gz")
        return pd.read_csv(f, sep="\t").set_index("cell_id")[["umap1", "umap2"]]
    ref = coords("gpae_nb")
    rng = np.random.default_rng(SHOW_SEED)
    show = ref.index.values[np.sort(rng.choice(len(ref), size=min(N_SHOW, len(ref)),
                                               replace=False))]
    sc = pd.read_csv(inp.path(f"{D}/perturbation_score/replogle_essential/pert_scores.tsv.gz"),
                     sep="\t").set_index("cell_id").score_wilcox25
    st = pd.read_csv(inp.path(f"{D}/response_score/replogle_essential/cells.csv.gz"),
                     usecols=["obs_name", "is_ctrl", "post_nb", "post_crps"]).set_index("obs_name")
    rows, cells = [], []
    for name, key in UMAP_MODELS:
        xy_all = coords(key)
        assert set(xy_all.index) == set(ref.index), key
        if key.startswith("gpae"):
            post = st.loc[show, "post_nb" if key == "gpae_nb" else "post_crps"]
        else:
            f = inp.path(f"{D}/probe_reruns/replogle_essential/{key}_rng42/posteriors_rerun.tsv.gz")
            post = pd.read_csv(f, sep="\t").set_index("cell_id").posterior_rerun.reindex(show)
        assert post.notna().all()
        xy = xy_all.loc[show].values
        score = sc.reindex(show).values
        g = np.isnan(score)
        v = score[~g]
        rows.append(dict(dataset=NAME["replogle_essential"], model=name, n_cells=len(xy_all),
                         n_shown=len(xy), n_score_coloured=int((~g).sum()),
                         score_median=float(np.median(v)),
                         posterior_median=float(np.median(post.values))))
        cells.append(pd.DataFrame({"model": name, "cell_id": show, "umap1": xy[:, 0],
                                   "umap2": xy[:, 1],
                                   "perturbation_score": score, "pseudo_posterior": post.values}))
    return pd.DataFrame(rows), pd.concat(cells, ignore_index=True)


def text_numbers(a):
    n_fit = a.n_cells.unique()
    n_show = a.n_shown.unique()
    assert len(n_fit) == 1 and len(n_show) == 1
    item = "Extended Data Fig. 3a"
    return pd.DataFrame([      # values as text, so that counts keep their integer form
        dict(item=item, quantity="Replogle essential: cells in each UMAP fit",
             value=str(int(n_fit[0]))),
        dict(item=item, quantity="Replogle essential: cells shown in every column",
             value=str(int(n_show[0]))),
        dict(item=item, quantity="perturbation score colour scale, lower end",
             value=str(SCORE_CLIP[0])),
        dict(item=item, quantity="perturbation score colour scale, upper end",
             value=str(SCORE_CLIP[1])),
    ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="the data-deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check", action="store_true",
                    help="compare sizes and md5s with inputs.tsv first")
    a = ap.parse_args(argv)
    inp = Inputs(HERE, a.inputs, check=a.check)
    out = Path(a.out_dir)
    os.makedirs(out, exist_ok=True)
    s3a, c3a = ed3a(inp)
    s3a.to_csv(out / "ed3a_replogle_essential_umap_summary.tsv", sep="\t", index=False)
    # a fixed gzip timestamp makes the file identical across runs
    c3a.to_csv(out / "ed3a_replogle_essential_umap_cells.tsv.gz", sep="\t", index=False,
               compression={"method": "gzip", "mtime": 0})
    ed3b(inp).to_csv(out / "ed3b_rho_by_tier.tsv", sep="\t", index=False)
    d3c, ci3c = ed3c(inp)
    d3c.to_csv(out / "ed3c_delta_by_tier.tsv", sep="\t", index=False)
    ci3c.to_csv(out / "ed3c_delta_mean_ci.tsv", sep="\t", index=False)
    text_numbers(s3a).to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print(f"wrote 6 tables to {out}")


if __name__ == "__main__":
    main()
