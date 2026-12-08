"""Per pair: how closely each model's pseudo-posteriors track the cross-fitted perturbation score.

`--mode reruns` (Extended Data Fig. 3c): per model and pseudo-posterior variant, Spearman rho over
the pair's guide-labelled cells between the cross-fitted perturbation score (top-50 signature) and
the pseudo-posterior of the model's classifier re-run (`probe_rerun.py`), and the AUROC of that
pseudo-posterior for the responders (cross-fitted perturbation score above the 95th percentile of
the pair's held-out control scores) against the pair's other cells, empty unless both groups have at
least 5 cells. Variants: `42` and `43` (the re-run's two RNG streams), `mean2` (their per-cell mean,
drawn in Extended Data Fig. 3c) and, with `--with-stored`, `stored` (the posteriors of gpAE's
training run; Replogle genome-wide, Extended Data Fig. 3b). For Santinha, the four arms of Fig. 3
(gpAE-NB, NB-VAE, gpAE-CRPS, CRPS) take their re-runs and `mean2` from `--santinha-cells`.

`--mode stored` (Extended Data Fig. 3b: Santinha, Shi, Frangieh, Replogle essential): per pair and
gpAE backbone, Spearman rho between the cross-fitted perturbation score and gpAE's own stored
pseudo-posterior (`post_nb`, `post_crps` of the features), empty with fewer than 8 finite cells or a
constant variable.

Inputs: --features (a folder of `response_score.py`: cells.csv.gz, arrays.npz, pairs.csv), and for
mode reruns --reruns (<model key>_rng<stream>/posteriors_rerun.tsv.gz) and --tiers (ct, pert,
tier). Output: --out, a TSV (gzip-compressed if the name ends in .gz).

Example (from the repository root):
  python -m analyses.posterior_response.pair_metrics --mode reruns \\
      --features <deposit>/analyses/posterior_response/response_score/frangieh \\
      --reruns <deposit>/analyses/posterior_response/probe_reruns/frangieh \\
      --tiers labels/tables/frangieh/tiers.csv --out pair_metrics_frangieh.tsv.gz
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr

MODELS = ["gpAE-NB", "NB-VAE", "scVI-NB", "gpAE-CRPS", "CRPS", "MSE-AE"]
KEY = {"gpAE-NB": "gpae_nb", "NB-VAE": "nbvae_unw", "scVI-NB": "scvi_nb", "gpAE-CRPS": "gpae_crps",
       "CRPS": "crps_unw", "MSE-AE": "mse_ae"}
# the Santinha per-cell table's column keys of the four arms of Fig. 3
SANTINHA_KEY = {"gpAE-NB": "nb_gpae", "NB-VAE": "nb_unw", "gpAE-CRPS": "crps_gpae",
                "CRPS": "crps_unw"}
STREAMS = (42, 43)
MIN_CLASS = 5           # responder AUROC only where a pair has >= 5 responders and >= 5 other cells
RESPONDER_QUANTILE = 0.95


def rerun_table(reruns, model, stream, santinha_cells=None):
    """One classifier re-run, indexed by cell_id: column posterior_rerun, and posterior_stored
    where the probed latent carried the posteriors of gpAE's training run."""
    if santinha_cells is not None and model in SANTINHA_KEY:
        col = f"posterior__{SANTINHA_KEY[model]}__probe_rerun_rng{stream}"
        m = pd.read_csv(santinha_cells, sep="\t", usecols=["cell_id", col])
        return m.set_index("cell_id").rename(columns={col: "posterior_rerun"})
    f = os.path.join(reruns, f"{KEY[model]}_rng{stream}", "posteriors_rerun.tsv.gz")
    return pd.read_csv(f, sep="\t").set_index("cell_id")


def percell(features, reruns, models=MODELS, santinha_cells=None, with_stored=False):
    """The guide-labelled cells of every pair: cross-fitted perturbation score z50, each model's
    pseudo-posterior per stream and their per-cell mean (`mean2`), and with `with_stored` the
    posteriors stored by training. Returns (cells, pairs, z50 of the held-out controls, models with
    stored posteriors)."""
    c = pd.read_csv(os.path.join(features, "cells.csv.gz"),
                    usecols=["idx", "obs_name"]).set_index("idx")
    a = np.load(os.path.join(features, "arrays.npz"), allow_pickle=True)
    pairs = pd.read_csv(os.path.join(features, "pairs.csv"))
    names = c.loc[a["pos_idx"], "obs_name"].values
    out = pd.DataFrame({"cell_id": names, "z50": a["z50_pos"]})
    out["ct"] = np.repeat(pairs.ct.values, pairs.n_pos.values)
    out["pert"] = np.repeat(pairs.pert.values, pairs.n_pos.values)
    assert len(out) == pairs.n_pos.sum() and \
        (pairs.off_pos.values == np.r_[0, np.cumsum(pairs.n_pos.values)[:-1]]).all()
    stored = {}
    for model in models:
        for s in STREAMS:
            f = rerun_table(reruns, model, s, santinha_cells)
            p = f.posterior_rerun.reindex(out.cell_id)
            assert p.notna().all(), (model, s)
            out[f"{model}|{s}"] = p.values
            if with_stored and "posterior_stored" in f.columns and model not in stored:
                stored[model] = f.posterior_stored.reindex(out.cell_id).values
        out[f"{model}|mean2"] = (out[f"{model}|{STREAMS[0]}"] + out[f"{model}|{STREAMS[1]}"]) / 2
        if santinha_cells is not None and model in SANTINHA_KEY:
            # the Santinha table's own mean column (its rounding), equal to the mean above within
            # 1e-7
            col = f"posterior__{SANTINHA_KEY[model]}__probe_rerun_mean2"
            m2 = pd.read_csv(santinha_cells, sep="\t", usecols=["cell_id",
                                                                col]).set_index("cell_id")
            v = m2.iloc[:, 0].reindex(out.cell_id).values
            assert np.max(np.abs(v - out[f"{model}|mean2"].values)) < 1e-7
            out[f"{model}|mean2"] = v
    for model, v in stored.items():
        out[f"{model}|stored"] = v
    return out, pairs, a["z50_ctrl"], sorted(stored)


def pair_metrics(features, reruns, tiers, models=MODELS, santinha_cells=None, with_stored=False):
    """Per pair x model x variant: Spearman rho(z50, pseudo-posterior) over the pair's
    guide-labelled cells, and the responder AUROC (NaN when either class has fewer than MIN_CLASS
    cells)."""
    from sklearn.metrics import roc_auc_score
    pc, pairs, zc, stored = percell(features, reruns, models, santinha_cells, with_stored)
    rows = []
    for r, (key, g) in zip(pairs.itertuples(), pc.groupby(["ct", "pert"], sort=False)):
        assert key == (r.ct, r.pert)
        thr = float(np.quantile(zc[r.off_ctrl:r.off_ctrl + r.n_ctrl], RESPONDER_QUANTILE))
        resp = (g.z50.values > thr)
        ok = resp.sum() >= MIN_CLASS and (~resp).sum() >= MIN_CLASS
        for model in models:
            for v in ("42", "43", "mean2") + (("stored",) if model in stored else ()):
                post = g[f"{model}|{v}"].values
                rows.append(dict(ct=r.ct, pert=r.pert, model=model, variant=v, n=len(g),
                                 n_resp=int(resp.sum()), thr=thr,
                                 rho=spearmanr(g.z50.values, post).correlation,
                                 auc=roc_auc_score(resp, post) if ok else np.nan))
    m = pd.DataFrame(rows).merge(tiers, on=["ct", "pert"], how="left", validate="many_to_one")
    assert m.tier.notna().all()
    return m


def spear(x, y):
    """Spearman rho on the finite cells; NaN with fewer than 8 or a constant variable."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 8 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(np.corrcoef(stats.rankdata(x[m]), stats.rankdata(y[m]))[0, 1])


def stored_rho(features):
    """Per pair and gpAE backbone: Spearman rho between the cross-fitted perturbation score z50 and
    gpAE's stored pseudo-posterior over the pair's guide-labelled cells (`rho_r_z_pos`)."""
    cells = pd.read_csv(os.path.join(features, "cells.csv.gz"), index_col="idx", low_memory=False)
    fp = pd.read_csv(os.path.join(features, "pairs.csv"))
    a = np.load(os.path.join(features, "arrays.npz"), allow_pickle=False)
    rows = []
    for bb in ("nb", "crps"):
        post = cells[f"post_{bb}"].values
        for _, q in fp.iterrows():
            pidx = a["pos_idx"][q.off_pos:q.off_pos + q.n_pos]
            z_p = a["z50_pos"][q.off_pos:q.off_pos + q.n_pos].astype(float)
            r = post[pidx].astype(float)
            rows.append(dict(ct=q.ct, pert=q.pert, backbone=bb, n_pos=int(q.n_pos),
                             rho_r_z_pos=spear(r, z_p)))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("reruns", "stored"))
    ap.add_argument("--features", required=True,
                    help="response-score folder (cells.csv.gz, arrays.npz, pairs.csv)")
    ap.add_argument("--reruns", help="folder of the classifier re-runs (mode reruns)")
    ap.add_argument("--tiers", help="tier table with columns ct, pert, tier (mode reruns)")
    ap.add_argument("--santinha-cells",
                    help="the Santinha per-cell table (mode reruns, Santinha only)")
    ap.add_argument("--with-stored", action="store_true",
                    help="add the variant `stored` from the re-run files (Replogle genome-wide)")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--expect-pairs", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    if a.mode == "reruns":
        if not (a.reruns and a.tiers):
            raise SystemExit("--mode reruns needs --reruns and --tiers")
        models = [x for x in a.models.split(",") if x]
        assert all(x in MODELS for x in models), models
        tiers = pd.read_csv(a.tiers)[["ct", "pert", "tier"]]
        out = pair_metrics(a.features, a.reruns, tiers, models, a.santinha_cells, a.with_stored)
        n_pairs = out[["ct", "pert"]].drop_duplicates().shape[0]
    else:
        out = stored_rho(a.features)
        n_pairs = len(out) // 2
    if a.expect_pairs is not None:
        assert n_pairs == a.expect_pairs, (n_pairs, a.expect_pairs)
    out.to_csv(a.out, sep="\t", index=False)
    print(f"{n_pairs} pairs, {len(out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
