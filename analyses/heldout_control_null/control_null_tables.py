"""Per-seed AUPRC under the held-out control null: the tables that summarise.py reads.

For every fit (a method and seed scored by score_control_null.py) and statistic: the AUPRC (and
AUROC) of z against the benchmark's labels, all pairs pooled ("pooled"), per tier (WEAK, MID,
STRONG: the tier's positives against all negatives), per cell type ("partition:<cell type>") and
the mean of the per-cell-type AUPRCs ("macro"). A scope is scored only with at least 5 pairs, 2
positives and 2 negatives (else NaN). Then mean, s.d., minimum and maximum over seeds.

Checks (all before anything is written): every fit holds exactly the pairs of the tier table,
three statistics, 200 null draws per size and finite z.

Inputs: --fits, a TSV with the columns method (gpae_nb, gpae_crps, nbvae_unw, crps_unw, mse,
scvi_nb, scvi_zinb, cvi, cvip or pca), seed and path (the fit's per_pert_control_null.csv);
--tiers, the dataset's tier table (ct, pert, ed, tier). Outputs: <out-prefix>_perseed.tsv and
<out-prefix>_summary.tsv.

Example:
  python -m analyses.heldout_control_null.control_null_tables --dataset replogle_genome_wide \\
      --fits fits.tsv --tiers labels/tables/replogle_genome_wide/tiers.csv \\
      --out-prefix tables/heldout_replogle_genome_wide
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

LABEL = {"gpae_nb": "gpAE-NB", "gpae_crps": "gpAE-CRPS", "nbvae_unw": "NB-VAE", "crps_unw": "CRPS",
         "mse": "MSE-AE", "scvi_nb": "scVI-NB", "scvi_zinb": "scVI-ZINB", "cvi": "ContrastiveVI",
         "cvip": "ContrastiveVI+", "pca": "PCA (fixed)"}
ORDER = list(LABEL)
STATS = {"l2", "energy", "silhouette"}
NULL_DRAWS = 200


def disc(y, s):
    """(AUPRC, AUROC, pairs, positives, negatives); NaN with fewer than 5 pairs, 2 positives or 2
    negatives."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if len(s) < 5 or y.sum() < 2 or (~y).sum() < 2:
        return np.nan, np.nan, len(s), int(y.sum()), int((~y).sum())
    return (float(average_precision_score(y, s)), float(roc_auc_score(y, s)), len(s), int(y.sum()),
            int((~y).sum()))


def long_table(fits, tiers, dataset, variant="heldout_control_null"):
    """The z of every fit, with the tier table's labels; checked."""
    lab = tiers.set_index(["cell_type", "perturbation"]).ed
    universe = set(lab.index)
    frames = []
    for r in fits.itertuples(index=False):
        x = pd.read_csv(r.path)
        if set(x.seed.astype(int)) != {int(r.seed)} or set(x.null_draws) != {NULL_DRAWS}:
            raise ValueError(f"{r.path}: seed or null draws differ from the fits table")
        if set(x.statistic) != STATS:
            raise ValueError(f"{r.path}: statistics {set(x.statistic)}")
        for st, g in x.groupby("statistic"):
            pairs = list(zip(g.cell_type.astype(str), g.perturbation.astype(str)))
            if len(pairs) != len(set(pairs)) or set(pairs) != universe or \
                    not np.isfinite(g.z.to_numpy(float)).all():
                raise ValueError(f"{r.path} {st}: pairs differ from the tier table, or "
                                 f"non-finite z")
        keys = list(zip(x.cell_type.astype(str), x.perturbation.astype(str)))
        frames.append(pd.DataFrame(dict(dataset=dataset, variant=variant, method=r.method,
                                        seed=int(r.seed), statistic=x.statistic,
                                        cell_type=x.cell_type.astype(str),
                                        perturbation=x.perturbation.astype(str),
                                        z=x.z.astype(float), in_eval=True,
                                        is_tp=lab.loc[keys].to_numpy())))
    return pd.concat(frames, ignore_index=True)


def per_seed(df, tiers):
    ref = tiers.set_index(["cell_type", "perturbation"])
    rows = []
    for (ds, var, m, s, st), g in df.groupby(["dataset", "variant", "method", "seed", "statistic"]):
        g = g[g.in_eval.astype(bool)].copy()
        g["tier"] = ref.loc[list(zip(g.cell_type, g.perturbation)), "tier"].to_numpy()
        y = g.is_tp.astype(bool).to_numpy()
        z = g.z.to_numpy(dtype=float)
        base = dict(dataset=ds, variant=var, label_set="ED_ND", method=m,
                    method_label=LABEL.get(m, m), seed=int(s), statistic=st)

        def add(scope, mask):
            ap, au, n, npos, nneg = disc(y[mask], z[mask])
            rows.append(dict(base, scope=scope, AP=ap, AUROC=au, n=n, n_pos=npos, n_neg=nneg))
            return ap
        add("pooled", np.ones(len(g), bool))
        for t in ("WEAK", "MID", "STRONG"):
            add(t, (g.tier.to_numpy() == t) | ~y)
        parts = []
        for ct in sorted(g.cell_type.unique()):
            parts.append(add(f"partition:{ct}", g.cell_type.to_numpy() == ct))
        parts = [p for p in parts if np.isfinite(p)]
        rows.append(dict(base, scope="macro", AP=float(np.mean(parts)) if parts else np.nan,
                         AUROC=np.nan, n=len(parts), n_pos=np.nan, n_neg=np.nan))
    return pd.DataFrame(rows)


def summarise(ps):
    out = []
    keys = ["dataset", "variant", "label_set", "method", "method_label", "statistic", "scope"]
    for k, g in ps.groupby(keys, sort=False):
        r = dict(zip(keys, k))
        for metric in ("AP", "AUROC"):
            a = g[metric].dropna().to_numpy(float)
            r.update({f"{metric}_mean": a.mean() if len(a) else np.nan,
                      f"{metric}_sd": a.std(ddof=1) if len(a) > 1 else np.nan,
                      f"{metric}_min": a.min() if len(a) else np.nan,
                      f"{metric}_max": a.max() if len(a) else np.nan})
        r["n_seeds"] = int(g["AP"].notna().sum())
        r["seeds"] = ",".join(str(x) for x in sorted(g.seed.unique()))
        r["n_pos"] = g["n_pos"].iloc[0]
        r["n"] = g["n"].iloc[0]
        out.append(r)
    s = pd.DataFrame(out)
    s["_o"] = s.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    return s.sort_values(["dataset", "variant", "label_set", "statistic", "scope", "_o"]).drop(
        columns="_o")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset", required=True, help="dataset name written into the tables")
    p.add_argument("--fits", required=True, help="TSV: method, seed, path")
    p.add_argument("--tiers", required=True, help="tier table (ct, pert, ed, tier)")
    p.add_argument("--out-prefix", required=True)
    a = p.parse_args()
    tiers = pd.read_csv(a.tiers).rename(columns={"ct": "cell_type", "pert": "perturbation"})
    tiers["cell_type"] = tiers.cell_type.astype(str)
    tiers["perturbation"] = tiers.perturbation.astype(str)
    tiers["ed"] = tiers.ed.astype(str).str.lower().isin({"true", "1"})
    fits = pd.read_csv(a.fits, sep="\t")
    ps = per_seed(long_table(fits, tiers, a.dataset), tiers)
    sm = summarise(ps)
    for suffix, d in (("_perseed.tsv", ps), ("_summary.tsv", sm)):
        if os.path.exists(a.out_prefix + suffix):
            raise FileExistsError(a.out_prefix + suffix)
        d.to_csv(a.out_prefix + suffix, sep="\t", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
