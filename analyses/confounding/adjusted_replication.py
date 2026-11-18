"""Do Shi's pertscan-only calls replicate in the same gene's other cell types, before and after
adjusting for animal, library and batch concentration? (Supplementary Table 14c)

Each Shi perturbation-cell type pair (arm X) is scored by the pertscan z of the same gene in the
other cell types (Y; the mean over the other cell types that tested the gene). Those cells and
controls never entered the call of X. The score is turned into a percentile rank over the arms of
three detection categories (pertscan only, both tests, neither) and regressed on the category by
ordinary least squares with gene-clustered standard errors:
  model 1  rank ~ pertscan-only + both + log n(X) + log n(Y) + cell type
  model 2  model 1 + the concentration z of X's cells over animals, libraries and batches
           (label_concentration.py)
The table holds the pertscan-only coefficient, its 95% CI and p of each model.

Inputs:
  --master            the Shi master table of Fig. 2 (master_shi.tsv: partition, partition_label,
                      arm, null_arm, category, pertscan_z, n_cells, deg_n, retained_ge76)
  --label-concentration  label_concentration.py's table (label_covariate_confounding.tsv)
Output: <out-dir>/adjusted_replication.tsv (analysis, score, model, psonly_coef, lo, hi, p, n).

Example:
    python -m analyses.confounding.adjusted_replication --master master_shi.tsv \\
        --label-concentration label_covariate_confounding.tsv --out-dir out/
"""
import argparse
import os

import numpy as np
import pandas as pd

CATEGORY = {"PertScan-only": "PS-only", "both": "both", "neither": "ND", "E-test-only": "E-only"}
COVARIATE_COLUMN = {"source": "conf_z_mouse", "sample_label": "conf_z_library",
                    "batch": "conf_z_batch"}
MODELS = [
    ("rk ~ psonly + both + logn + lognY + C(partition)",
     "pct-rank OLS ~ category + log n (X, Y) + cell type"),
    ("rk ~ psonly + both + logn + lognY + C(partition)"
     " + conf_z_mouse + conf_z_library + conf_z_batch",
     "... + mouse / library / batch concentration of X"),
]


def concentration_columns(conc):
    """Per (partition_label, arm): the concentration z over animals, libraries and batches."""
    cf = conc.pivot_table(index=["cell_type", "target"], columns="covariate",
                          values="z").reset_index()
    return cf.rename(columns=dict(COVARIATE_COLUMN, cell_type="partition_label", target="arm"))


def replication_scores(master, conc):
    """One row per arm whose gene was tested in at least one other cell type."""
    m = master.merge(concentration_columns(conc), on=["partition_label", "arm"], how="left")
    m = m[~m.null_arm.astype(bool)].copy()
    m["cat"] = m.category.map(CATEGORY)
    zz = m.pivot_table(index="arm", columns="partition", values="pertscan_z")
    nn = m.pivot_table(index="arm", columns="partition", values="n_cells")
    rec = []
    for _, x in m.iterrows():
        others = [p for p in zz.columns if p != x.partition and np.isfinite(zz.loc[x.arm, p])]
        if not others:
            continue
        rec.append(dict(gene=x.arm, partition=x.partition, cat=x["cat"], deg_n=x.deg_n,
                        n_cells=x.n_cells,
                        retained=x.retained_ge76, zY=np.mean([zz.loc[x.arm, p] for p in others]),
                        lognY=np.mean([np.log(nn.loc[x.arm, p]) for p in others]),
                        n_other=len(others),
                        conf_z_mouse=x.conf_z_mouse, conf_z_library=x.conf_z_library,
                        conf_z_batch=x.conf_z_batch))
    return pd.DataFrame(rec)


def fit_models(scores):
    """The two OLS models of the module docstring; one row per model."""
    import statsmodels.formula.api as smf
    d = scores[scores.cat.isin(["PS-only", "both", "ND"])]
    d = d.dropna(subset=["conf_z_mouse", "conf_z_library", "conf_z_batch"]).copy()
    d["rk"] = d.zY.rank(pct=True)
    d["psonly"] = (d.cat == "PS-only").astype(float)
    d["both"] = (d.cat == "both").astype(float)
    d["logn"] = np.log(d.n_cells)
    rows = []
    for form, name in MODELS:
        f = smf.ols(form, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.gene)[0]})
        ci = f.conf_int().loc["psonly"]
        rows.append(dict(analysis="B Shi", score="zY", model=name, psonly_coef=f.params.psonly,
                         lo=ci[0], hi=ci[1],
                         p=f.pvalues.psonly, n=len(d)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--master", required=True,
                    help="the Shi master table of Fig. 2 (master_shi.tsv)")
    ap.add_argument("--label-concentration", required=True,
                    help="label_concentration.py's output table")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    master = pd.read_csv(a.master, sep="\t")
    conc = pd.read_csv(a.label_concentration, sep="\t")
    out = fit_models(replication_scores(master, conc))
    path = os.path.join(a.out_dir, "adjusted_replication.tsv")
    out.to_csv(path, sep="\t", index=False)
    print(out[["model", "psonly_coef", "lo", "hi", "n"]].to_string(index=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
