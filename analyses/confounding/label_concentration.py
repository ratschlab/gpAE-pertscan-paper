"""Concentration of each perturbation's cells over animals, libraries and batches in Shi
(Supplementary Table 14a).

pertscan's permutation null draws a perturbation's cells as a random sample of the cell type's
cells. That null is too narrow if a perturbation's cells came mainly from some animals, libraries
or batches. This script measures, per cell type, perturbation and covariate, how concentrated the
perturbation's cells are over the covariate's levels and compares it with pertscan's own shuffle.

Statistic. For perturbation k with n_k cells and pool proportions p_j over the J levels,
X2_k = sum_j (O_kj - n_k p_j)^2 / (n_k p_j). Many cells of the table are sparse, so X2_k is
referred to the permutation null of the same statistic, not to a chi-square distribution.
One permutation of the cell type's labels (controls included, as in pertscan) gives one null
draw for every perturbation. With B permutations:
  z      = (X2_obs - mean X2_null) / sd X2_null   (sd with ddof 1)
  p_emp  = (1 + #{X2_null >= X2_obs}) / (B + 1)
  effective levels = inverse Simpson index 1 / sum_j f_kj^2 of the observed table, and of the
                     table of one further permutation (eff_levels_null)
Perturbations with at least 40 cells in the cell type are scored, as in pertscan.

Input (--obs): the Shi cell metadata as an .npz (<column>__codes and <column>__cats arrays) or the
label input object (shi_label_input.h5ad of data_prep/shi/), with columns predicted_group,
gene_target (controls 'Non_target'), source (animal), sample_label (library) and batch. The .h5ad
can order the category codes differently, which can change the last bits of X2 but not z.
Output: <out-dir>/label_covariate_confounding.tsv (one row per cell type, covariate, perturbation).

Example:
    python -m analyses.confounding.label_concentration --obs shi_cell_metadata.npz --out-dir out/
"""
import argparse
import os

import numpy as np
import pandas as pd

CONTROL = "Non_target"
COVARIATES = ("source", "sample_label", "batch")
COLUMNS = ("predicted_group", "gene_target") + COVARIATES
MIN_CELLS = 40
N_PERM = 999
SEED = 0


def _tab(codes, cov, n_lab, n_lev):
    """(label x covariate level) contingency table via a single bincount."""
    return np.bincount(codes.astype(np.int64) * n_lev + cov,
                       minlength=n_lab * n_lev).reshape(n_lab, n_lev)


def chi2_per_label(tab, p_pool):
    """Chi-square-style concentration of each label's cells over the covariate levels."""
    n = tab.sum(axis=1, keepdims=True)
    exp = n * p_pool[None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(exp > 0, (tab - exp) ** 2 / np.maximum(exp, 1e-12), 0.0).sum(axis=1)
    return out


def eff_levels(tab):
    """Inverse-Simpson effective number of covariate levels a label's cells span."""
    n = tab.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(n > 0, tab / np.maximum(n, 1), 0.0)
    s = (f ** 2).sum(axis=1)
    return np.where(s > 0, 1.0 / s, np.nan)


def run_cell_type(ct_name, lab_codes, cov_codes, n_perm, seed, keep_mask):
    """Observed against permutation-null concentration, for one cell type and one covariate."""
    lab = lab_codes[keep_mask]
    cov = cov_codes[keep_mask]
    uniq_lab, lab_i = np.unique(lab, return_inverse=True)
    uniq_cov, cov_i = np.unique(cov, return_inverse=True)
    n_lab, n_lev = len(uniq_lab), len(uniq_cov)
    p_pool = np.bincount(cov_i, minlength=n_lev) / len(cov_i)

    obs_tab = _tab(lab_i, cov_i, n_lab, n_lev)
    obs = chi2_per_label(obs_tab, p_pool)

    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, n_lab), dtype=np.float64)
    for b in range(n_perm):
        null[b] = chi2_per_label(_tab(rng.permutation(lab_i), cov_i, n_lab, n_lev), p_pool)

    mu, sd = null.mean(axis=0), null.std(axis=0, ddof=1)
    z = (obs - mu) / np.where(sd > 0, sd, np.nan)
    # one-sided empirical p: how often does a random draw look this concentrated?
    p_emp = (1 + (null >= obs[None, :]).sum(axis=0)) / (n_perm + 1)
    return pd.DataFrame({
        "cell_type": ct_name, "label_code": uniq_lab, "n_cells": obs_tab.sum(axis=1),
        "chi2_obs": obs, "chi2_null_mean": mu, "z": z, "p_emp": p_emp,
        "eff_levels_obs": eff_levels(obs_tab),
        "eff_levels_null": eff_levels(_tab(rng.permutation(lab_i), cov_i, n_lab, n_lev)),
    })


def load_obs(path):
    """{column: (codes int array, categories str array)} for the columns the analysis uses."""
    out = {}
    if str(path).endswith(".npz"):
        d = np.load(path, allow_pickle=True)
        for c in COLUMNS:
            out[c] = (d[f"{c}__codes"], d[f"{c}__cats"])
        return out
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    for c in COLUMNS:
        cat = pd.Categorical(a.obs[c].astype(str))
        out[c] = (np.asarray(cat.codes, dtype=np.int32), np.asarray(cat.categories, dtype=object))
    a.file.close()
    return out


def concentration_table(obs, n_perm=N_PERM, seed=SEED, log=print):
    """The per-perturbation table of every cell type and covariate (see the module docstring)."""
    ct_codes, ct_cats = obs["predicted_group"]
    gt_codes, gt_cats = obs["gene_target"]
    ctrl_code = int(np.where(gt_cats == CONTROL)[0][0])
    rows = []
    for ci, ct_name in enumerate(ct_cats):
        in_ct = ct_codes == ci
        # pertscan's inclusion: non-control perturbations with >= MIN_CELLS cells in this cell type
        cnt = np.bincount(gt_codes[in_ct], minlength=len(gt_cats))
        ok = cnt >= MIN_CELLS
        ok[ctrl_code] = True
        keep = in_ct & ok[gt_codes]
        log(f"{ct_name}: {keep.sum():,} cells, "
            f"{int(ok.sum()) - 1} perturbations (>= {MIN_CELLS} cells)")
        for cov in COVARIATES:
            r = run_cell_type(ct_name, gt_codes, obs[cov][0], n_perm, seed, keep)
            r["covariate"] = cov
            r["target"] = gt_cats[r["label_code"].values]
            r = r[r["target"] != CONTROL]
            log(f"  {cov}: median z {r['z'].median():+.2f}")
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--obs", required=True,
                    help="Shi cell metadata: the .npz dump or the label input .h5ad")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    res = concentration_table(load_obs(a.obs), a.n_perm, a.seed)
    out = os.path.join(a.out_dir, "label_covariate_confounding.tsv")
    res.to_csv(out, sep="\t", index=False)
    print(f"wrote {out} ({len(res)} rows)")


if __name__ == "__main__":
    main()
