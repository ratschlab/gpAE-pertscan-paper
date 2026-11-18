"""Labels, null moments and discrimination of the latent scorer (benchmark_permutation_null.py).

- ``load_significance``: the ED/ND label of every (cell type, perturbation) pair, read from a
  folder of ``pval_df_<cell type>.tsv`` tables (columns ``cell_type``, ``perturbation`` and the
  q-value column named in the scoring config).
- ``analytic_null_zscores``: the closed-form permutation null of the squared centroid distance
  (sampling without replacement from the null pool) and the SAM-style z-score.
- ``mc_null_zscores``: a Monte-Carlo check of the closed form (optional, off by default).
- ``hotelling_neglog10p``: analytic Hotelling -log10 p (optional, off by default).
- ``discrimination``: AUROC and AUPRC of a score against the labels.

Needs numpy, pandas, scipy and scikit-learn.
"""

import os
import glob
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Significance (TP/FP) loader
# ---------------------------------------------------------------------------

def load_significance(cfg):
    """Load per-cell-type positives (TP) and negatives (FP) from the label folder.

    ``cfg.significance`` names the folder (``dir``), the q-value column (``column``) and the
    threshold: a pair is a positive (ED) when its q-value is below the threshold and a negative
    (ND) otherwise. Returns (tp_by_ct, fp_by_ct, has_tp_fp).
    """
    sig_cfg = cfg.get("significance", None)
    if sig_cfg is None:
        return {}, {}, False
    sig_dir = sig_cfg.get("dir", None)
    if sig_dir is None or not os.path.isdir(sig_dir):
        return {}, {}, False

    col = sig_cfg.get("column", "padj_l2")
    threshold = float(sig_cfg.get("threshold", 0.05))

    tp_by_ct, fp_by_ct = {}, {}
    for tsv in sorted(glob.glob(os.path.join(sig_dir, "*.tsv"))):
        df = pd.read_csv(tsv, sep="\t")
        if (col not in df.columns or "perturbation" not in df.columns
                or "cell_type" not in df.columns):
            print(f"  [sig] skipping {tsv}: missing required columns")
            continue
        for ct, grp in df.groupby("cell_type"):
            tp = set(grp.loc[grp[col] < threshold, "perturbation"].tolist())
            fp = set(grp.loc[grp[col] >= threshold, "perturbation"].tolist())
            tp_by_ct[ct] = tp
            fp_by_ct[ct] = fp
            print(f"  [sig] {ct}: {len(tp)} TP, {len(fp)} FP "
                  f"(from {os.path.basename(tsv)})")

    return tp_by_ct, fp_by_ct, len(tp_by_ct) > 0


# ---------------------------------------------------------------------------
# Discrimination (AUROC + AUPRC together)
# ---------------------------------------------------------------------------

def discrimination(y_true_bool, scores):
    """Return {"auroc":..., "auprc":...} for boolean labels and real scores
    (higher score = positive). NaN scores are dropped first; both are NaN if
    fewer than 2 of either class remain or fewer than 5 valid points."""
    from sklearn.metrics import roc_auc_score, average_precision_score

    y = np.asarray(y_true_bool).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    mask = ~np.isnan(s)
    y, s = y[mask], s[mask]
    if len(s) < 5 or int(y.sum()) < 2 or int((~y).sum()) < 2:
        return {"auroc": np.nan, "auprc": np.nan}
    yi = y.astype(int)
    return {
        "auroc": float(roc_auc_score(yi, s)),
        "auprc": float(average_precision_score(yi, s)),
    }


# ---------------------------------------------------------------------------
# Hotelling analytic -log10 p (cross-check, off by default)
# ---------------------------------------------------------------------------

def hotelling_neglog10p(z_pert, z_ctrl, reg=1e-6):
    """Analytic -log10 p of Hotelling's T2 under H0.

    Under H0, ((n+m-d-1)/(d*(n+m-2))) * T2 ~ F(d, n+m-d-1).
    Returns NaN if the residual dof n+m-d-1 < 1.
    """
    from scipy.stats import f as f_dist
    from scoring.evaluate import hotelling_t2

    n, m = len(z_pert), len(z_ctrl)
    d = z_pert.shape[1]
    df2 = n + m - d - 1
    if df2 < 1:
        return np.nan
    t2 = hotelling_t2(z_pert, z_ctrl, reg=reg)
    f_stat = ((n + m - d - 1) / (d * (n + m - 2))) * t2
    p = float(f_dist.sf(f_stat, d, df2))
    p = max(p, 1e-300)
    return float(-np.log10(p))


# ---------------------------------------------------------------------------
# Analytic permutation-null SAM z-scores (closed-form moments)
# ---------------------------------------------------------------------------

def analytic_null_zscores(Z_pool, ctrl_mean, n_per_pert, observed_T,
                          s0_percentile=5):
    """SAM-style z-score on the squared centroid-distance statistic, using the
    closed-form null moments of a size-n_k mean drawn WITHOUT replacement from
    ``Z_pool`` (finite-population correction).

    Parameters
    ----------
    Z_pool      : (M, d) latent of the NULL pool.
    ctrl_mean   : (d,)   fixed control centroid.
    n_per_pert  : (K,)   cell count of each perturbation.
    observed_T  : (K,)   observed SQUARED centroid distance ||mu_pert - ctrl||^2.
    s0_percentile : percentile of sqrt(Var) used as the SAM fudge factor s0.

    Returns
    -------
    z    : (K,) SAM z-score.
    E_T  : (K,) null mean of T_k.
    sd_T : (K,) null std of T_k.

    Raises ValueError when an arm is larger than the pool (n_k > M): a size-n_k mean cannot be
    drawn without replacement from fewer cells, and the correction below would go negative.
    """
    Z = np.asarray(Z_pool, dtype=np.float64)
    M, d = Z.shape
    mu_P = Z.mean(axis=0)
    S = np.atleast_2d(np.cov(Z, rowvar=False, ddof=1)) if M > 1 else np.zeros((d, d))
    ctrl_mean = np.asarray(ctrl_mean, dtype=np.float64)

    delta = mu_P - ctrl_mean
    delta_sq = float(delta @ delta)
    tr_S = float(np.trace(S))
    tr_S2 = float(np.sum(S * S))           # tr(S^2) = ||S||_F^2 for symmetric S
    dSd = float(delta @ S @ delta)

    n = np.asarray(n_per_pert, dtype=np.float64)
    if np.any(n > M):
        # With n_k > M the correction a_k below is negative; clipping it to 0 would leave no
        # null variance at all, so refuse instead.
        raise ValueError(
            f"analytic_null_zscores: {int(np.sum(n > M))} arm(s) larger than the null pool "
            f"of M = {M} cells (largest n = {int(n.max())}); draw the null from a pool that "
            f"contains every arm")
    # finite-population correction a_k = (M - n)/((M - 1) * n)
    a = (M - n) / (max(M - 1, 1) * n)
    a = np.clip(a, 0.0, None)

    E_T = delta_sq + a * tr_S
    Var_T = 2.0 * (a ** 2) * tr_S2 + 4.0 * a * dSd
    Var_T = np.clip(Var_T, 0.0, None)
    sd_T = np.sqrt(Var_T)

    s0 = float(np.percentile(sd_T, s0_percentile)) if len(sd_T) else 0.0
    z = (np.asarray(observed_T, dtype=np.float64) - E_T) / (sd_T + s0)
    return z, E_T, sd_T


# ---------------------------------------------------------------------------
# Monte-Carlo validator for the analytic null (sanity check only)
# ---------------------------------------------------------------------------

def mc_null_zscores(Z_pool, ctrl_mean, n_per_pert, observed_T, B=1000,
                    s0_percentile=5, seed=42, max_perts=20, s0=None,
                    chunk=64):
    """Brute-force permutation null for at most ``max_perts`` random
    perturbations, to confirm ``analytic_null_zscores`` agrees.

    Draws B size-n subsets WITHOUT replacement from Z_pool per unique n
    (chunked so no (B, M) matrix is allocated). Returns a list of per-pert
    dicts (idx, n, T_obs, null_mean_mc, null_std_mc, z_mc), the per-n
    null moments, and the s0 used.
    """
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z_pool, dtype=np.float64)
    M, d = Z.shape
    ctrl_mean = np.asarray(ctrl_mean, dtype=np.float64)
    n_per_pert = np.asarray(n_per_pert)
    K = len(n_per_pert)
    if K == 0:
        return [], {}, 0.0

    n_sample = min(max_perts, K)
    sampled = np.sort(rng.choice(K, size=n_sample, replace=False))

    null_by_n = {}
    for n in np.unique(n_per_pert[sampled]):
        n = int(n)
        if n < 1 or n > M:
            null_by_n[n] = (np.nan, np.nan)
            continue
        Ts = np.empty(B, dtype=np.float64)
        b0 = 0
        while b0 < B:
            b1 = min(b0 + chunk, B)
            cs = b1 - b0
            idx = np.empty((cs, n), dtype=np.int64)
            for i in range(cs):
                idx[i] = rng.choice(M, size=n, replace=False)
            means = Z[idx].mean(axis=1)            # (cs, d)
            diff = means - ctrl_mean
            Ts[b0:b1] = np.sum(diff * diff, axis=1)
            b0 = b1
        null_by_n[n] = (float(Ts.mean()),
                        float(Ts.std(ddof=1)) if B > 1 else 0.0)

    sd_list = np.array([null_by_n[int(n_per_pert[k])][1] for k in sampled])
    if s0 is None:
        valid = ~np.isnan(sd_list)
        s0 = float(np.percentile(sd_list[valid], s0_percentile)) if valid.any() else 0.0

    rows = []
    for k in sampled:
        nk = int(n_per_pert[k])
        mu_n, sd_n = null_by_n[nk]
        z = ((float(observed_T[k]) - mu_n) / (sd_n + s0)
             if not np.isnan(sd_n) else np.nan)
        rows.append({"idx": int(k), "n": nk, "T_obs": float(observed_T[k]),
                     "null_mean_mc": mu_n, "null_std_mc": sd_n, "z_mc": z})
    return rows, null_by_n, s0
