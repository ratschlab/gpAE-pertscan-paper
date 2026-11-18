"""Precision-recall and ROC curves of the latent benchmark on fixed grids.

Precision-recall: per seed, sklearn's precision_recall_curve of z against the labels. On a grid of
201 recall levels (0, 0.005, ..., 1), `precision_step` is the precision at the first threshold whose
recall reaches the level; its integral over recall is the AUPRC (checked within 2e-4 on a grid of
100,000 levels). `precision_interp` is the largest precision at that recall or above. Over seeds:
mean, s.d. (ddof 1), minimum and maximum, and the mean AUPRC.

ROC: per seed, sklearn's roc_curve, the true-positive rate linearly interpolated on 201
false-positive rates (0, 0.005, ..., 1) with TPR(0) = 0; over seeds its mean and s.d.; AUROC is
sklearn's roc_auc_score per seed.

A method with one fit (PCA) or one inference (the foundation models) gives a curve of one seed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from scoring.benchmark_tables import ap_sklearn

RECALL_GRID = np.round(np.linspace(0.0, 1.0, 201), 6)
FPR_GRID = np.round(np.linspace(0.0, 1.0, 201), 6)
AP_CHECK_TOL = 2e-4


def pr_points(y, z):
    """(precision_step, precision_interp, AUPRC) of one score vector on RECALL_GRID."""
    p, r, _ = precision_recall_curve(y, z)
    P, R = p[:-1][::-1], r[:-1][::-1]
    k = np.minimum(np.searchsorted(R, RECALL_GRID, side="left"), len(R) - 1)
    env = np.maximum.accumulate(P[::-1])[::-1]
    ap = ap_sklearn(y, z)
    fine = np.linspace(0, 1, 100001)[1:]
    kf = np.minimum(np.searchsorted(R, fine, side="left"), len(R) - 1)
    if abs(float(P[kf].mean()) - ap) > AP_CHECK_TOL:
        raise AssertionError("precision step integral differs from the AUPRC")
    return P[k], env[k], ap


def pr_grid(Zs, y, mask, methods, keys):
    """Seed-mean precision-recall curves of several methods.

    Zs       {method: {seed: z}} of one statistic, z in the order of y
    y, mask  labels of every pair and the pairs of the scope
    methods  the methods to draw, in order (those in Zs)
    keys     dict of columns put first (dataset, statistic, scope)

    Returns (seed-mean grid, per-seed AUPRC, chance dict)."""
    yy = y[mask]
    grid, aps = [], []
    for m in [m for m in methods if m in Zs]:
        for s, z in sorted(Zs[m].items()):
            step, interp, ap = pr_points(yy, z[mask])
            grid.append(pd.DataFrame(dict(**keys, method=m, seed=s, recall=RECALL_GRID,
                                          precision_step=step, precision_interp=interp, auprc=ap)))
            aps.append(dict(**keys, method=m, seed=s, auprc=ap))
    grid = pd.concat(grid, ignore_index=True)
    gm = (grid.groupby(list(keys) + ["method", "recall"], sort=False)
          .agg(precision_step_mean=("precision_step", "mean"),
               precision_step_sd=("precision_step", "std"),
               precision_step_min=("precision_step", "min"),
               precision_step_max=("precision_step", "max"),
               precision_interp_mean=("precision_interp", "mean"), n_seeds=("seed", "nunique"),
               auprc_mean=("auprc", "mean")).reset_index())
    chance = dict(**keys, n_pos=int(yy.sum()), n_neg=int((yy == 0).sum()), chance=float(yy.mean()))
    return gm, pd.DataFrame(aps), chance


def pr_single(y, z, keys, method):
    """The precision-recall curve of one score vector (one fit or inference)."""
    step, interp, ap = pr_points(y, z)
    return pd.DataFrame(dict(**keys, method=method, recall=RECALL_GRID, precision_step=step,
                             precision_interp=interp, auprc=ap))


def roc_points(y, z):
    """(TPR on FPR_GRID with TPR(0) = 0, AUROC) of one score vector."""
    f, t, _ = roc_curve(y, z)
    tp = np.interp(FPR_GRID, f, t)
    tp[0] = 0.0
    return tp, roc_auc_score(y, z)


def roc_grid(per_method, keys):
    """Seed-mean ROC curves. per_method: list of (method, {seed: (y, z)}) in drawing order."""
    rows, auroc = [], []
    for m, by_seed in per_method:
        for s, (y, z) in sorted(by_seed.items()):
            tp, au = roc_points(y, z)
            rows.append(pd.DataFrame(dict(**keys, method=m, seed=s, fpr=FPR_GRID, tpr=tp)))
            auroc.append(dict(**keys, method=m, seed=s, auroc=au))
    rd = pd.concat(rows, ignore_index=True)
    rg = (rd.groupby(list(keys) + ["method", "fpr"], sort=False)
          .agg(tpr_mean=("tpr", "mean"), tpr_sd=("tpr", "std"), n_seeds=("seed", "nunique"))
          .reset_index())
    return rg, pd.DataFrame(auroc)
