"""AUPRC contrasts and their bootstrap intervals for the refinement loop (Supplementary Fig. 3a).

Two bootstraps, as the analyses that first reported these contrasts ran them:
- `paired_boot` (Shi, Frangieh): paired, label-stratified bootstrap of the pairs. Each resample
  draws the positive and the negative pairs with replacement, separately, and scores both runs on
  the same resampled pairs. B = 2,000, `default_rng(0)`.
- `boot_diff` (simulated screens with 40% responding cells): paired bootstrap of the perturbations
of
  each screen. Per resample and screen the planted and the null perturbations are drawn with
  replacement, separately; both runs are scored on the same perturbations, and the difference is
  averaged over the screens. B = 10,000, `default_rng(20261003)`, one random stream over the screens
  in order.
`ap_fast` and `ap_tied` are scikit-learn's average precision, written out for speed (ties grouped).
"""
import numpy as np
import pandas as pd

BOOT_SHI_B, BOOT_SHI_SEED = 2000, 0
BOOT_SIM_N, BOOT_SIM_SEED = 10000, 20261003


def truthy(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


def read_z(path, methods=None):
    """A per-pair z table, rows with in_eval True and a finite z. Returns (frame, number of
    non-finite z per method)."""
    d = pd.read_csv(path)
    if "in_eval" in d.columns:
        d = d[truthy(d["in_eval"])].copy()
    if methods is not None:
        d = d[d.method.isin(methods)].copy()
    nf = d.groupby("method")["z"].apply(
        lambda s: int((~np.isfinite(s.to_numpy(float))).sum())).to_dict()
    d = d[np.isfinite(d["z"].to_numpy(float))].copy()
    return d, nf


def ap_fast(y, s):
    """Average precision, equal to scikit-learn's (step-wise, ties grouped)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    last = np.r_[np.diff(s) != 0, True]
    tp, fp = tp[last], fp[last]
    if tp[-1] == 0:
        return np.nan
    prec = tp / (tp + fp)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def paired_boot(y, zs, B=BOOT_SHI_B, seed=BOOT_SHI_SEED, subset=None):
    """Paired, label-stratified pair bootstrap. y: bool array over pairs; zs: dict name -> z array
    (same order). Returns dict name -> B bootstrap AUPRCs (the same resamples for every name)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y)) if subset is None else np.flatnonzero(subset)
    pos = idx[y[idx]]
    neg = idx[~y[idx]]
    out = {k: np.empty(B) for k in zs}
    for b in range(B):
        ii = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)]
        yy = y[ii]
        for k, z in zs.items():
            out[k][b] = ap_fast(yy, z[ii])
    return out


def ci(a):
    """2.5th and 97.5th percentiles of the finite values, and the two-sided bootstrap p."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    lo, hi = np.percentile(a, [2.5, 97.5])
    p = 2 * min((a <= 0).mean(), (a >= 0).mean())
    return float(lo), float(hi), float(min(1.0, p))


def ap_tied(y, s):
    """Average precision exactly as scikit-learn's (step function over distinct thresholds)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(y)[last]
    n = last + 1
    P = tp[-1]
    if P == 0:
        return np.nan
    prec = tp / n
    rec = tp / P
    drec = np.diff(np.r_[0.0, rec])
    return float(np.sum(drec * prec))


def screen_arrays(pp, tiers, method):
    """z per perturbation (with its tier) for one scored latent on one screen, in_eval rows only."""
    d = pp[(pp.method == method) & (pp.in_eval)].copy()
    d["pair_key"] = d["cell_type"].astype(str) + "|" + d["perturbation"].astype(str)
    d = d.merge(tiers[["pair_key", "tier", "pert"]], on="pair_key", how="inner")
    d = d[np.isfinite(d["z"])]
    return d


def boot_diff(screens, tier="ALL_ED", n=BOOT_SIM_N, seed=BOOT_SIM_SEED):
    """Paired perturbation bootstrap of the mean over screens of AUPRC(x) - AUPRC(y).
    screens: list of (per-pair table, tier table, method x, method y)."""
    rng = np.random.default_rng(seed)
    prep = []
    for pp, tiers, mx, my in screens:
        a, b = screen_arrays(pp, tiers, mx), screen_arrays(pp, tiers, my)
        j = a[["pert", "tier", "z"]].merge(b[["pert", "z"]], on="pert", suffixes=("_x", "_y"))
        neg = j[j.tier == "ND"]
        pos = j[j.tier != "ND"] if tier == "ALL_ED" else j[j.tier == tier]
        if len(pos) < 3:
            return None
        prep.append((pos.z_x.to_numpy(), pos.z_y.to_numpy(), neg.z_x.to_numpy(),
                     neg.z_y.to_numpy()))
    d = np.zeros(n)
    for px, py, nx, ny in prep:
        npos, nneg = len(px), len(nx)
        y = np.r_[np.ones(npos), np.zeros(nneg)]
        for b in range(n):
            ip = rng.integers(0, npos, npos)
            ineg = rng.integers(0, nneg, nneg)
            d[b] += ap_tied(y, np.r_[px[ip], nx[ineg]]) - ap_tied(y, np.r_[py[ip], ny[ineg]])
    d /= len(prep)
    return d
