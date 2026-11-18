"""Permutation-calibrated separation of every (cell type, perturbation) pair in a latent space.

For each pair, the latent of its perturbed cells (the arm) is compared with that of the control
cells of its cell type by one of three statistics: l2, the squared distance between the arm and
control centroids; energy, the energy distance (at most 300 cells per group); or silhouette, the
silhouette of arm against controls (at most 5,000 cells in all). Each statistic is calibrated
against a permutation null of random groups of the same size from the null pool (by default the
guide pool: all non-control cells of the cell type). The z of a pair is (observed - null mean) /
(null s.d. + s0), with s0 the 5th percentile of the null s.d. over the arms of the cell type (SAM).
The l2 null is closed-form; the energy and silhouette nulls use 200 Monte Carlo draws per arm size
(silhouette at no more than 25 log-spaced sizes, interpolated in log size). The random seed is 42.
Each pair is labelled ED or ND from the label folder of its dataset, and AUROC and AUPRC of z are
reported per cell type and pooled. With ``responder_selection_dir`` set in the config, arms and
null groups are scored on a precomputed selection of their cells (``<cell type>.npz``).

Inputs: a scoring config written by ``scoring/make_configs.py`` (label folder, columns, control
label, cell types and the latents to score, ``methods``) and the latents (``.h5ad``; ``X`` =
cells x latent dimensions, ``obs`` with the cell-type and perturbation columns). Outputs in
``--out-dir``: ``metrics/per_pert_z.csv`` (one row per latent, cell type and perturbation: arm and
control sizes, ``is_tp``, ``in_eval``, ``T_obs``, ``E_T_null``, ``sd_T_null``, ``z``),
``metrics/roc_summary.csv`` (AUROC and AUPRC per latent and cell type, and pooled),
``metrics/summary_table.csv`` (one row per latent) and ``plots/``.

Example (from the repository root):
  python -m scoring.benchmark_permutation_null --config configs/shi_benchmark_seed42.yaml \\
      --statistic energy --out-dir scores/shi_benchmark_seed42_cal_energy
"""

import argparse
import gc
import os
import time
import warnings

from omegaconf import DictConfig, OmegaConf
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scoring.evaluate import energy_distance_latent, pairwise_silhouette
from scoring.plot_utils import to_dense, save_fig, get_method_color, safe_ct, tp_fp_violins
from scoring.latent_eval import (
    load_significance, discrimination, analytic_null_zscores,
    mc_null_zscores, hotelling_neglog10p,
)

SETTINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scorer_settings.yaml")


def _validate_cfg(cfg):
    od = cfg.get("original_data", None)
    if od is None:
        raise ValueError("config missing 'original_data' block "
                         "(pass a scoring config with --config)")
    for key in ["cell_type_column", "perturbation_column",
                "control_condition", "cell_types_of_interest"]:
        if od.get(key, None) is None:
            raise ValueError(f"original_data.{key} missing — set it in the scoring config")
    if cfg.get("significance", None) is None or cfg.significance.get("dir", None) is None:
        raise ValueError("significance.dir missing — TP/FP labels required")
    if not cfg.get("methods", None):
        raise ValueError("no methods configured")
    for m in cfg.methods:
        if m.get("latent_h5ad", None) is None:
            raise ValueError(f"method '{m.get('name','?')}' has no latent_h5ad")


def _whiten_ct(Z, ct_mask, ctrl_mask, min_var_frac=1e-3):
    """Mahalanobis coordinates for one cell type, fitted on that cell type's CONTROL cells.

    Used with ``latent_whiten=control``. Eigen-decompose the control covariance, keep the
    directions carrying >= ``min_var_frac`` of the total control variance (near-constant latent
    units would otherwise be blown up into noise) and map (z - control mean) onto them, scaled to
    unit control variance. Distances in these coordinates do not depend on how a model scales or
    rotates its latent.

    Returns an (n_cells x k) array in which only the rows of ``ct_mask`` are filled, and k.
    """
    zc = Z[ctrl_mask]
    mu = zc.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(zc, rowvar=False))
    keep = evals >= min_var_frac * evals.sum()
    W = evecs[:, keep] / np.sqrt(evals[keep])
    Zw = np.zeros((Z.shape[0], int(keep.sum())))
    Zw[ct_mask] = (Z[ct_mask] - mu) @ W
    return Zw, int(keep.sum())


def _energy_null_z(Z_pool, z_ctrl, n_per_pert, observed_E, B=200,
                   energy_max_cells=300, seed=42, s0_percentile=5):
    """Monte-Carlo null for the ENERGY statistic (no closed form). Per unique arm size n, draw B
    random size-n groups from the pool and compute their energy distance to the controls."""
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z_pool, dtype=np.float64)
    M = Z.shape[0]
    n_per_pert = np.asarray(n_per_pert)
    null_by_n = {}
    for n in np.unique(n_per_pert):
        n = int(n)
        if n < 2 or n > M:
            null_by_n[n] = (np.nan, np.nan); continue
        vals = np.empty(B, dtype=np.float64)
        for b in range(B):
            idx = rng.choice(M, size=n, replace=False)
            vals[b] = energy_distance_latent(Z[idx], z_ctrl,
                                             max_cells=energy_max_cells, seed=seed + b)
        null_by_n[n] = (float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1)))
    E_null = np.array([null_by_n[int(n)][0] for n in n_per_pert])
    sd_null = np.array([null_by_n[int(n)][1] for n in n_per_pert])
    s0 = float(np.nanpercentile(sd_null, s0_percentile)) if np.isfinite(sd_null).any() else 0.0
    z = (np.asarray(observed_E, dtype=np.float64) - E_null) / (sd_null + s0)
    return z, E_null, sd_null


def _silhouette_null_z(Z_pool, z_ctrl, n_per_pert, observed_S, B=200, grid=25,
                       sil_max_cells=5000, seed=42, s0_percentile=5):
    """Monte-Carlo null for the SILHOUETTE statistic (no closed form).

    As in _energy_null_z, B random size-n groups are drawn from the pool and scored against the
    controls with the same function as the observed arms (pairwise_silhouette). Silhouette costs
    O(n_total^2), so the null is evaluated on at most ``grid`` log-spaced arm sizes and its mean
    and SD are interpolated in log(n) for every arm; both are smooth in n (the SD falls roughly
    as n^-1/2). With no more unique sizes than grid points the null is exact, as the energy null
    is. The calibration removes the dependence of the raw silhouette on arm size.
    """
    rng = np.random.default_rng(seed)
    Z = np.asarray(Z_pool, dtype=np.float64)
    M = Z.shape[0]
    n_per_pert = np.asarray(n_per_pert)
    uniq = np.unique(n_per_pert)
    if len(uniq) <= grid:
        pts = uniq                                           # exact, one null per size
    else:
        pts = np.unique(np.round(np.geomspace(uniq.min(), uniq.max(), grid)).astype(int))
    mu = np.full(len(pts), np.nan)
    sd = np.full(len(pts), np.nan)
    for j, n in enumerate(pts):
        n = int(n)
        if n < 2 or n > M:
            continue
        vals = np.empty(B, dtype=np.float64)
        for b in range(B):
            idx = rng.choice(M, size=n, replace=False)
            vals[b] = pairwise_silhouette(Z[idx], z_ctrl, max_cells=sil_max_cells, seed=seed + b)
        mu[j], sd[j] = float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1))
    ok = np.isfinite(mu) & np.isfinite(sd)
    if not ok.any():
        nan = np.full(len(n_per_pert), np.nan)
        return nan, nan, nan
    x, xp = np.log(n_per_pert.astype(float)), np.log(pts[ok].astype(float))
    E_null = np.interp(x, xp, mu[ok])
    sd_null = np.interp(x, xp, sd[ok])
    s0 = float(np.nanpercentile(sd_null, s0_percentile)) if np.isfinite(sd_null).any() else 0.0
    z = (np.asarray(observed_S, dtype=np.float64) - E_null) / (sd_null + s0)
    return z, E_null, sd_null


# ---------------------------------------------------------------------------
# Responder mode (on only when responder_selection_dir is set; see module docstring)
# ---------------------------------------------------------------------------

def _rsel_safe(s):
    """File-name form of a cell type: every non-alphanumeric character becomes '_'."""
    return "".join(ch if ch.isalnum() else "_" for ch in str(s))


def _load_rsel(rsel_dir, ct, obs, ct_mask, ctrl_mask, pert_col):
    """Read the selection of one cell type: the selected rows of every arm and the selected rows
    of every null draw, as row indices into the latent.

    The file ``<rsel_dir>/<cell type>.npz`` holds ``cell_names`` (the cells of the cell type),
    ``arm_names``, ``arm_n`` (full arm sizes), ``arm_offsets`` and ``arm_sel`` (the selected cells
    of arm i are ``arm_sel[arm_offsets[i]:arm_offsets[i + 1]]``, as positions in ``cell_names``),
    ``null_sizes`` and one ``null_<n>`` array (draws x selected positions) per arm size.
    """
    d = np.load(os.path.join(rsel_dir, f"{_rsel_safe(ct)}.npz"), allow_pickle=False)
    names = d["cell_names"]
    idx = pd.Index(obs.index.astype(str)).get_indexer(names.astype(str))
    if (idx < 0).any():
        raise ValueError(f"[responder] {ct}: {(idx < 0).sum()} selection cells "
                         f"missing from the latent")
    if set(idx.tolist()) != set(np.where(ct_mask)[0].tolist()):
        raise ValueError(f"[responder] {ct}: selection cell set != latent cell-type cell set")
    arm_rows = {}
    off = d["arm_offsets"]
    sel = d["arm_sel"]
    for i, p in enumerate(d["arm_names"]):
        arm_rows[str(p)] = idx[sel[off[i]:off[i + 1]]]
    null_rows = {int(n): idx[d[f"null_{int(n)}"]] for n in d["null_sizes"]}
    arm_n = dict(zip(map(str, d["arm_names"]), map(int, d["arm_n"])))
    return {"arm_rows": arm_rows, "null_rows": null_rows, "arm_n": arm_n}


def _rsel_null_z(stat_fn, rsel, n_per_pert, observed, B, s0_percentile, sizes=None):
    """MC null on the selected draws: per size, stat over B selected random groups."""
    n_per_pert = np.asarray(n_per_pert)
    pts = np.unique(n_per_pert) if sizes is None else np.asarray(sizes)
    mu, sd = {}, {}
    for n in pts:
        draws = rsel["null_rows"][int(n)][:B]
        vals = np.array([stat_fn(rows, b) for b, rows in enumerate(draws)], dtype=np.float64)
        mu[int(n)], sd[int(n)] = float(np.nanmean(vals)), float(np.nanstd(vals, ddof=1))
    if sizes is None:
        E_null = np.array([mu[int(n)] for n in n_per_pert])
        sd_null = np.array([sd[int(n)] for n in n_per_pert])
    else:
        xp = np.log(np.array(sorted(mu)).astype(float))
        m_arr = np.array([mu[k] for k in sorted(mu)]); s_arr = np.array([sd[k] for k in sorted(sd)])
        x = np.log(n_per_pert.astype(float))
        E_null = np.interp(x, xp, m_arr); sd_null = np.interp(x, xp, s_arr)
    s0 = float(np.nanpercentile(sd_null, s0_percentile)) if np.isfinite(sd_null).any() else 0.0
    z = (np.asarray(observed, dtype=np.float64) - E_null) / (sd_null + s0)
    return z, E_null, sd_null


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_pooled_curves(per_pert, score_col, methods, plots_dir, fmt, dpi, tag):
    """ROC + PRC overlay, one panel per CT + POOLED, curves = methods."""
    from sklearn.metrics import (roc_curve, precision_recall_curve,
                                  roc_auc_score, average_precision_score)
    df = per_pert[per_pert["in_eval"]]
    if df.empty or score_col not in df.columns:
        return
    cts = sorted(df["cell_type"].unique())
    panels = cts + ["POOLED"]
    cmap = {m: get_method_color(i) for i, m in enumerate(methods)}
    fig, axes = plt.subplots(2, len(panels), figsize=(5 * len(panels), 9),
                             squeeze=False)
    any_plotted = False
    for ci, panel in enumerate(panels):
        ax_roc, ax_prc = axes[0, ci], axes[1, ci]
        for m in methods:
            sub = df[df["method"] == m] if panel == "POOLED" \
                else df[(df["method"] == m) & (df["cell_type"] == panel)]
            y = sub["is_tp"].astype(int).values
            s = np.asarray(sub[score_col].values, dtype=float)
            ok = ~np.isnan(s); y, s = y[ok], s[ok]
            if len(s) < 5 or y.sum() < 2 or (1 - y).sum() < 2:
                continue
            fpr, tpr, _ = roc_curve(y, s)
            prec, rec, _ = precision_recall_curve(y, s)
            ax_roc.plot(fpr, tpr, color=cmap[m], lw=1.5,
                        label=f"{m} ({roc_auc_score(y, s):.2f})")
            ax_prc.plot(rec, prec, color=cmap[m], lw=1.5,
                        label=f"{m} ({average_precision_score(y, s):.2f})")
            any_plotted = True
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
        ax_prc.set_xlabel("Recall"); ax_prc.set_ylabel("Precision")
        title = "POOLED" if panel == "POOLED" else safe_ct(panel)
        ax_roc.set_title(f"ROC {tag} -- {title}", fontsize=9)
        ax_prc.set_title(f"PRC {tag} -- {title}", fontsize=9)
        ax_roc.legend(fontsize=6, loc="lower right")
        ax_prc.legend(fontsize=6, loc="lower left")
    if any_plotted:
        fig.tight_layout()
        save_fig(fig, plots_dir, f"roc_prc_{tag}", fmt, dpi)
    else:
        plt.close(fig)


def plot_z_vs_n(per_pert, plots_dir, fmt, dpi):
    """Scatter z vs n_pert_cells coloured by TP/FP — z should NOT trend with n."""
    df = per_pert[per_pert["in_eval"]]
    if df.empty:
        return
    methods = sorted(df["method"].unique())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4.5),
                             squeeze=False)
    for ci, m in enumerate(methods):
        ax = axes[0, ci]
        sub = df[df["method"] == m]
        for is_tp, color, lab in [(True, "steelblue", "TP"), (False, "firebrick", "FP")]:
            s = sub[sub["is_tp"] == is_tp]
            ax.scatter(s["n_pert_cells"], s["z"], s=14, alpha=0.6,
                       color=color, label=lab, edgecolors="none")
        ax.set_xscale("log")
        ax.set_xlabel("n_pert_cells (log)"); ax.set_ylabel("permutation z")
        ax.set_title(m, fontsize=9); ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, plots_dir, "z_vs_n_pert_cells", fmt, dpi)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def run(cfg: DictConfig):
    """Score every latent of ``cfg.methods`` and write the tables and plots to ``cfg.output_dir``.

    ``cfg`` is the merged configuration (see ``load_config``).
    """
    t0 = time.time()
    _validate_cfg(cfg)

    out_dir = cfg.output_dir
    metrics_dir = os.path.join(out_dir, "metrics")
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    print(f"[perm_null] output: {out_dir}")
    try:
        print(OmegaConf.to_yaml(cfg, resolve=True))
    except Exception:
        print(OmegaConf.to_yaml(cfg, resolve=False))

    ct_col = cfg.original_data.cell_type_column
    pert_col = cfg.original_data.perturbation_column
    ctrl_cond = cfg.original_data.control_condition
    cell_types = list(cfg.original_data.cell_types_of_interest)
    null_pool = cfg.get("null_pool", "guide")
    statistic = cfg.get("statistic", "l2")
    # Validated up front so a misspelt statistic fails before any latent is loaded.
    if statistic not in ("l2", "energy", "silhouette"):
        raise ValueError(f"statistic must be 'l2', 'energy' or 'silhouette', got {statistic!r}")
    # Optional control-covariance whitening of the latent before ANY statistic (see _whiten_ct).
    latent_whiten = cfg.get("latent_whiten", "none")
    if latent_whiten not in ("none", "control"):
        raise ValueError(f"latent_whiten must be 'none' or 'control', got {latent_whiten!r}")
    whiten_min_var_frac = float(cfg.get("latent_whiten_min_var_frac", 1e-3))
    s0_pct = float(cfg.get("s0_percentile", 5))
    min_pert_cells = int(cfg.get("min_pert_cells", 5))
    do_hotelling = bool(cfg.get("hotelling_analytic", True))
    do_mc = bool(cfg.get("validate_mc", True))
    seed = int(cfg.get("random_state", 42))
    rsel_dir = cfg.get("responder_selection_dir", None)
    if rsel_dir:
        print(f"[responder] selection dir: {rsel_dir}")

    tp_by_ct, fp_by_ct, has_tp = load_significance(cfg)
    if not has_tp:
        raise ValueError("no TP/FP significance loaded — check significance.dir")

    methods = list(cfg.methods)
    method_names = [m.name for m in methods]

    all_rows = []
    mc_rows = []
    for method_cfg in methods:
        name = method_cfg.name
        print(f"\n{'='*60}\nMethod: {name}\n{'='*60}")
        if not os.path.exists(method_cfg.latent_h5ad):
            print(f"  [{name}] WARNING: latent_h5ad not found, skipping: "
                  f"{method_cfg.latent_h5ad}")
            continue
        lat = ad.read_h5ad(method_cfg.latent_h5ad)
        print(f"  latent: {lat.n_obs} cells, {lat.n_vars} dims")
        if ct_col not in lat.obs.columns or pert_col not in lat.obs.columns:
            print(f"  [{name}] WARNING: obs missing '{ct_col}'/'{pert_col}', "
                  f"skipping (has: {list(lat.obs.columns)[:8]})")
            del lat
            gc.collect()
            continue
        Z = to_dense(lat.X).astype(np.float64)
        obs = lat.obs

        for ct in cell_types:
            ct_mask = obs[ct_col].values == ct
            ctrl_mask = ct_mask & (obs[pert_col].values == ctrl_cond)
            if int(ctrl_mask.sum()) < 5:
                print(f"  [{name}] {ct}: <5 control cells, skipping")
                continue
            Zc, whiten_dims = Z, None
            if latent_whiten == "control":
                Zc, whiten_dims = _whiten_ct(Z, ct_mask, ctrl_mask, whiten_min_var_frac)
                print(f"  [{name}] {ct}: whitened on {int(ctrl_mask.sum())} controls, "
                      f"kept {whiten_dims}/{Z.shape[1]} dims")
            z_ctrl = Zc[ctrl_mask]
            ctrl_mean = z_ctrl.mean(axis=0)

            # Null pool
            if null_pool == "guide":
                pool_mask = ct_mask & (obs[pert_col].values != ctrl_cond)
            elif null_pool == "control":
                # Sensitivity setting only. The guide pool contains the perturbed cells, so when
                # many arms carry real effects their signal sits inside the null and inflates
                # E_T. A control-only pool avoids this but differs from the default scoring.
                pool_mask = ctrl_mask
            elif null_pool == "all":  # control + all perts in the CT
                pool_mask = ct_mask
            else:
                raise ValueError(
                    f"null_pool must be 'guide', 'all' or 'control', got {null_pool!r}")
            Z_pool = Zc[pool_mask]
            if len(Z_pool) < 10:
                print(f"  [{name}] {ct}: null pool too small ({len(Z_pool)}), skipping")
                continue

            perts = sorted(set(obs.loc[ct_mask, pert_col].values) - {ctrl_cond})
            rsel = _load_rsel(rsel_dir, ct, obs, ct_mask, ctrl_mask, pert_col) if rsel_dir else None
            nsel_k = []
            tp_set = tp_by_ct.get(ct, set())
            fp_set = fp_by_ct.get(ct, set())

            names_k, n_k, T_k, E_k, S_k = [], [], [], [], []
            z_pert_list = []  # for hotelling
            for pert in perts:
                pmask = ct_mask & (obs[pert_col].values == pert)
                z_pert = Zc[pmask]
                if len(z_pert) < min_pert_cells:
                    continue
                names_k.append(pert)
                n_k.append(len(z_pert))
                if rsel is not None:
                    if rsel["arm_n"][str(pert)] != len(z_pert):
                        raise ValueError(f"[responder] {ct}/{pert}: arm size mismatch")
                    z_pert = Zc[rsel["arm_rows"][str(pert)]]
                    nsel_k.append(len(z_pert))
                delta = z_pert.mean(axis=0) - ctrl_mean
                T_k.append(float(delta @ delta))
                if statistic == "energy":
                    E_k.append(energy_distance_latent(
                        z_pert, z_ctrl,
                        max_cells=int(cfg.get("energy_max_cells", 300)), seed=seed))
                elif statistic == "silhouette":
                    # the SAME call the null uses, so observed and null are directly comparable
                    S_k.append(pairwise_silhouette(
                        z_pert, z_ctrl,
                        max_cells=int(cfg.get("silhouette_max_cells", 5000)), seed=seed))
                z_pert_list.append(z_pert)
            if not names_k:
                continue
            n_arr = np.array(n_k)
            T_arr = np.array(T_k)

            if rsel is not None:
                emc = int(cfg.get("energy_max_cells", 300))
                smc = int(cfg.get("silhouette_max_cells", 5000))
                if statistic == "energy":
                    fn = lambda rows, b: energy_distance_latent(Zc[rows], z_ctrl, max_cells=emc,
                                                                seed=seed + b)
                    z_arr, E_T, sd_T = _rsel_null_z(fn, rsel, n_arr, np.array(E_k),
                                                    int(cfg.get("energy_B", 200)), s0_pct)
                    obs_stat = np.array(E_k)
                elif statistic == "silhouette":
                    uniq = np.unique(n_arr)
                    grid = int(cfg.get("silhouette_grid", 25))
                    pts = uniq if len(uniq) <= grid else \
                        np.unique(np.round(np.geomspace(uniq.min(), uniq.max(), grid)).astype(int))
                    fn = lambda rows, b: pairwise_silhouette(Zc[rows], z_ctrl, max_cells=smc,
                                                             seed=seed + b)
                    z_arr, E_T, sd_T = _rsel_null_z(fn, rsel, n_arr, np.array(S_k),
                                                    int(cfg.get("silhouette_B", 200)), s0_pct,
                                                    sizes=pts)
                    obs_stat = np.array(S_k)
                else:
                    def fn(rows, b):
                        dd = Zc[rows].mean(axis=0) - ctrl_mean
                        return float(dd @ dd)
                    z_arr, E_T, sd_T = _rsel_null_z(fn, rsel, n_arr, T_arr,
                                                    int(cfg.get("responder_l2_B", 200)), s0_pct)
                    obs_stat = T_arr
            elif statistic == "energy":
                z_arr, E_T, sd_T = _energy_null_z(
                    Z_pool, z_ctrl, n_arr, np.array(E_k),
                    B=int(cfg.get("energy_B", 200)),
                    energy_max_cells=int(cfg.get("energy_max_cells", 300)),
                    seed=seed, s0_percentile=s0_pct)
                obs_stat = np.array(E_k)
            elif statistic == "silhouette":
                z_arr, E_T, sd_T = _silhouette_null_z(
                    Z_pool, z_ctrl, n_arr, np.array(S_k),
                    B=int(cfg.get("silhouette_B", 200)),
                    grid=int(cfg.get("silhouette_grid", 25)),
                    sil_max_cells=int(cfg.get("silhouette_max_cells", 5000)),
                    seed=seed, s0_percentile=s0_pct)
                obs_stat = np.array(S_k)
            else:  # l2 analytic (default)
                z_arr, E_T, sd_T = analytic_null_zscores(
                    Z_pool, ctrl_mean, n_arr, T_arr, s0_percentile=s0_pct)
                obs_stat = T_arr

            # SAM s0 actually used (matches analytic_null_zscores' internal s0)
            s0_used = float(np.percentile(sd_T, s0_pct)) if len(sd_T) else 0.0

            # Hotelling analytic -log10 p (cross-check)
            hot = [np.nan] * len(names_k)
            if do_hotelling:
                hot = [hotelling_neglog10p(zp, z_ctrl) for zp in z_pert_list]

            for i, pert in enumerate(names_k):
                is_tp = pert in tp_set
                is_fp = pert in fp_set
                all_rows.append({
                    "method": name, "cell_type": ct, "perturbation": pert,
                    "n_pert_cells": int(n_arr[i]), "n_ctrl_cells": len(z_ctrl),
                    "is_tp": is_tp, "in_eval": is_tp or is_fp,
                    "T_obs": float(obs_stat[i]), "E_T_null": float(E_T[i]),
                    "sd_T_null": float(sd_T[i]), "z": float(z_arr[i]),
                    "hotelling_neglog10p": float(hot[i]) if hot[i] is not None else np.nan,
                })
                if whiten_dims is not None:          # only when whitening, so the default
                    all_rows[-1]["whiten_dims"] = whiten_dims   # output format is unchanged
                if rsel is not None:                  # responder runs only
                    all_rows[-1]["n_selected"] = int(nsel_k[i])

            # Monte-Carlo validation (l2 only; analytic vs brute force)
            if do_mc and statistic == "l2":
                rows_mc, _, _ = mc_null_zscores(
                    Z_pool, ctrl_mean, n_arr, T_arr,
                    B=int(cfg.get("mc_B", 1000)), s0_percentile=s0_pct,
                    seed=seed, max_perts=int(cfg.get("mc_max_perts", 20)),
                    s0=s0_used)
                for r in rows_mc:
                    k = r["idx"]
                    mc_rows.append({
                        "method": name, "cell_type": ct,
                        "perturbation": names_k[k], "n": r["n"],
                        "z_analytic": float(z_arr[k]), "z_mc": r["z_mc"],
                        "abs_diff": abs(float(z_arr[k]) - r["z_mc"])
                        if not np.isnan(r["z_mc"]) else np.nan,
                    })

        del lat, Z, obs
        gc.collect()

    per_pert = pd.DataFrame(all_rows)
    per_pert.to_csv(os.path.join(metrics_dir, "per_pert_z.csv"), index=False)
    print(f"\n[perm_null] {len(per_pert)} per-pert rows")

    # ROC/PRC summary on z and hotelling
    score_cols = [("z", "z")]
    if do_hotelling:
        score_cols.append(("hotelling_neglog10p", "hotelling"))
    roc_rows = []
    eval_df = per_pert[per_pert["in_eval"]]
    for col, tag in score_cols:
        for (method, ct), g in eval_df.groupby(["method", "cell_type"]):
            disc = discrimination(g["is_tp"].values, g[col].values)
            roc_rows.append({"method": method, "cell_type": ct, "score": tag,
                             "auroc": disc["auroc"], "auprc": disc["auprc"],
                             "n_tp": int(g["is_tp"].sum()),
                             "n_tn": int((~g["is_tp"]).sum())})
        for method, g in eval_df.groupby("method"):
            disc = discrimination(g["is_tp"].values, g[col].values)
            roc_rows.append({"method": method, "cell_type": "POOLED", "score": tag,
                             "auroc": disc["auroc"], "auprc": disc["auprc"],
                             "n_tp": int(g["is_tp"].sum()),
                             "n_tn": int((~g["is_tp"]).sum())})
    roc_summary = pd.DataFrame(roc_rows)
    roc_summary.to_csv(os.path.join(metrics_dir, "roc_summary.csv"), index=False)

    # Wide summary table
    srows = {}
    for _, r in roc_summary.iterrows():
        d = srows.setdefault(r["method"], {"method": r["method"]})
        where = "pooled" if r["cell_type"] == "POOLED" else None
        if where == "pooled":
            d[f"{r['score']}_pooled_auroc"] = r["auroc"]
            d[f"{r['score']}_pooled_auprc"] = r["auprc"]
    for (method, score), g in roc_summary[roc_summary["cell_type"] != "POOLED"] \
            .groupby(["method", "score"]):
        d = srows.setdefault(method, {"method": method})
        d[f"{score}_perct_mean_auroc"] = g["auroc"].mean()
        d[f"{score}_perct_mean_auprc"] = g["auprc"].mean()
    pd.DataFrame(list(srows.values())).to_csv(
        os.path.join(metrics_dir, "summary_table.csv"), index=False)

    # MC validation report
    if do_mc and mc_rows:
        mc_df = pd.DataFrame(mc_rows)
        mc_df.to_csv(os.path.join(metrics_dir, "mc_validation.csv"), index=False)
        mean_abs = mc_df["abs_diff"].mean()
        ok = "OK" if mean_abs < 0.1 else "WARN (non-Gaussian pool?)"
        print(f"[sanity] analytic-vs-MC mean|Δz| = {mean_abs:.4f} over "
              f"{len(mc_df)} sampled perts [{ok}]")

    # Sanity: z should NOT trend with n (vs raw L2 which does)
    if not eval_df.empty:
        from scipy.stats import spearmanr
        print("\n[sanity] ---- permutation-null sanity checks ----")
        for (method, ct), g in eval_df.groupby(["method", "cell_type"]):
            v = g[["z", "n_pert_cells", "T_obs"]].dropna()
            if len(v) >= 5:
                rho_z = spearmanr(v["z"], v["n_pert_cells"]).correlation
                rho_raw = spearmanr(v["T_obs"], v["n_pert_cells"]).correlation
                print(f"[sanity] {method[:18]:18s} {ct[:30]:30s} "
                      f"spearman(z,n)={rho_z:+.3f}  spearman(rawT,n)={rho_raw:+.3f}")

    # Plots
    try:
        plot_pooled_curves(per_pert, "z", method_names, plots_dir,
                           cfg.get("fig_format", "pdf"), cfg.get("dpi", 150), "z")
        if do_hotelling:
            plot_pooled_curves(per_pert, "hotelling_neglog10p", method_names, plots_dir,
                               cfg.get("fig_format", "pdf"), cfg.get("dpi", 150),
                               "hotelling")
        plot_z_vs_n(per_pert, plots_dir, cfg.get("fig_format", "pdf"), cfg.get("dpi", 150))
        # TP-vs-FP violins of the permutation-null z (and Hotelling -log10 p)
        _zmetrics = [m for m in ["z", "hotelling_neglog10p"] if m in per_pert.columns]
        tp_fp_violins(per_pert, _zmetrics, plots_dir, "z_violins",
                      fmt=cfg.get("fig_format", "pdf"), dpi=cfg.get("dpi", 150))
    except Exception as e:
        warnings.warn(f"plotting failed (metrics still saved): {e}")

    print(f"\n[perm_null] done in {time.time()-t0:.0f}s -> {out_dir}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def load_config(config, statistic, out_dir, overrides=(), settings=SETTINGS):
    """Merge, in this order: the scorer settings, the scoring config, the statistic and the
    ``KEY=VALUE`` overrides; then set the output folder."""
    cfg = OmegaConf.merge(OmegaConf.load(settings), OmegaConf.load(config),
                          OmegaConf.from_dotlist([f"statistic={statistic}", *overrides]))
    cfg.output_dir = out_dir
    return cfg


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Permutation-calibrated z of every (cell type, perturbation) pair in one or "
                    "more latent spaces, and AUROC / AUPRC against the ED/ND labels.")
    p.add_argument("--config", required=True,
                   help="scoring config (YAML) written by scoring/make_configs.py")
    p.add_argument("--statistic", required=True, choices=["l2", "energy", "silhouette"])
    p.add_argument("--out-dir", required=True,
                   help="output folder; metrics/ and plots/ are written into it")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override one setting of scorer_settings.yaml or the config, "
                        "e.g. --set null_pool=control (repeatable)")
    p.add_argument("--settings", default=SETTINGS,
                   help="scorer settings (default: scoring/scorer_settings.yaml)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run(load_config(args.config, args.statistic, args.out_dir, args.overrides, args.settings))


if __name__ == "__main__":
    main()
