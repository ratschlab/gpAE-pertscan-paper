#!/usr/bin/env python
"""Per-pair penetrance and weighting table of the four datasets, and its summaries by tier.

Per (cell type, perturbation) pair, the script joins penetrance estimators that do not use gpAE
with the weighting effect of gpAE-Welch, LR<K>_<nb|crps> = ln(gpAE_topK / Welch_topK) for K = 10,
50, 100, and summarises them by dataset and tier for analyses/penetrance/summarise.py (Extended
Data Fig. 5b, x axis of Fig. 5a) and analyses/knockdown_dose/ (Extended Data Fig. 5c). The
penetrance columns the paper reads are frac_ko (Mixscape knockout fraction, where Mixscape does
not abstain), pi_mom_rel (response homogeneity relative to a homogeneous shift, where t_shift >= 5)
and ot_pi_S50_wm and ot_pi_mix_wm (own target below the controls, where E0 >= 1). The weight
columns are the Kish efficiency, the mean posterior r and the r-weighted enrichments G_z, E_KO and
E_kd, with pred = 2 ln G_z + ln Kish.

Dataset keys: shiD, santinha, frangiehD and k562 (Replogle essential); all but Santinha have the
own-target expression redrawn. Santinha's tiers are VALIDATED (its 12 arrayed-validated pairs) and
ND. All CIs come from one default_rng(20261030), drawn in the order of the sections of main(), so
they depend on --datasets and its order; the medians do not.

Inputs: --mixscape (baselines/mixscape/mixscape_penetrance.py), --own-target (own_target.py),
--posteriors (posteriors.py), and --rank-ratio-tables and --signal (the seed-42 per-pair tables of
analyses/rank_ratio). Outputs in --out (refuses to overwrite): per_pair_penetrance_weighting.csv,
per_pair_backbone_cell_level.csv and the summary tables of the numbered sections of main().

Example:
    python analyses/penetrance/penetrance_table.py --mixscape mixscape --own-target own_target \\
        --posteriors posteriors --rank-ratio-tables rank_ratio/seed42 \\
        --signal rank_ratio/signal_seed42 --out penetrance_tables
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

DATASETS = ["shiD", "santinha", "frangiehD", "k562"]
LABEL = {"shiD": "Shi-D", "santinha": "Santinha", "frangiehD": "Frangieh-D", "k562": "K562"}
NULL_PREFIX = {"shiD": "Safe_target", "frangiehD": "ONE_NON-GENE_SITE", "k562": "NTCelem_",
               "santinha": None}
CTRL = {"shiD": "Non_target", "santinha": "control", "frangiehD": "control", "k562": "control"}
OT_NAME = {"shiD": "shi", "santinha": "santinha", "frangiehD": "frangieh",
           "k562": "k562"}   # folders of own_target.py
BB = {"nb": "gpAE-NB", "crps": "gpAE-CRPS"}
KS = [10, 50, 100]
TIERS = ["WEAK", "MID", "STRONG"]
RNG = np.random.default_rng(20261030)
T_IDENT = 5.0      # response homogeneity: cross-fitted shift t needed before pi_mom is read
E0_MIN = 1.0       # own target: expected control count at the median library needed
# input folders, set by main()
MIXSCAPE = None
OWN_TARGET = None
POSTERIORS = None
RR_TABLES = None
RR_SIGNAL = None


# ----------------------------------------------------------------------------------- loading
def post_dir(ds):
    return POSTERIORS


def load_pairs(ds):
    """Per-pair table: rank-ratio per-pair scores + tiers + Kish + Mixscape/PSM + own target."""
    if ds == "santinha":
        pp = pd.read_csv(os.path.join(RR_TABLES, "per_pair_santinha_validated.csv"))
        ed = pd.read_csv(os.path.join(RR_TABLES, "per_pair_santinha_EDND.csv"))[
            ["ct", "pert", "pos", "tier"]]
        pp = pp.merge(ed.rename(columns={"pos": "pos_ednd", "tier": "tier_ednd"}),
                      on=["ct", "pert"], how="left")
        pp["tier"] = np.where(pp["pos"], "VALIDATED", "ND")
    else:
        pp = pd.read_csv(os.path.join(RR_TABLES, f"per_pair_{ds}_EDND.csv"))
    pp["dataset"] = ds
    for bb, src in BB.items():
        s = pd.read_csv(os.path.join(RR_SIGNAL, f"ours_{ds}_{bb}.csv"))
        s = s[s.method == src][["ct", "pert", "n_pos_eff_max", "n_ctrl_max"]]
        pp = pp.merge(s.rename(columns={"n_pos_eff_max": f"neff_{bb}",
                                        "n_ctrl_max": f"neff_ctrl_{bb}"}),
                      on=["ct", "pert"], how="left")
    ms = pd.read_csv(os.path.join(MIXSCAPE, ds, "pairs.csv"))
    pp = pp.merge(ms.drop(columns=["dataset"]), on=["ct", "pert"], how="left", validate="1:1")
    ot_path = os.path.join(OWN_TARGET, OT_NAME[ds], "pairs.csv")
    if os.path.exists(ot_path):
        ot = pd.read_csv(ot_path)
        ot = ot[ot.kind == "own_target"]
        keep = ["ct", "pert", "E0", "P0", "kd_ratio_norm", "pi_S25", "pi_S50", "pi_S75",
                "pi_S50_lo", "pi_S50_hi", "pi_mix", "kappa_mix", "lrt_mix", "ctrl_mean_count",
                "ctrl_frac_zero", "status"]
        ot = ot[[c for c in keep if c in ot.columns]].rename(columns={c: f"ot_{c}"
                                                                      for c in keep[2:]})
        pp = pp.merge(ot, on=["ct", "pert"], how="left", validate="1:1")
    for K in KS:
        for bb, src in BB.items():
            pp[f"LR{K}_{bb}"] = np.log(pp[f"{src}_top{K}"] / pp[f"Welch_top{K}"])
        pp[f"logstr{K}"] = np.log(pp[f"Wilcoxon_top{K}"])
    for bb in BB:
        pp[f"kish_{bb}"] = pp[f"neff_{bb}"] / pp["n_cells"]
        # control-side Kish of the r_matched controls
        pp[f"kish_ctrl_{bb}"] = pp[f"neff_ctrl_{bb}"] / pp["n_ctrl"]
    pp["is_null_arm"] = (pp["pert"].astype(str).str.startswith(NULL_PREFIX[ds]) if NULL_PREFIX[ds]
                         else False)
    pp["pi_mom_ident"] = np.where(pp["psm_t_shift"] >= T_IDENT, pp["psm_pi_mom"], np.nan)
    # homogeneous-shift calibration of the PSM index: under H0 every labelled cell is shifted by
    # the same m, so z_pert ~ N(m, var_c) and var_p / var_c ~ F(n_p - 1, n_c - 1); E_hom = expected
    # pi_mom under H0 at the pair's own n and m (simulated, normal approximation), which is < 1
    # because sampling noise in var_p is clipped at 0.
    F = pp["psm_var_p"] / pp["psm_var_c"]
    pp["psm_F_p"] = stats.f.sf(F, pp["psm_n_p"] - 1, pp["psm_n_c"] - 1)
    ehom = []
    rng = np.random.default_rng(7)
    for m, vc, n_p, n_c in zip(pp["psm_m"], pp["psm_var_c"], pp["psm_n_p"], pp["psm_n_c"]):
        if not np.isfinite(m) or not np.isfinite(vc) or n_p < 6:
            ehom.append(np.nan)
            continue
        mh = rng.normal(m, np.sqrt(vc / n_p + vc / n_c), 500)
        vp = vc * rng.chisquare(n_p - 1, 500) / (n_p - 1)
        vcs = vc * rng.chisquare(n_c - 1, 500) / (n_c - 1)
        ex = np.maximum(vp - vcs, 0)
        ehom.append(float(np.mean(mh ** 2 / (mh ** 2 + ex))))
    pp["psm_E_hom"] = ehom
    pp["pi_mom_rel"] = np.where(pp["psm_t_shift"] >= T_IDENT, pp["psm_pi_mom"] / pp["psm_E_hom"],
                                np.nan)
    if "ot_E0" in pp:
        pp["ot_pi_S50_wm"] = np.where(pp["ot_E0"] >= E0_MIN, pp["ot_pi_S50"], np.nan)
        pp["ot_pi_mix_wm"] = np.where(pp["ot_E0"] >= E0_MIN, pp["ot_pi_mix"], np.nan)
    return pp


def cell_level(ds, pp):
    """Per pair x backbone: r statistics and r-weighted enrichment of response labels that do not
    use gpAE."""
    ms = pd.concat([pd.read_csv(f) for f in sorted(
        __import__("glob").glob(os.path.join(MIXSCAPE, ds, "cells_*.csv.gz")))],
        ignore_index=True)
    ms = ms[ms.pert != CTRL[ds]]
    ot_path = os.path.join(OWN_TARGET, OT_NAME[ds], "cells.csv.gz")
    ot = pd.read_csv(ot_path)[["obs_name", "u", "gamma"]] if os.path.exists(ot_path) else None
    rows = []
    for bb in BB:
        po = pd.read_csv(os.path.join(post_dir(ds), f"posterior_{ds}_{bb}.csv.gz"))
        d = ms.merge(po[["obs_name", "posterior"]], on="obs_name", how="left", validate="1:1")
        if d["posterior"].isna().any():
            raise SystemExit(f"{ds} {bb}: {d['posterior'].isna().sum()} cells without posterior")
        if ot is not None:
            d = d.merge(ot, on="obs_name", how="left")
        for (ct, pert), g in d.groupby(["ct", "pert"], sort=False):
            r = g["posterior"].to_numpy(float)
            ko = (g["ms_class_global"].to_numpy() == "KO").astype(float)
            pko = g["p_ko"].to_numpy(float)
            z = g["psm_z"].to_numpy(float)
            w = r / r.sum()
            row = {"dataset": ds, "ct": ct, "pert": pert, "bb": bb, "n": len(r), "mean_r": r.mean(),
                   "median_r": np.median(r), "kish_r": (r.sum() ** 2 / (r ** 2).sum()) / len(r),
                   "cv_r": r.std() / r.mean() if r.mean() > 0 else np.nan}
            ok = np.isfinite(z)
            if ok.sum() > 5 and z[ok].mean() > 0:
                row["G_z"] = float((w[ok] * z[ok]).sum() / w[ok].sum() / z[ok].mean())
            if ok.sum() > 5:
                row["rho_r_z"] = float(stats.spearmanr(r[ok], z[ok]).correlation)
            if ko.sum() >= 1:
                row["E_KO"] = float((w * ko).sum() / ko.mean())
            if ko.sum() >= 5 and (1 - ko).sum() >= 5:
                row["auc_r_KO"] = float(stats.mannwhitneyu(r[ko == 1], r[ko == 0]).statistic
                                        / (ko.sum() * (1 - ko).sum()))
            if np.nanmax(pko) > 0:
                row["E_pko"] = float((w * pko).sum() / pko.mean())
            if ot is not None and "gamma" in g and g["gamma"].notna().sum() > 5:
                ga = g["gamma"].to_numpy(float)
                okg = np.isfinite(ga)
                if ga[okg].mean() > 0:
                    row["E_kd"] = float((w[okg] * ga[okg]).sum() / w[okg].sum() / ga[okg].mean())
                kd = (ga[okg] > 0.5)
                if kd.sum() >= 5 and (~kd).sum() >= 5:
                    rr = r[okg]
                    row["auc_r_kd"] = float(stats.mannwhitneyu(rr[kd], rr[~kd]).statistic
                                            / (kd.sum() * (~kd).sum()))
                uu = g["u"].to_numpy(float)
                oku = np.isfinite(uu)
                if oku.sum() > 5:
                    row["rho_r_negu"] = float(stats.spearmanr(r[oku], -uu[oku]).correlation)
            rows.append(row)
    cl = pd.DataFrame(rows)
    wide = cl.pivot_table(index=["dataset", "ct", "pert"], columns="bb",
                          values=[c for c in cl.columns if c not in ("dataset", "ct", "pert", "bb",
                                                                     "n")])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    out = pp.merge(wide.reset_index(), on=["dataset", "ct", "pert"], how="left")
    for bb in BB:
        if f"G_z_{bb}" in out:
            # G_z is a ratio of means: only read where the cross-fitted shift is identifiable
            # (t >= T_IDENT)
            out[f"G_z_{bb}"] = np.where(out["psm_t_shift"] >= T_IDENT, out[f"G_z_{bb}"], np.nan)
            out[f"pred_{bb}"] = 2 * np.log(out[f"G_z_{bb}"]) + np.log(out[f"kish_{bb}"])
            out[f"shortfall10_{bb}"] = out[f"LR10_{bb}"] - out[f"pred_{bb}"]
        if f"E_KO_{bb}" in out:
            # share of the binary-responder ceiling that the weights reach:
            # ln E_KO / ln(1 / frac_KO)
            ok = (out["frac_ko"] > 0) & (out["frac_ko"] < 0.98)
            out[f"ach_KO_{bb}"] = np.where(ok, np.log(out[f"E_KO_{bb}"])
                                           / np.log(1.0 / out["frac_ko"]), np.nan)
    return out, cl


# -------------------------------------------------------------------------------- statistics
def med_ci(x, B=2000):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan, 0
    if x.size < 3:
        return float(np.median(x)), np.nan, np.nan, int(x.size)
    bs = np.median(x[RNG.integers(0, x.size, (B, x.size))], axis=1)
    return float(np.median(x)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), \
        int(x.size)


def rank_resid(y, X):
    """Residual of rank(y) on ranks of the columns of X (for partial Spearman)."""
    ry = stats.rankdata(y)
    if X is None or X.shape[1] == 0:
        return ry - ry.mean()
    RX = np.column_stack([stats.rankdata(c) for c in X.T] + [np.ones(len(y))])
    beta, *_ = np.linalg.lstsq(RX, ry, rcond=None)
    return ry - RX @ beta


def partial_spearman(x, y, Z=None, B=2000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if Z is not None:
        Z = np.asarray(Z, float)
        if Z.ndim == 1:
            Z = Z[:, None]
        ok &= np.all(np.isfinite(Z), axis=1)
        Z = Z[ok]
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8:
        return {"n": n, "rho": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}

    def f(idx):
        zz = Z[idx] if Z is not None else None
        a, b = rank_resid(x[idx], zz), rank_resid(y[idx], zz)
        return float(np.corrcoef(a, b)[0, 1])

    rho = f(np.arange(n))
    bs = np.array([f(RNG.integers(0, n, n)) for _ in range(B)])
    k = 0 if Z is None else Z.shape[1]
    tt = rho * np.sqrt(max(n - 2 - k, 1) / max(1 - rho ** 2, 1e-12))
    p = 2 * stats.t.sf(abs(tt), df=max(n - 2 - k, 1))
    return {"n": n, "rho": rho, "lo": float(np.nanquantile(bs, 0.025)),
            "hi": float(np.nanquantile(bs, 0.975)), "p": p}


def ols(y, X, names, B=2000, cluster=None):
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    y, X = y[ok], X[ok]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    n = len(y)
    bs = []
    for _ in range(B):
        idx = RNG.integers(0, n, n)
        bb, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        bs.append(bb)
    bs = np.array(bs)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var()
    return pd.DataFrame({"term": names, "beta": beta, "lo": np.quantile(bs, 0.025, axis=0),
                         "hi": np.quantile(bs, 0.975, axis=0)}).assign(n=n, r2=r2)


# -------------------------------------------------------------------------------------- main
def main():
    global MIXSCAPE, OWN_TARGET, POSTERIORS, RR_TABLES, RR_SIGNAL
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mixscape", required=True,
                    help="folder of the Mixscape runs: <ds>/pairs.csv, <ds>/cells_*.csv.gz")
    ap.add_argument("--own-target", required=True,
                    help="folder of the own-target runs: <shi|santinha|frangieh|k562>/")
    ap.add_argument("--posteriors", required=True,
                    help="folder of posterior_<ds>_<nb|crps>.csv.gz")
    ap.add_argument("--rank-ratio-tables", required=True,
                    help="folder of the seed-42 per-pair top-K tables per_pair_<ds>_<labels>.csv")
    ap.add_argument("--signal", required=True,
                    help="folder of the seed-42 per-pair signal files ours_<ds>_<nb|crps>.csv")
    ap.add_argument("--shi-mixscape-before-redraw", default=None,
                    help="optional earlier Mixscape detection table of Shi before the redraw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    MIXSCAPE, OWN_TARGET, POSTERIORS = a.mixscape, a.own_target, a.posteriors
    RR_TABLES, RR_SIGNAL = a.rank_ratio_tables, a.signal
    os.makedirs(a.out)
    DATASETS[:] = a.datasets
    allp, allc = [], []
    for ds in DATASETS:
        pp = load_pairs(ds)
        pp, cl = cell_level(ds, pp)
        allp.append(pp)
        allc.append(cl)
        print(ds, pp.shape, flush=True)
    P = pd.concat(allp, ignore_index=True)
    C = pd.concat(allc, ignore_index=True)
    P.to_csv(os.path.join(a.out, "per_pair_penetrance_weighting.csv"), index=False)
    C.to_csv(os.path.join(a.out, "per_pair_backbone_cell_level.csv"), index=False)

    # ---- 1. penetrance by dataset x tier
    rows = []
    for ds in DATASETS:
        d = P[P.dataset == ds]
        tiers = ["VALIDATED", "ND"] if ds == "santinha" else TIERS + ["ND"]
        for tier in tiers + ["ALLPOS"]:
            s = d[d["pos"]] if tier == "ALLPOS" else d[(d.tier == tier) & ~d.is_null_arm]
            row = {"dataset": LABEL[ds], "tier": tier, "n_pairs": len(s),
                   "n_cells_median": float(s.n_cells.median()) if len(s) else np.nan,
                   "mixscape_abstain_frac": float(s.abstained.mean()) if len(s) else np.nan}
            for col, nm in [("frac_ko", "fracKO_all"), ("mean_pko", "meanpKO_all")]:
                m, lo, hi, n = med_ci(s[col])
                row.update({f"{nm}_med": m, f"{nm}_lo": lo, f"{nm}_hi": hi})
            m, lo, hi, n = med_ci(s.loc[~s.abstained.astype(bool), "frac_ko"])
            row.update({"fracKO_detected_med": m, "fracKO_detected_lo": lo,
                        "fracKO_detected_hi": hi, "n_detected": n})
            m, lo, hi, n = med_ci(s["pi_mom_ident"])
            row.update({"pimom_med": m, "pimom_lo": lo, "pimom_hi": hi, "n_pimom_ident": n})
            m, lo, hi, n = med_ci(s["pi_mom_rel"])
            row.update({"pimom_rel_med": m, "pimom_rel_lo": lo, "pimom_rel_hi": hi})
            idn = s[s["psm_t_shift"] >= T_IDENT]
            if len(idn):
                q = (stats.false_discovery_control(idn["psm_F_p"].clip(1e-300, 1).values)
                     if len(idn) > 1 else idn["psm_F_p"].values)
                row["frac_ident_var_excess_q05"] = float(np.mean(q < 0.05))
                row["Ehom_med"] = float(idn["psm_E_hom"].median())
            m, lo, hi, n = med_ci(s["psm_t_shift"])
            row.update({"tshift_med": m})
            if "ot_pi_S50" in s:
                for col, nm in [("ot_pi_S50", "otS50_all"), ("ot_pi_S50_wm", "otS50_wm"),
                                ("ot_pi_mix_wm", "otmix_wm"), ("ot_kd_ratio_norm", "ot_kdratio")]:
                    m, lo, hi, n = med_ci(s[col])
                    row.update({f"{nm}_med": m, f"{nm}_lo": lo, f"{nm}_hi": hi, f"{nm}_n": n})
            for bb in BB:
                for col in ["mean_r", "kish", "kish_ctrl", "G_z", "E_KO", "ach_KO", "auc_r_KO",
                            "rho_r_z", "E_kd", "auc_r_kd", "pred", "shortfall10", "LR10", "LR50",
                            "LR100"]:
                    c = f"{col}_{bb}"
                    if c in s:
                        row[f"{c}_med"] = float(s[c].median())
            rows.append(row)
    T1 = pd.DataFrame(rows)
    T1.to_csv(os.path.join(a.out, "penetrance_by_dataset_tier.csv"), index=False)

    # ---- 1b. null arms (estimator calibration)
    nrows = []
    for ds in DATASETS:
        s = P[(P.dataset == ds) & P.is_null_arm]
        if len(s):
            nrows.append({"dataset": LABEL[ds], "n_null_arms": len(s),
                          "n_called_pos": int(s["pos"].sum()),
                          "mixscape_detected": int((~s.abstained.astype(bool)).sum()),
                          "fracKO_mean": float(s.frac_ko.mean()),
                          "fracKO_max": float(s.frac_ko.max()),
                          "tshift_median": float(s.psm_t_shift.median()),
                          "tshift_max": float(s.psm_t_shift.max()),
                          "n_tshift_ge5": int((s.psm_t_shift >= T_IDENT).sum())})
    pd.DataFrame(nrows).to_csv(os.path.join(a.out, "null_arm_calibration.csv"), index=False)

    # ---- 2. within-dataset association: penetrance vs weighting effect (positives, non-null)
    arows = []
    pen_cols = [("frac_ko", "Mixscape frac_KO (detected pairs)"),
                ("pi_mom_rel", "PSM homogeneity (t>=5)"),
                ("ot_pi_S50_wm", "own-target pi_S50 (E0>=1)"),
                ("ot_pi_mix_wm", "own-target pi_mix (E0>=1)"),
                ("mean_r_nb", "gpAE mean r (NB run)")]
    for ds in DATASETS:
        d = P[(P.dataset == ds) & P["pos"] & ~P.is_null_arm]
        for col, nm in pen_cols:
            if col not in d:
                continue
            dd = d[~d.abstained.astype(bool)] if col == "frac_ko" else d
            for bb in BB:
                for K in KS:
                    y = dd[f"LR{K}_{bb}"]
                    r0 = partial_spearman(dd[col], y)
                    r1 = partial_spearman(dd[col], y, np.column_stack([dd[f"logstr{K}"],
                                                                       np.log(dd.n_cells)]))
                    arows.append({"dataset": LABEL[ds], "penetrance": nm, "bb": bb, "K": K,
                                  "n": r0["n"], "rho": r0["rho"], "rho_lo": r0["lo"],
                                  "rho_hi": r0["hi"], "p": r0["p"], "prho_adj": r1["rho"],
                                  "prho_lo": r1["lo"], "prho_hi": r1["hi"], "p_adj": r1["p"]})
    T2 = pd.DataFrame(arows)
    T2.to_csv(os.path.join(a.out, "within_dataset_penetrance_vs_weighting.csv"), index=False)

    # ---- 3. mechanism: enrichment and kish vs weighting effect (positives); does G_z track
    # penetrance?
    mrows = []
    for ds in DATASETS:
        d = P[(P.dataset == ds) & P["pos"] & ~P.is_null_arm]
        for bb in BB:
            for xc, yc, adj in [("pi_mom_rel", f"G_z_{bb}", False),
                                ("frac_ko", f"E_KO_{bb}", False),
                                (f"pred_{bb}", f"LR10_{bb}", False),
                                (f"pred_{bb}", f"LR50_{bb}", False),
                                (f"G_z_{bb}", f"LR10_{bb}", True),
                                (f"kish_{bb}", f"LR10_{bb}", True),
                                ("ot_pi_S50_wm", f"E_kd_{bb}", False),
                                ("frac_ko", f"kish_{bb}", False),
                                ("frac_ko", f"kish_ctrl_{bb}", False),
                                ("pi_mom_rel", f"kish_ctrl_{bb}", False),
                                (f"mean_r_{bb}", f"kish_ctrl_{bb}", False),
                                (f"kish_ctrl_{bb}", f"shortfall10_{bb}", False),
                                (f"kish_ctrl_{bb}", f"LR10_{bb}", True)]:
                if xc not in d or yc not in d:
                    continue
                dd = d[~d.abstained.astype(bool)] if xc == "frac_ko" else d
                Z = np.column_stack([dd["logstr10"], np.log(dd.n_cells)]) if adj else None
                r = partial_spearman(dd[xc], dd[yc], Z)
                mrows.append({"dataset": LABEL[ds], "bb": bb, "x": xc, "y": yc, "adjusted": adj,
                              **r})
    pd.DataFrame(mrows).to_csv(os.path.join(a.out, "mechanism_correlations.csv"), index=False)

    # ---- 4. across datasets: pooled regressions (positives, non-null, Mixscape-detected)
    reg = []
    d = P[P["pos"] & ~P.is_null_arm & ~P.abstained.astype(bool)].copy()
    dsets = [x for x in DATASETS if x != "shiD"]
    for bb in BB:
        for K in KS:
            for pen in ["frac_ko", "pi_mom_rel"]:
                dd = d[np.isfinite(d[pen])]
                base = [np.ones(len(dd)), dd[f"logstr{K}"].values, np.log(dd.n_cells.values)]
                dummies = [(dd.dataset == x).astype(float).values for x in dsets]
                names0 = ["const", "log_strength", "log_ncells"] + [f"ds_{x}" for x in dsets]
                m0 = ols(dd[f"LR{K}_{bb}"], np.column_stack(base + dummies), names0)
                m1 = ols(dd[f"LR{K}_{bb}"], np.column_stack(base + dummies + [dd[pen].values]),
                         names0 + [pen])
                m2 = ols(dd[f"LR{K}_{bb}"], np.column_stack(base + [dd[pen].values]),
                         names0[:3] + [pen])
                for nm, m in [("datasetFE", m0), ("datasetFE+pen", m1), ("pen_only", m2)]:
                    reg.append(m.assign(model=nm, bb=bb, K=K, pen=pen))
    for bb in BB:
        dd = P[P["pos"] & ~P.is_null_arm & np.isfinite(P[f"G_z_{bb}"])].copy()
        dsets2 = [x for x in DATASETS if x != DATASETS[0]]
        dummies = [(dd.dataset == x).astype(float).values for x in dsets2]
        Xb = [np.ones(len(dd)), 2 * np.log(dd[f"G_z_{bb}"].values), np.log(dd[f"kish_{bb}"].values),
              np.log(dd[f"kish_ctrl_{bb}"].values)]
        nb_ = ["const", "2lnG_z", "ln_kish_pert", "ln_kish_ctrl"]
        for nm, X, names in [("bookkeeping", Xb, nb_),
                             ("bookkeeping+datasetFE", Xb + dummies,
                              nb_ + [f"ds_{x}" for x in dsets2]),
                             ("datasetFE_only", [np.ones(len(dd))] + dummies,
                              ["const"] + [f"ds_{x}" for x in dsets2])]:
            reg.append(ols(dd[f"LR10_{bb}"], np.column_stack(X), names).assign(model=nm, bb=bb,
                                                                              K=10,
                                                                              pen="bookkeeping"))
    pd.concat(reg).to_csv(os.path.join(a.out, "pooled_regressions.csv"), index=False)

    # ---- 5. cross-dataset penetrance contrasts at the same tier (Mann-Whitney, Hodges-Lehmann)
    crow = []
    for tier in TIERS + ["ALLPOS"]:
        for col in ["frac_ko", "pi_mom_rel", "ot_pi_mix_wm", "mean_r_nb", "mean_r_crps", "G_z_nb",
                    "G_z_crps", "kish_nb", "LR10_nb", "LR10_crps"]:
            for a_ds, b_ds in [("frangiehD", "shiD"), ("k562", "shiD"), ("frangiehD", "k562"),
                               ("santinha", "shiD"), ("santinha", "frangiehD"),
                               ("santinha", "k562")]:
                def sel(ds):
                    s = P[(P.dataset == ds) & ~P.is_null_arm]
                    if tier == "ALLPOS" or ds == "santinha":
                        s = s[s["pos"]]
                    else:
                        s = s[s.tier == tier]
                    if col == "frac_ko":
                        s = s[~s.abstained.astype(bool)]
                    return s[col].dropna().values
                xa, xb = sel(a_ds), sel(b_ds)
                if len(xa) < 3 or len(xb) < 3:
                    continue
                u = stats.mannwhitneyu(xa, xb)
                hl = np.median(np.subtract.outer(xa, xb))
                crow.append({"tier": tier, "metric": col, "a": LABEL[a_ds], "b": LABEL[b_ds],
                             "n_a": len(xa), "n_b": len(xb), "med_a": np.median(xa),
                             "med_b": np.median(xb), "HL_shift": hl,
                             "AUC_a_gt_b": u.statistic / (len(xa) * len(xb)), "p_MW": u.pvalue})
    pd.DataFrame(crow).to_csv(os.path.join(a.out, "cross_dataset_contrasts.csv"), index=False)

    # ---- 6. convergent validity of the penetrance estimators (positives + all non-null pairs)
    vrows = []
    pairs_ = [("frac_ko", "pi_mom_rel"), ("frac_ko", "ot_pi_S50_wm"),
              ("pi_mom_rel", "ot_pi_S50_wm"), ("pi_mom_rel", "ot_pi_mix_wm"),
              ("frac_ko", "mean_r_nb"), ("pi_mom_rel", "mean_r_nb"), ("ot_pi_S50_wm", "mean_r_nb"),
              ("frac_ko", "ot_pi_mix_wm")]
    for ds in DATASETS:
        for scope in ["pos", "all_nonnull"]:
            d = P[(P.dataset == ds) & ~P.is_null_arm]
            if scope == "pos":
                d = d[d["pos"]]
            for x, y in pairs_:
                if x not in d or y not in d:
                    continue
                dd = d[~d.abstained.astype(bool)] if "frac_ko" in (x, y) else d
                r = partial_spearman(dd[x], dd[y], B=500)
                vrows.append({"dataset": LABEL[ds], "scope": scope, "x": x, "y": y, **r})
    pd.DataFrame(vrows).to_csv(os.path.join(a.out, "estimator_agreement.csv"), index=False)

    # ---- 7. does the perturbed-side bookkeeping predict the observed weighting effect?
    # (positives)
    prow = []
    for ds in DATASETS:
        d = P[(P.dataset == ds) & P["pos"] & ~P.is_null_arm]
        for bb in BB:
            dd = d[np.isfinite(d.get(f"pred_{bb}", np.nan)) & np.isfinite(d[f"LR10_{bb}"])]
            if len(dd) < 3:
                continue
            for K in KS:
                obs_, pr = dd[f"LR{K}_{bb}"].values, dd[f"pred_{bb}"].values
                prow.append({"dataset": LABEL[ds], "bb": bb, "K": K, "n": len(dd),
                             "frac_pred_gain": float(np.mean(pr > 0)),
                             "frac_obs_gain": float(np.mean(obs_ > 0)),
                             "sign_concordance": float(np.mean(np.sign(pr) == np.sign(obs_))),
                             "median_pred": float(np.median(pr)),
                             "median_obs": float(np.median(obs_)),
                             "median_2lnG": float(np.median(2 * np.log(dd[f"G_z_{bb}"]))),
                             "median_ln_kish": float(np.median(np.log(dd[f"kish_{bb}"]))),
                             "spearman_pred_obs": float(stats.spearmanr(pr, obs_).correlation)})
    pd.DataFrame(prow).to_csv(os.path.join(a.out, "prediction_vs_observed.csv"), index=False)

    # ---- 9. dose-response: weighting effect by penetrance bin (positives, non-null)
    brow = []
    edges = [-0.01, 0.6, 0.8, 0.9, 10.0]
    names = ["<=0.6", "0.6-0.8", "0.8-0.9", ">0.9"]
    for ds in DATASETS:
        d = P[(P.dataset == ds) & P["pos"] & ~P.is_null_arm]
        for col, nm in [("ot_pi_mix_wm", "own-target pi_mix (E0>=1)"),
                        ("ot_pi_S50_wm", "own-target pi_S50 (E0>=1)"),
                        ("frac_ko", "Mixscape frac_KO (detected)"),
                        ("pi_mom_rel", "PSM homogeneity (t>=5)")]:
            if col not in d:
                continue
            dd = d[~d.abstained.astype(bool)] if col == "frac_ko" else d
            dd = dd[np.isfinite(dd[col])]
            b = pd.cut(dd[col], edges, labels=names)
            for lab in names:
                s = dd[b == lab]
                row = {"dataset": LABEL[ds], "penetrance": nm, "bin": lab, "n": len(s)}
                for bb in BB:
                    m, lo, hi, _ = med_ci(s[f"LR10_{bb}"])
                    row.update({f"LR10_{bb}_med": m, f"LR10_{bb}_lo": lo, f"LR10_{bb}_hi": hi,
                                f"kish_{bb}_med": float(s[f"kish_{bb}"].median()) if len(s)
                                else np.nan})
                brow.append(row)
    pd.DataFrame(brow).to_csv(os.path.join(a.out, "dose_response_bins.csv"), index=False)

    # ---- 10. own target: penetrance (pi_mix) vs knockdown depth (kappa) as predictors of the
    # weighting effect
    orow = []
    for ds in DATASETS:
        d = P[(P.dataset == ds) & P["pos"] & ~P.is_null_arm]
        if "ot_pi_mix_wm" not in d:
            continue
        d = d[np.isfinite(d["ot_pi_mix_wm"])]
        for bb in BB:
            for x, adj_cols in [("ot_pi_mix_wm", ["ot_kappa_mix", "logstr10", "logn"]),
                                ("ot_kappa_mix", ["ot_pi_mix_wm", "logstr10", "logn"]),
                                ("ot_kd_ratio_norm", ["logstr10", "logn"])]:
                dd = d.assign(logn=np.log(d.n_cells))
                r = partial_spearman(dd[x], dd[f"LR10_{bb}"],
                                     np.column_stack([dd[c] for c in adj_cols]))
                orow.append({"dataset": LABEL[ds], "bb": bb, "x": x,
                             "adjusted_for": "+".join(adj_cols), **r})
    pd.DataFrame(orow).to_csv(os.path.join(a.out, "owntarget_penetrance_vs_depth.csv"), index=False)

    # ---- 8. Shi: Mixscape on the model input (own target redrawn) against an earlier run on the
    # data before the redraw (optional input)
    jp = a.shi_mixscape_before_redraw
    if jp and os.path.exists(jp):
        j = pd.read_csv(jp).rename(columns={"frac_ko": "frac_ko_before_redraw",
                                            "n_cells": "n_cells_before_redraw"})
        s = P[P.dataset == "shiD"].merge(j[["ct", "pert", "frac_ko_before_redraw",
                                            "n_cells_before_redraw"]],
                                         on=["ct", "pert"], how="inner")
        s[["ct", "pert", "pos", "tier", "n_cells", "n_cells_before_redraw", "frac_ko",
           "frac_ko_before_redraw", "abstained"]].to_csv(
            os.path.join(a.out, "shi_mixscape_redrawn_vs_before_redraw.csv"), index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
