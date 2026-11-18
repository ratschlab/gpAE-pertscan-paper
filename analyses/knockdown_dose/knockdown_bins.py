#!/usr/bin/env python3
"""Replogle essential: gpAE-Welch's gain over Welch by the fraction of cells with the target knocked
down, at each of the five training seeds (Extended Data Fig. 5c).

Per pair, the gain is LR10 = ln(gpAE-Welch S_10 / Welch S_10), with S_10 the mean -log10 p of the
pair's 10 smallest gene p-values. The knocked-down fraction is the own-target mixture estimate
ot_pi_mix_wm of the penetrance table (from the target's counts before the own-target redraw;
defined where the controls' expected target count is at least 1). Per seed and backbone (gpAE-NB,
gpAE-CRPS), bins_by_seed.csv holds the median LR10 of the detected (ED), non-targeting-excluded
pairs in four bins of the knocked-down fraction (<= 0.6, 0.6-0.8, 0.8-0.9, > 0.9), overall (tier
ALL) and per tier. With --bins-only, the script computes only these.

Per seed, the run-dependent columns of the penetrance table are replaced for both backbones: the
LR columns, the Kish efficiencies and rho(r, z), the within-pair Spearman correlation of the
pseudo-posterior with the Mixscape response score psm_z. The full run adds the partial Spearman
correlation (rank residuals, 1,000 seeded bootstrap draws) of the knocked-down fraction (pi_mix,
pi_S50) with LR10 under six covariate sets and whether it stays negative in every seed
(partial_rho_by_seed.csv, verdict_by_seed.csv). anchor_seed42_run_columns_vs_penetrance_table.csv
compares seed 42's recomputed columns with the table; --second-estimator-table adds
second_estimator_by_seed.csv. Dataset key k562 = Replogle essential.

Examples (from the repository root; --out is refused if it exists):
    python -m analyses.knockdown_dose.knockdown_bins --bins-only --out knockdown_bins \\
        --penetrance per_pair_penetrance_weighting.csv --per-seed-dir rank_ratio/per_seed
    python -m analyses.knockdown_dose.knockdown_bins --out knockdown_full \\
        --penetrance per_pair_penetrance_weighting.csv --per-seed-dir rank_ratio/per_seed \\
        --signal-dir signal --posteriors-dir posteriors \\
        --mixscape-cells mixscape/replogle_essential/cells_K562.csv.gz
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

SEEDS = [42, 1, 2, 3, 4]
BB = {"nb": "gpAE-NB", "crps": "gpAE-CRPS"}
BINS = [-1, .6, .8, .9, 1.01]
BLAB = ["<=0.6", "0.6-0.8", "0.8-0.9", ">0.9"]


# ---------------------------------------------------------------- partial Spearman (RNG passed in)
def rank_resid(y, X):
    ry = stats.rankdata(y)
    if X is None or X.shape[1] == 0:
        return ry - ry.mean()
    RX = np.column_stack([stats.rankdata(c) for c in X.T] + [np.ones(len(y))])
    beta, *_ = np.linalg.lstsq(RX, ry, rcond=None)
    return ry - RX @ beta


def pspear(x, y, Z, RNG, B=1000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if Z is not None:
        Z = np.asarray(Z, float)
        Z = Z[:, None] if Z.ndim == 1 else Z
        ok &= np.all(np.isfinite(Z), axis=1)
        Z = Z[ok]
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 8:
        return dict(n=n, rho=np.nan, lo=np.nan, hi=np.nan)

    def f(idx):
        zz = Z[idx] if Z is not None else None
        return float(np.corrcoef(rank_resid(x[idx], zz), rank_resid(y[idx], zz))[0, 1])
    rho = f(np.arange(n))
    bs = np.array([f(RNG.integers(0, n, n)) for _ in range(B)])
    return dict(n=n, rho=rho, lo=float(np.nanquantile(bs, .025)),
                hi=float(np.nanquantile(bs, .975)))


def partial_rho(P):
    """partial Spearman of the knocked-down fraction with LR10 (Replogle essential, non-targeting
    elements excluded), same subsets, covariate sets, loop order and RNG for every seed"""
    RNG = np.random.default_rng(20261030)
    P = P.copy()
    P["logn"] = np.log(P.n_cells)
    rows = []
    k = P[(P.dataset == "k562") & ~P.is_null_arm].copy()
    kw = k[np.isfinite(k.ot_pi_mix_wm)]
    for subset, d in [("pos", kw[kw.pos]), ("pos_STRONG", kw[kw.pos & (kw.tier == "STRONG")]),
                      ("pos_MID", kw[kw.pos & (kw.tier == "MID")]),
                      ("pos_WEAK", kw[kw.pos & (kw.tier == "WEAK")]),
                      ("ND", kw[~kw.pos])]:
        for bb in ["nb", "crps"]:
            for x in ["ot_pi_mix_wm", "ot_pi_S50_wm"]:
                for adj_name, cols in [("none", []), ("str+n", ["logstr10", "logn"]),
                                       ("str+n+kappa", ["logstr10", "logn", "ot_kappa_mix"]),
                                       ("str+n+kappa+E0",
                                        ["logstr10", "logn", "ot_kappa_mix", "ot_E0"]),
                                       ("str+n+kappa+E0+kishctrl",
                                        ["logstr10", "logn", "ot_kappa_mix", "ot_E0",
                                         f"kish_ctrl_{bb}"]),
                                       ("str+n+kappa+E0+rho_rz",
                                        ["logstr10", "logn", "ot_kappa_mix", "ot_E0",
                                         f"rho_r_z_{bb}"])]:
                    Z = np.column_stack([d[c] for c in cols]) if cols else None
                    r = pspear(d[x], d[f"LR10_{bb}"], Z, RNG)
                    rows.append(dict(check="k562_owntarget", subset=subset, bb=bb, x=x, y="LR10",
                                     adjusted=adj_name, **r))
    return pd.DataFrame(rows)


def knockdown_bins(P):
    """median LR10 by knocked-down-fraction bin, over all positives (tier ALL) and per tier"""
    k = P[(P.dataset == "k562") & ~P.is_null_arm].copy()
    kw = k[np.isfinite(k.ot_pi_mix_wm)]
    kb = kw[kw.pos].copy()
    kb["bin"] = pd.cut(kb.ot_pi_mix_wm, BINS, labels=BLAB)
    allb = kb.groupby("bin", observed=True).agg(
        n=("pert", "size"), med_LR10_nb=("LR10_nb", "median"),
        med_LR10_crps=("LR10_crps", "median")).reset_index().assign(tier="ALL")
    wt = kb.groupby(["tier", "bin"], observed=True).agg(
        n=("pert", "size"), med_LR10_nb=("LR10_nb", "median"),
        med_LR10_crps=("LR10_crps", "median")).reset_index()
    return pd.concat([allb, wt], ignore_index=True)


def seed_analysis(P):
    """partial correlations and bins of one seed's penetrance table"""
    return partial_rho(P), knockdown_bins(P)


def second_estimator(O):
    """second own-target estimator (pi_s50_nb, counts before the own-target redraw) with this
    seed's LR10"""
    on = O[O.variant == "nonD"]
    rows = []
    for thr in (1, 2):
        s = on[(on.E0 >= thr) & on.pos].copy()
        bins = pd.cut(s.pi_s50_nb, [-np.inf, 0.6, 0.8, 0.9, np.inf], labels=BLAB)
        for bb in ("NB", "CRPS"):
            g = s.groupby(bins, observed=False)[f"{bb}_LR10"].agg(["median", "mean", "size"])
            Z = np.column_stack([stats.rankdata(np.log(s.welch_top10)),
                                 stats.rankdata(np.log(s.n_cells)), np.ones(len(s))])
            rx = (stats.rankdata(s.pi_s50_nb)
                  - Z @ np.linalg.lstsq(Z, stats.rankdata(s.pi_s50_nb), rcond=None)[0])
            ry = (stats.rankdata(s[f"{bb}_LR10"])
                  - Z @ np.linalg.lstsq(Z, stats.rankdata(s[f"{bb}_LR10"]), rcond=None)[0])
            rows.append(dict(E0_min=thr, bb=bb, n=len(s),
                             rho=stats.spearmanr(s.pi_s50_nb, s[f"{bb}_LR10"]).correlation,
                             partial_rho=np.corrcoef(rx, ry)[0, 1],
                             **{f"LR10_med_{k}": v for k, v in g["median"].items()},
                             **{f"n_{k}": v for k, v in g["size"].items()}))
    return pd.DataFrame(rows)


def seed_lr(P0, per_seed_dir, s):
    """the penetrance table with this seed's LR columns of Replogle essential"""
    P = P0.copy()
    k = P.dataset == "k562"
    pp = pd.read_csv(os.path.join(per_seed_dir, f"seed{s}", "per_pair_k562_EDND.csv")).set_index(
        ["ct", "pert"])
    key = list(zip(P.loc[k, "ct"], P.loc[k, "pert"]))
    for bb, src in BB.items():
        for K in (10, 50, 100):
            P.loc[k, f"LR{K}_{bb}"] = np.log(pp[f"{src}_top{K}"].reindex(key).to_numpy()
                                             / pp[f"Welch_top{K}"].reindex(key).to_numpy())
    return P


def seed_run_columns(P, cells, signal_dir, posteriors_dir, s):
    """this seed's Kish and rho(r, z) columns of Replogle essential (in place; returns P)"""
    k = P.dataset == "k562"
    key = list(zip(P.loc[k, "ct"], P.loc[k, "pert"]))
    for bb, src in BB.items():
        sg = pd.read_csv(os.path.join(signal_dir, f"ours_k562_{bb}_s{s}.csv"))
        sg = sg[sg.method == src].set_index(["ct", "pert"])
        P.loc[k, f"kish_{bb}"] = (sg["n_pos_eff_max"].reindex(key).to_numpy()
                                  / P.loc[k, "n_cells"].to_numpy())
        P.loc[k, f"kish_ctrl_{bb}"] = (sg["n_ctrl_max"].reindex(key).to_numpy()
                                       / P.loc[k, "n_ctrl"].to_numpy())
        po = pd.read_csv(os.path.join(posteriors_dir, f"posterior_k562_{bb}_s{s}.csv.gz"))
        d = cells.merge(po[["obs_name", "posterior"]], on="obs_name", how="left", validate="1:1")
        if d.posterior.isna().any():
            sys.exit(f"FATAL seed {s} {bb}: {int(d.posterior.isna().sum())} cells without "
                     "posterior")
        rho = {}
        for (ct, pert), g in d.groupby(["ct", "pert"], sort=False):
            r = g["posterior"].to_numpy(float)
            z = g["psm_z"].to_numpy(float)
            ok = np.isfinite(z)
            if ok.sum() > 5:
                rho[(ct, pert)] = float(stats.spearmanr(r[ok], z[ok]).correlation)
        P.loc[k, f"rho_r_z_{bb}"] = [rho.get(x, np.nan) for x in key]
    return P


def seed_table(P0, cells, per_seed_dir, signal_dir, posteriors_dir, s):
    """the penetrance table with this seed's run-dependent Replogle essential columns"""
    return seed_run_columns(seed_lr(P0, per_seed_dir, s), cells, signal_dir, posteriors_dir, s)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--penetrance", required=True,
                    help="per_pair_penetrance_weighting.csv "
                         "(analyses/penetrance/penetrance_table.py)")
    ap.add_argument("--per-seed-dir", required=True,
                    help="per_seed/ folder of analyses/rank_ratio/five_seeds.py "
                         "(seed<s>/per_pair_k562_EDND.csv)")
    ap.add_argument("--out", required=True, help="output folder (refused if it exists)")
    ap.add_argument("--bins-only", action="store_true",
                    help="only the binned medians (needs neither signal, posteriors nor "
                         "Mixscape cells)")
    ap.add_argument("--signal-dir", default=None,
                    help="folder with ours_k562_<nb|crps>_s<seed>.csv")
    ap.add_argument("--posteriors-dir", default=None,
                    help="folder with posterior_k562_<nb|crps>_s<seed>.csv.gz")
    ap.add_argument("--mixscape-cells", default=None,
                    help="cells_K562.csv.gz of baselines/mixscape/mixscape_penetrance.py "
                         "(Replogle essential)")
    ap.add_argument("--second-estimator-table", default=None,
                    help="optional per-pair table of the second own-target estimator")
    a = ap.parse_args()
    if not a.bins_only and not (a.signal_dir and a.posteriors_dir and a.mixscape_cells):
        sys.exit("FATAL: the full run needs --signal-dir, --posteriors-dir and --mixscape-cells "
                 "(or --bins-only)")
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    os.makedirs(a.out)
    P0 = pd.read_csv(a.penetrance)
    if a.bins_only:
        bins = []
        for s in SEEDS:
            P = seed_lr(P0, a.per_seed_dir, s)
            if s == 42:   # anchor: the recomputed LR columns == the penetrance table
                k = P0.dataset == "k562"
                anc = []
                for c in [f"{x}_{bb}" for bb in BB for x in ("LR10", "LR50", "LR100")]:
                    u, v = P0.loc[k, c].to_numpy(float), P.loc[k, c].to_numpy(float)
                    both = np.isfinite(u) & np.isfinite(v)
                    anc.append(dict(column=c, n=int(k.sum()),
                                    n_nan_mismatch=int((np.isfinite(u) != np.isfinite(v)).sum()),
                                    max_abs_diff=float(np.abs(u[both] - v[both]).max())))
                pd.DataFrame(anc).to_csv(
                    f"{a.out}/anchor_seed42_run_columns_vs_penetrance_table.csv", index=False)
            bins.append(knockdown_bins(P).assign(seed=s))
            print(f"[knockdown_bins] seed {s} done", flush=True)
        Bn = pd.concat(bins, ignore_index=True)
        Bn.to_csv(f"{a.out}/bins_by_seed.csv", index=False)
        print(Bn[Bn.tier == "ALL"].pivot_table(index="seed", columns="bin",
                                               values=["med_LR10_nb", "med_LR10_crps"],
                                               observed=True).round(3))
        return
    cells = pd.read_csv(a.mixscape_cells)
    cells = cells[cells.pert != "control"][["obs_name", "ct", "pert", "psm_z"]]
    O0 = pd.read_csv(a.second_estimator_table) if a.second_estimator_table else None
    res, bins, second, anc = [], [], [], []
    for s in SEEDS:
        P = seed_table(P0, cells, a.per_seed_dir, a.signal_dir, a.posteriors_dir, s)
        if s == 42:   # anchor: the recomputed run-dependent columns == the penetrance table
            k = P0.dataset == "k562"
            for c in [f"{x}_{bb}" for bb in BB for x in ("LR10", "LR50", "LR100", "kish",
                                                         "kish_ctrl", "rho_r_z")]:
                u, v = P0.loc[k, c].to_numpy(float), P.loc[k, c].to_numpy(float)
                both = np.isfinite(u) & np.isfinite(v)
                anc.append(dict(column=c, n=int(k.sum()),
                                n_nan_mismatch=int((np.isfinite(u) != np.isfinite(v)).sum()),
                                max_abs_diff=float(np.abs(u[both] - v[both]).max())))
        R, Bn = seed_analysis(P)
        res.append(R.assign(seed=s)); bins.append(Bn.assign(seed=s))
        if O0 is not None:
            O = O0.drop(columns=["NB_LR10", "CRPS_LR10"]).merge(
                P[P.dataset == "k562"][["ct", "pert", "LR10_nb", "LR10_crps"]].rename(
                    columns={"LR10_nb": "NB_LR10", "LR10_crps": "CRPS_LR10"}),
                on=["ct", "pert"], how="left")
            second.append(second_estimator(O).assign(seed=s))
        print(f"[knockdown_bins] seed {s} done", flush=True)
    R = pd.concat(res, ignore_index=True); Bn = pd.concat(bins, ignore_index=True)
    R.to_csv(f"{a.out}/partial_rho_by_seed.csv", index=False)
    Bn.to_csv(f"{a.out}/bins_by_seed.csv", index=False)
    if second:
        pd.concat(second, ignore_index=True).to_csv(f"{a.out}/second_estimator_by_seed.csv",
                                                    index=False)
    A = pd.DataFrame(anc)
    A.to_csv(f"{a.out}/anchor_seed42_run_columns_vs_penetrance_table.csv", index=False)
    # verdict per seed x backbone
    ver = []
    for s in SEEDS:
        for bb in BB:
            x = R[(R.seed == s) & (R.bb == bb) & (R.subset == "pos")]
            b = Bn[(Bn.seed == s) & (Bn.tier == "ALL")].set_index("bin")[f"med_LR10_{bb}"]
            nd = R[(R.seed == s) & (R.bb == bb) & (R.subset == "ND")]
            ver.append(dict(seed=s, backbone=bb, n_rows=len(x),
                            all_rho_negative=bool((x.rho < 0).all()),
                            all_ci_below_0=bool((x.hi < 0).all()), rho_min=x.rho.min(),
                            rho_max=x.rho.max(), hi_max=x.hi.max(),
                            bins_monotone_down=bool(np.all(np.diff(b.reindex(BLAB).to_numpy())
                                                           < 0)),
                            bin_le06=b.get("<=0.6"), bin_gt09=b.get(">0.9"),
                            ND_rho_min=nd.rho.min(), ND_rho_max=nd.rho.max(),
                            ND_any_ci_excludes_0=bool(((nd.lo > 0) | (nd.hi < 0)).any()),
                            stays_negative=bool((x.rho < 0).all() and (x.hi < 0).all())))
    Vd = pd.DataFrame(ver)
    Vd.to_csv(f"{a.out}/verdict_by_seed.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(A.to_string()); print(Vd.round(3).to_string())
    print(Bn[Bn.tier == "ALL"].pivot_table(index="seed", columns="bin",
                                           values=["med_LR10_nb", "med_LR10_crps"],
                                           observed=True).round(3))


if __name__ == "__main__":
    main()
