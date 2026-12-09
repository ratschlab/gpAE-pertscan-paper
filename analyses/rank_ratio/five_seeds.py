#!/usr/bin/env python3
"""DE evidence ratio of gpAE-Welch at five training seeds, against Welch and Wilcoxon (Fig. 5a,
Extended Data Fig. 5a).

Step 1 runs rank_ratios.py per training seed (42, 1, 2, 3, 4; B = 2,000; numpy
default_rng(20261030) for each seed) with gpAE-Welch from ours_<key>_<nb|crps>_s<seed>.csv
(top_k_signal.py) in the --signal-dir folders; Welch, Wilcoxon (--baseline-signal-dir) and the
labels (--labels-dir) do not depend on the seed, and every seed gets the same pair resamples. A
backbone without signal for a seed is left out of that seed's tables. Output: <out>/per_seed/.

Step 2 summarises over the seeds, per dataset x labels x scope x K x metric x backbone, gpAE-Welch
minus Welch (the weighting part), gpAE-Welch minus Wilcoxon and gpAE-Welch itself: mean, s.d.,
range, sign counts and a seed x pair bootstrap 95% CI of the five-seed mean (pairs resampled as in
step 1, seeds with replacement; B = 2,000, one default_rng(20261031)); tiers against ND likewise;
and per tier the median and the share of positive per-pair log ratios
LR_K = ln(gpAE-Welch S_K / Welch S_K), K = 10 and 50. Output: <out>/five_seed_rank_ratios.csv,
five_seed_log_ratios_by_tier.csv and meta.json. With --per-seed-dir, step 2 runs alone from the
per-pair tables of an earlier step 1 (per_seed/seed<s>/per_pair_<key>_<labels>.csv; deposited).

CIs are computed only for the K values of --ks-ci, and a skipped K skips its draws, so runs with
different --ks-ci give different CIs for a shared K. The deposit holds a run with --ks-ci 10 50
(five_seed_rank_ratios.csv) and one with --ks-ci 100 (five_seed_rank_ratios_k100_ci.csv).

Examples (from the repository root; --out is refused if it exists), both steps and step 2 alone:
    python -m analyses.rank_ratio.five_seeds --out rank_ratio_five_seeds \\
        --signal-dir signal --baseline-signal-dir signal --labels-dir labels/tables
    python -m analyses.rank_ratio.five_seeds --out rank_ratio_five_seeds_k100 \\
        --per-seed-dir rank_ratio_five_seeds/per_seed --ks-ci 100
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analyses.rank_ratio import rank_ratios

SEEDS = [42, 1, 2, 3, 4]
DATASETS = ["shiD", "santinha", "frangiehD", "k562"]
BB = {"nb": "gpAE-NB", "crps": "gpAE-CRPS"}
KS = [10, 50, 100]
KS_CI = [10, 50]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def sig_file(ds, bb, s, signal_dirs=()):
    for d in signal_dirs:
        f = os.path.join(d, f"ours_{ds}_{bb}_s{s}.csv")
        if os.path.exists(f):
            return os.path.abspath(f)
    return None


# ------------------------------------------------------------------------------------- step 1
def run_seed(rra, s, out, B, signal_dirs=()):
    """rank_ratios.py's main() flow for one seed; returns (rows, wins, tiers) DataFrames and the
    availability map"""
    os.makedirs(out)
    rra.OUTDIR = out
    rng = np.random.default_rng(20261030)
    integ = dict(boot=B, seed=20261030)
    rows, wins, tiers, avail = [], [], [], {}
    OURS0, METHODS0 = list(rra.OURS), list(rra.METHODS)
    for ds in DATASETS:
        files = {BB[bb]: sig_file(ds, bb, s, signal_dirs) for bb in BB}
        avail[ds] = {m: f for m, f in files.items()}
        have = [m for m in OURS0 if files[m] is not None]
        if not have:
            sys.exit(f"FATAL: no gpAE signal for {ds} seed {s}")
        try:
            rra.OURS = have
            rra.METHODS = have + list(rra.BASES)
            r, w, t, sig = rra.run_dataset(ds, B, rng, integ,
                                           ours_files={m: files[m] for m in have})
            rra.gene_universe(sig, ds, integ)
        finally:
            rra.OURS, rra.METHODS = list(OURS0), list(METHODS0)
        rows += r; wins += w; tiers += t
        # the second seed-42 copy (Replogle essential, Frangieh) keeps the random stream
        if ds in ("k562", "frangiehD") and os.path.exists(f"{rra.SIG}/h200_{ds}_nb.csv"):
            r2, w2, _, _ = rra.run_dataset(ds, B, rng, integ, tag="_h200",
                                           ours_files={"gpAE-NB": f"h200_{ds}_nb.csv",
                                                       "gpAE-CRPS": f"h200_{ds}_crps.csv"})
            rows += r2; wins += w2
    R, W, T = pd.DataFrame(rows), pd.DataFrame(wins), pd.DataFrame(tiers)
    R.to_csv(f"{out}/rankratio_all_metrics.csv", index=False)
    W.to_csv(f"{out}/wins_vs_best_baseline.csv", index=False)
    T.to_csv(f"{out}/tiers_vs_ND.csv", index=False)
    with open(f"{out}/integrity.json", "w") as fh:
        json.dump(dict(integ, inputs={ds: {m: (f, md5(f) if f else None)
                                            for m, f in v.items()} for ds, v in avail.items()}),
                  fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    return R, W, T, avail


def anchor(out42, ref_dir, outdir):
    """seed-42 outputs vs the tables of an earlier seed-42 run of rank_ratios.py (ref_dir): every
    shared file must be identical"""
    pk = ref_dir
    rows = []
    for f in sorted(os.listdir(out42)):
        if not f.endswith(".csv"):
            continue
        a = pd.read_csv(os.path.join(pk, f)) if os.path.exists(os.path.join(pk, f)) else None
        b = pd.read_csv(os.path.join(out42, f))
        if a is None:
            rows.append(dict(file=f, in_reference=False))
            continue
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        maxd, neq = 0.0, 0
        if same_shape:
            for c in a.columns:
                if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                    d = (a[c].astype(float) - b[c].astype(float)).abs()
                    d = d[~(a[c].isna() & b[c].isna())]
                    maxd = max(maxd, float(d.max()) if len(d) else 0.0)
                    neq += int(((a[c].isna()) != (b[c].isna())).sum())
                else:
                    neq += int((a[c].astype(str) != b[c].astype(str)).sum())
        rows.append(dict(file=f, in_reference=True, same_shape_and_columns=same_shape, rows=len(b),
                         max_abs_numeric_diff=maxd, n_nonnumeric_or_nan_mismatch=neq,
                         byte_identical=md5(os.path.join(pk, f)) == md5(os.path.join(out42, f)),
                         exact=bool(same_shape and maxd == 0.0 and neq == 0)))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(outdir, "anchor_seed42.csv"), index=False)
    return A


# ------------------------------------------------------------------------------------- step 2
def m_ratio(s, y):
    neg = s[~y].mean()
    return s[y].mean() / neg if neg > 0 else np.nan


def m_auroc(s, y):
    r = rankdata(s)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def m_ap(s, y):
    o = np.argsort(-s, kind="mergesort")
    ss, yy = s[o], y[o]
    last = np.r_[np.nonzero(np.diff(ss))[0], len(ss) - 1]
    tp = np.cumsum(yy)[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / yy.sum()]) * (tp / (last + 1))))


MF = {"ratio": m_ratio, "auroc": m_auroc, "ap": m_ap}


def strat_groups(y, strata):
    g = []
    for st in pd.unique(strata):
        ii = np.nonzero(strata == st)[0]
        g.append((ii[y[ii]], ii[~y[ii]]))
    return g


def boot_seed_pair(scores, base, y, strata, metrics, seeds_avail, B, rng):
    """scores: {bb: {seed: array}}, base: {"Welch": array, "Wilcoxon": array}; returns
    {key: array of B statistics} with key = (bb, ref, metric), ref in {Welch, Wilcoxon}: the mean
    over the drawn seeds of metric(gpAE_s) minus metric(ref)."""
    groups = strat_groups(y, strata)
    out = {(bb, ref, mt): np.empty(B) for bb in scores for ref in base for mt in metrics}
    for b in range(B):
        idx = np.concatenate([rng.choice(a, len(a)) for p, n in groups for a in (p, n) if len(a)])
        yb = y[idx]
        bv = {(ref, mt): MF[mt](arr[idx], yb) for ref, arr in base.items() for mt in metrics}
        for bb, per in scores.items():
            sd = seeds_avail[bb]
            draw = rng.choice(len(sd), len(sd))
            cache = {}
            for j in draw:
                s = sd[j]
                if s not in cache:
                    cache[s] = {mt: MF[mt](per[s][idx], yb) for mt in metrics}
            for ref in base:
                for mt in metrics:
                    out[(bb, ref, mt)][b] = (np.mean([cache[sd[j]][mt] for j in draw])
                                             - bv[(ref, mt)])
    return out


def aggregate(per_seed_pp, outdir, B, seeds_by_bb):
    """per_seed_pp: {(ds, labset): {seed: per-pair DataFrame}} -> five-seed tables"""
    rng = np.random.default_rng(20261031)
    rows, lrrows = [], []
    t0 = time.time()
    for (ds, labset), d in per_seed_pp.items():
        s0 = next(iter(d.values()))
        lab = s0[["ct", "pert", "pos", "tier"]].copy()
        for s, pp in d.items():   # same pairs / order in every seed
            assert pp[["ct", "pert"]].equals(lab[["ct", "pert"]]), (ds, labset, s)
            for K in KS:
                for ref in ("Welch", "Wilcoxon"):
                    assert np.array_equal(pp[f"{ref}_top{K}"].to_numpy(),
                                          s0[f"{ref}_top{K}"].to_numpy())
        y_all = lab.pos.to_numpy()
        strata_all = lab.ct.to_numpy()
        cts = list(dict.fromkeys(lab.ct))
        subsets = []
        if len(cts) > 1:
            subsets.append(("all", "pooled", np.ones(len(lab), bool), y_all))
        for ct in cts:
            subsets.append((ct, "pooled" if len(cts) == 1 else "cell type",
                            (lab.ct == ct).to_numpy(), y_all))
        if set(lab.tier) >= {"ND", "WEAK", "MID", "STRONG"}:
            for tier in ("WEAK", "MID", "STRONG"):
                sel = lab.tier.isin([tier, "ND"]).to_numpy()
                subsets.append((f"{tier} vs ND", "tier", sel, (lab.tier == tier).to_numpy()))
        for scope, kind, sel, yv in subsets:
            y = yv[sel]
            strata = strata_all[sel]
            metrics = ["ratio", "auroc", "ap"] if kind != "cell type" else ["ratio"]
            for K in KS:
                scores = {}
                for bb in BB.values():
                    per = {s: d[s][f"{bb}_top{K}"].to_numpy(float)[sel] for s in d
                           if f"{bb}_top{K}" in d[s]}
                    if per:
                        scores[bb] = per
                base = {ref: s0[f"{ref}_top{K}"].to_numpy(float)[sel]
                        for ref in ("Welch", "Wilcoxon")}
                bt = (boot_seed_pair(scores, base, y, strata, metrics,
                                     {bb: sorted(scores[bb]) for bb in scores}, B, rng)
                      if K in KS_CI else None)
                for mt in metrics:
                    bval = {ref: MF[mt](arr, y) for ref, arr in base.items()}
                    for bb, per in scores.items():
                        vals = {s: MF[mt](per[s], y) for s in per}
                        for ref in ("Welch", "Wilcoxon"):
                            dif = {s: vals[s] - bval[ref] for s in vals}
                            arr = np.array([dif[s] for s in SEEDS if s in dif])
                            r = dict(dataset=ds, labels=labset, scope=scope, scope_kind=kind, K=K,
                                     metric=mt, backbone=bb, ref=ref,
                                     quantity=("weighting part (gpAE - Welch)" if ref == "Welch"
                                               else "gpAE - Wilcoxon"),
                                     n_pos=int(y.sum()), n_neg=int((~y).sum()), n_seeds=len(arr),
                                     seeds=",".join(str(s) for s in SEEDS if s in dif),
                                     ref_value=bval[ref],
                                     gpae_mean=float(np.mean([vals[s] for s in dif])),
                                     mean=float(arr.mean()),
                                     sd=float(arr.std(ddof=1)) if len(arr) > 1 else np.nan,
                                     min=float(arr.min()), max=float(arr.max()),
                                     n_neg_seeds=int((arr < 0).sum()),
                                     n_pos_seeds=int((arr > 0).sum()),
                                     **{f"seed{s}": dif.get(s, np.nan) for s in SEEDS})
                            if bt is not None:
                                bb_ = bt[(bb, ref, mt)]
                                r.update(ci_lo=float(np.nanpercentile(bb_, 2.5)),
                                         ci_hi=float(np.nanpercentile(bb_, 97.5)))
                            rows.append(r)
                    # the seed-independent test part, once
                    rows.append(dict(dataset=ds, labels=labset, scope=scope, scope_kind=kind, K=K,
                                     metric=mt, backbone="-", ref="Wilcoxon",
                                     quantity="test part (Welch - Wilcoxon)",
                                     n_pos=int(y.sum()), n_neg=int((~y).sum()), n_seeds=0,
                                     ref_value=bval["Wilcoxon"],
                                     mean=bval["Welch"] - bval["Wilcoxon"]))
            print(f"  [{time.time() - t0:6.0f}s] {ds} {labset} {scope}", flush=True)
        # per-pair log ratios by tier, K 10 / 50
        tiers = [t for t in ("ND", "WEAK", "MID", "STRONG") if t in set(lab.tier)] or ["ND", "ED"]
        if ds == "santinha":
            tiers = ["ND", "ED"]
        for K in (10, 50):
            for bb in BB.values():
                per = {s: np.log(d[s][f"{bb}_top{K}"].to_numpy(float)
                                 / d[s][f"Welch_top{K}"].to_numpy(float))
                       for s in d if f"{bb}_top{K}" in d[s]}
                sd = sorted(per)
                for t in tiers + ["ALLPOS"]:
                    sel = (lab.pos if t == "ALLPOS" else lab.tier == t).to_numpy()
                    n = int(sel.sum())
                    med = {s: float(np.median(per[s][sel])) for s in sd}
                    shr = {s: float((per[s][sel] > 0).mean()) for s in sd}
                    ii = np.nonzero(sel)[0]
                    bm, bsh = np.empty(B), np.empty(B)
                    for b in range(B):
                        jj = rng.choice(ii, len(ii))
                        dr = rng.choice(len(sd), len(sd))
                        bm[b] = np.mean([np.median(per[sd[j]][jj]) for j in dr])
                        bsh[b] = np.mean([(per[sd[j]][jj] > 0).mean() for j in dr])
                    am, ash = np.array([med[s] for s in sd]), np.array([shr[s] for s in sd])
                    lrrows.append(dict(dataset=ds, labels=labset, backbone=bb, K=K, tier=t,
                                       n_pairs=n, n_seeds=len(sd),
                                       median_LR_mean=am.mean(),
                                       median_LR_sd=am.std(ddof=1) if len(am) > 1 else np.nan,
                                       median_LR_ci_lo=np.percentile(bm, 2.5),
                                       median_LR_ci_hi=np.percentile(bm, 97.5),
                                       share_gain_mean=ash.mean(),
                                       share_gain_sd=ash.std(ddof=1) if len(ash) > 1 else np.nan,
                                       share_gain_ci_lo=np.percentile(bsh, 2.5),
                                       share_gain_ci_hi=np.percentile(bsh, 97.5),
                                       **{f"median_LR_seed{s}": med.get(s, np.nan) for s in SEEDS},
                                       **{f"share_gain_seed{s}": shr.get(s,
                                                                         np.nan) for s in SEEDS}))
    R = pd.DataFrame(rows)
    R.to_csv(f"{outdir}/five_seed_rank_ratios.csv", index=False)
    L = pd.DataFrame(lrrows)
    L.to_csv(f"{outdir}/five_seed_log_ratios_by_tier.csv", index=False)
    return R, L


def read_per_seed(rra, per_seed_dir):
    """{(ds, labset): {seed: per-pair DataFrame}} from per_seed/seed<s>/per_pair_<key>_<labels>.csv,
    in the order step 1 fills it (seed outer; datasets and label sets inner), which fixes the
    random stream of step 2"""
    per_seed_pp = {}
    for s in SEEDS:
        for ds in DATASETS:
            for labset, _, _ in rra.LABELS[ds]:
                f = os.path.join(per_seed_dir, f"seed{s}",
                                 f"per_pair_{ds}_{labset.replace('/', '')}.csv")
                per_seed_pp.setdefault((ds, labset), {})[s] = pd.read_csv(f)
    return per_seed_pp


def main():
    global KS_CI
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder (refused if it exists)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--ks-ci", type=int, nargs="+", default=[10, 50],
                    help="K values with a bootstrap CI (paper: 10 50; a second run with 100)")
    ap.add_argument("--signal-dir", action="append", default=[],
                    help="folder with ours_<key>_<nb|crps>_s<seed>.csv (repeatable; step 1)")
    ap.add_argument("--baseline-signal-dir", default=None,
                    help="folder with base_<key>.csv and the optional h200_<key>_*.csv (step 1)")
    ap.add_argument("--labels-dir", default="labels/tables",
                    help="labels/tables of this repository (step 1)")
    ap.add_argument("--santinha-ed-nd", default=None,
                    help="Santinha pertscan ED/ND table (step 1; default: derived from "
                         "--labels-dir)")
    ap.add_argument("--per-seed-dir", default=None,
                    help="per_seed/ folder of an earlier step 1: run step 2 only")
    ap.add_argument("--anchor-dir", default=None,
                    help="tables of an earlier seed-42 run of rank_ratios.py; seed 42 must "
                         "equal them (step 1)")
    a = ap.parse_args()
    KS_CI = list(a.ks_ci)
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    os.makedirs(a.out)
    rra = rank_ratios
    meta = dict(boot=a.boot, ks_ci=KS_CI, started=time.strftime("%F %T"))
    per_seed_pp = {}
    avail_all = {}
    if a.per_seed_dir:
        meta["per_seed_dir"] = a.per_seed_dir
        per_seed_pp = read_per_seed(rra, a.per_seed_dir)
        for (ds, labset), d in per_seed_pp.items():
            for s, pp in d.items():
                avail_all.setdefault(s, {})[ds] = {m: f"{m}_top10" in pp for m in BB.values()}
    else:
        if not a.signal_dir or not a.baseline_signal_dir:
            sys.exit("FATAL: step 1 needs --signal-dir and --baseline-signal-dir "
                     "(or give --per-seed-dir)")
        rra.SIG = a.baseline_signal_dir
        rra.setup_labels(a.labels_dir, a.santinha_ed_nd, a.out)
        meta["signal_dirs"] = a.signal_dir
        print(f"[five_seeds] baseline signal {rra.SIG}; labels {rra.LAB}", flush=True)
        for s in SEEDS:
            t0 = time.time()
            R, W, T, avail = run_seed(rra, s, os.path.join(a.out, "per_seed", f"seed{s}"), a.boot,
                                      tuple(a.signal_dir))
            avail_all[s] = {ds: {m: (f is not None) for m, f in v.items()}
                            for ds, v in avail.items()}
            print(f"[five_seeds] seed {s}: {len(R)} metric rows, {len(W)} win rows in "
                  f"{time.time() - t0:.0f}s", flush=True)
        per_seed_pp = read_per_seed(rra, os.path.join(a.out, "per_seed"))
        if a.anchor_dir:
            A = anchor(os.path.join(a.out, "per_seed", "seed42"), a.anchor_dir, a.out)
            meta["anchor_all_exact"] = bool(A[A.in_reference].exact.all())
            print(A.to_string(), flush=True)
            if not meta["anchor_all_exact"]:
                with open(f"{a.out}/meta.json", "w") as fh:
                    json.dump(dict(meta, available=avail_all), fh, indent=1, default=str)
                sys.exit("FATAL: seed-42 anchor is NOT exact -- stop and find out why "
                         "(tables written so far are kept)")
    meta["available"] = avail_all
    seeds_by_bb = {}
    Rr, L = aggregate(per_seed_pp, a.out, a.boot, seeds_by_bb)
    meta["finished"] = time.strftime("%F %T")
    with open(f"{a.out}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    x = Rr[(Rr.K == 10) & (Rr.metric == "ratio") & (Rr.scope_kind == "pooled")]
    print(x[["dataset", "labels", "scope", "backbone", "quantity", "n_seeds", "mean", "sd", "ci_lo",
             "ci_hi", "n_neg_seeds", "n_pos_seeds"]
            + [f"seed{s}" for s in SEEDS]].round(3).to_string())


if __name__ == "__main__":
    main()
