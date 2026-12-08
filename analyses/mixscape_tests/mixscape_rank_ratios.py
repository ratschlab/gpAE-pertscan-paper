#!/usr/bin/env python3
"""gpAE-Welch against the two Mixscape-based gene tests: DE evidence ratios, detection summary and
the composition shift (Extended Data Fig. 5b, 5c).

Inputs: the per-pair tables of baselines/mixscape/mixscape_gene_tests.py (Shi: its three
per-cell-type outputs, joined here) or, with --joined, the joined per_pair_mixscape.csv.gz from the
data deposit; the five-seed tables of analyses/rank_ratio/five_seeds.py
(per_seed/seed<s>/per_pair_<key>_<labels>.csv); the tier tables in labels/tables, whose column
intergenic marks the non-targeting arms (Shi: Safe_target*; Santinha: none); optionally the per-arm
tables of analyses/composition_shift and of baselines/mixscape/mixscape_composition_shift.py.

DE evidence ratios use the labels of Fig. 5a and Extended Data Fig. 5a (pertscan ED against ND;
Santinha: the 12 arrayed-validated pairs against the other 72) per dataset, partition and tier, at K
= 10, 50 and 100. The ratio and difference of gpAE-Welch to each Mixscape test get a seed x pair
bootstrap 95% CI (B = 2,000; no p-values). One default_rng(20261102) serves the run, so the dataset
order (shiD, santinha, frangiehD, k562) fixes the CIs. Checks A2 and A3 assert that the unweighted
Welch and Wilcoxon values of the Mixscape runs equal those of the rank-ratio and composition-shift
tables.

Outputs (--out, refused if it exists): rank_ratios_mixscape.csv, mixscape_detection.csv,
per_pair_mixscape.csv.gz, check_gene_tests_vs_rank_ratio.csv and meta.json; with the
composition-shift inputs also composition_shift_by_level.csv, composition_shift_ko_cells.csv and
check_composition_shift_rows.csv. All datasets but Santinha have the own-target expression redrawn.

Example (from the repository root):
    python -m analyses.mixscape_tests.mixscape_rank_ratios --out <out> \\
        --joined per_pair_mixscape.csv.gz --per-seed-dir per_seed --labels-dir labels/tables
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

SEEDS = [42, 1, 2, 3, 4]
KS = [10, 50, 100]
DS = {"shiD": "Shi", "santinha": "Santinha", "frangiehD": "Frangieh", "k562": "Replogle"}
PP = {"shiD": "per_pair_shiD_EDND.csv", "santinha": "per_pair_santinha_validated.csv",
      "frangiehD": "per_pair_frangiehD_EDND.csv", "k562": "per_pair_k562_EDND.csv"}
MS = {"MS_wtWelch": "Mixscape wt-Welch", "MS_filtWilcox": "Mixscape filt-Wilcox"}
BB = ["gpAE-NB", "gpAE-CRPS"]
B = 2000
# dataset keys of the command line (as in baselines/mixscape/) -> keys of the rank-ratio tables
KEYS = {"shi": "shiD", "santinha": "santinha", "frangieh": "frangiehD",
        "replogle_essential": "k562"}


def ratio_cols(v, pos):
    """DE evidence ratio per column of v (pairs x columns)"""
    return v[pos].mean(axis=0) / v[~pos].mean(axis=0)


# ------------------------------------------------------------------------------------- inputs
def load_final(ds, files):
    """per-pair table of the Mixscape gene tests of dataset ds: one per_pair.csv, or the
    per-cell-type outputs of a dataset run per cell type (Shi), joined"""
    if not files:
        return None
    if len(files) == 1:
        return pd.read_csv(files[0]).assign(dataset=ds)
    d = pd.concat([pd.read_csv(x) for x in files], ignore_index=True)
    assert d.ct.nunique() == len(files) and not d.duplicated(["ct", "pert"]).any()
    return d.assign(dataset=ds)


def from_joined(joined, ds):
    """the gene-test columns of dataset ds from a joined per-pair table of an earlier run (labels
    and gpAE-Welch columns are taken again from the rank-ratio tables)"""
    j = joined[joined.dataset == DS[ds]]
    if not len(j):
        return None
    return j.drop(columns=["dataset", "pos", "tier"]).reset_index(drop=True)


def merged(ds, fin, per_seed_dir):
    """per-pair table: stored labels + Welch / Wilcoxon + gpAE per seed, with the job's Mixscape
    columns; A2 check"""
    per = {s: pd.read_csv(os.path.join(per_seed_dir, f"seed{s}", PP[ds])) for s in SEEDS}
    base = per[42][["ct", "pert", "pos", "tier"]
                   + [f"{t}_top{K}" for t in ("Welch", "Wilcoxon") for K in KS]].copy()
    for s in SEEDS:
        assert per[s][["ct", "pert"]].equals(base[["ct", "pert"]])
        for bb in BB:
            for K in KS:
                c = f"{bb}_top{K}"
                if c in per[s]:
                    base[f"{c}_s{s}"] = per[s][c].values
    m = base.merge(fin, on=["ct", "pert"], how="left", suffixes=("", "_job"), validate="one_to_one")
    assert m.n_cells.notna().all(), f"{ds}: pairs without a job row"
    a2 = []
    for t in ("Welch", "Wilcoxon"):
        for K in KS:
            d = float((m[f"{t}_top{K}"] - m[f"{t}_top{K}_job"]).abs().max())
            a2.append(dict(dataset=DS[ds], test=t, K=K, n_pairs=len(m), max_abs_diff=d))
            assert d < 1e-9, (ds, t, K, d)
    m["pos"] = m.pos.astype(bool)
    return m, a2


def null_arms(ds, m, labels_dir):
    """non-targeting arms: Replogle essential / Frangieh `intergenic` in the tier tables, Shi's
    Safe_target arms (Santinha: none)"""
    f = {"k562": "replogle_essential/tiers.csv", "frangiehD": "frangieh/tiers.csv"}
    if ds in f:
        lab = pd.read_csv(os.path.join(labels_dir, f[ds]))
        key = dict(zip(zip(lab.ct.astype(str), lab.pert.astype(str)), lab.intergenic.astype(bool)))
        return np.array([key[(c, p)] for c, p in zip(m.ct.astype(str), m.pert.astype(str))])
    return m.pert.astype(str).str.startswith("Safe_target").to_numpy()


# ----------------------------------------------------------------------------- DE evidence ratios
def boot_index(m, rng):
    groups = []
    for ct in pd.unique(m.ct):
        ii = np.nonzero((m.ct == ct).to_numpy())[0]
        p = ii[m.pos.to_numpy()[ii]]
        n = ii[~m.pos.to_numpy()[ii]]
        groups.append((p, n))
    return [np.concatenate([rng.choice(a, len(a)) for p, n in groups for a in (p, n) if len(a)])
            for _ in range(B)]


def rank_ratios(ds, m, rng):
    rows = []
    scopes = [("pooled", np.ones(len(m), bool), None)]
    if m.ct.nunique() > 1:
        scopes += [(ct, (m.ct == ct).to_numpy(), None) for ct in pd.unique(m.ct)]
    if set(m.tier) >= {"ND", "WEAK", "MID", "STRONG"}:            # tier vs ND, as five_seeds.py
        scopes += [(f"{t} vs ND", m.tier.isin([t, "ND"]).to_numpy(), t)
                   for t in ("WEAK", "MID", "STRONG")]
    for scope, sel, tier in scopes:
        d = m[sel].reset_index(drop=True)
        if tier is not None:
            d["pos"] = (d.tier == tier).to_numpy()
        pos = d.pos.to_numpy()
        idx = boot_index(d, rng)
        for K in KS:
            ref = {t: d[f"{t}_top{K}"].to_numpy(float)
                   for t in ("Welch", "Wilcoxon", "MS_wtWelch", "MS_filtWilcox")}
            r = dict(dataset=DS[ds], scope=scope, K=K, n_pos=int(pos.sum()),
                     n_neg=int((~pos).sum()))
            for t, v in ref.items():
                r[t] = float(v[pos].mean() / v[~pos].mean())
            for bb in BB:
                seeds = [s for s in SEEDS if f"{bb}_top{K}_s{s}" in d]
                # pairs x seeds
                G = np.column_stack([d[f"{bb}_top{K}_s{s}"].to_numpy(float) for s in seeds])
                per_seed = ratio_cols(G, pos)
                r[f"{bb}_mean"] = float(per_seed.mean())
                r[f"{bb}_min"], r[f"{bb}_max"] = float(per_seed.min()), float(per_seed.max())
                r[f"{bb}_n_seeds"] = len(seeds)
                for t in MS:
                    r[f"{bb}-{t}"] = float(per_seed.mean() - r[t])
                    r[f"{bb}/{t}"] = float(per_seed.mean() / r[t])
                    r[f"{bb}-{t}_n_seeds_above"] = int((per_seed > r[t]).sum())
                # seed x pair bootstrap: (mean over drawn seeds of the gpAE ratio) - and /
                # (Mixscape ratio)
                bs = {t: np.empty(B) for t in MS}
                bf = {t: np.empty(B) for t in MS}
                for b, ii in enumerate(idx):
                    pb = pos[ii]
                    draw = rng.choice(len(seeds), len(seeds))
                    gb = ratio_cols(G[ii][:, draw], pb).mean()
                    for t in MS:
                        rb = ref[t][ii][pb].mean() / ref[t][ii][~pb].mean()
                        bs[t][b] = gb - rb
                        bf[t][b] = gb / rb
                for t in MS:
                    r[f"{bb}-{t}_ci_lo"] = float(np.percentile(bs[t], 2.5))
                    r[f"{bb}-{t}_ci_hi"] = float(np.percentile(bs[t], 97.5))
                    r[f"{bb}/{t}_ci_lo"] = float(np.percentile(bf[t], 2.5))
                    r[f"{bb}/{t}_ci_hi"] = float(np.percentile(bf[t], 97.5))
            rows.append(r)
    return rows


def detection(ds, m):
    rows = []
    for scope, g in [("pooled", m)] + ([(ct, g) for ct, g in m.groupby("ct", sort=False)]
                                       if m.ct.nunique() > 1 else []):
        labs = [("with effect", g[g.pos]), ("without effect", g[~g.pos])]
        if scope == "pooled" and set(m.tier) >= {"ND", "WEAK", "MID", "STRONG"}:
            labs += [(t, g[g.tier == t]) for t in ("WEAK", "MID", "STRONG")]
        if scope == "pooled" and g.null_arm.any():
            labs += [("null arms (non-targeting / safe-targeting)", g[g.null_arm])]
        for lab, gg in labs:
            hit = gg[gg.n_ko > 0]
            # what the KO filter adds, per pair
            boost = np.log(hit.MS_filtWilcox_top10 / hit.Wilcoxon_top10)
            boost_w = np.log(hit.MS_wtWelch_top10 / hit.Welch_top10)
            rows.append(dict(dataset=DS[ds], scope=scope, labels=lab, n_pairs=len(gg),
                             mixscape_any_KO=len(hit), share_any_KO=float((gg.n_ko > 0).mean()),
                             abstained=int(gg.abstained.sum()),
                             median_frac_ko_detected=(float(hit.frac_ko.median()) if len(hit)
                                                      else np.nan),
                             median_ln_filtWilcox_over_Wilcoxon_top10_detected=(
                                 float(boost.median()) if len(hit) else np.nan),
                             median_ln_wtWelch_over_Welch_top10_detected=(
                                 float(boost_w.median()) if len(hit) else np.nan)))
    return rows


# -------------------------------------------------------------------------- composition shift
def composition_shift(ms_dir, cs_tests):
    d = ms_dir
    mine = pd.read_csv(os.path.join(d, "per_arm_tests.tsv"), sep="\t", keep_default_na=False,
                       na_values=[""])
    ref = pd.read_csv(cs_tests, sep="\t", keep_default_na=False, na_values=[""])
    a3 = []
    for t in ("unweighted_s0", "wilcoxon"):
        a = mine[mine.test == t].set_index("arm")
        b = ref[ref.test == t].set_index("arm").loc[a.index]
        for c in ("n_called", "tp", "other_called", "ap", "n_pos_eff", "n_ctrl_eff"):
            x, y = a[c].astype(float), b[c].astype(float)
            same = bool(((x == y) | (x.isna() & y.isna())).all())
            a3.append(dict(test=t, column=c, n_arms=len(a), identical=same))
            assert same, (t, c)
    allt = pd.concat([ref[ref.test.isin(["matched", "unweighted_s0", "welch_ebayes", "wilcoxon"])],
                      mine[mine.test.isin(["ms_filtwilcox", "ms_wtwelch"])]], ignore_index=True)
    allt["share"] = 100 * allt.f_inter
    rows = []
    for (test, kind, f), g in allt.groupby(["test", "kind", "f_inter"]):
        val = g.n_called if kind == "null" else g.ap
        r = dict(test=test, kind=kind, f_inter=f, share=100 * f, tv=g.tv.iloc[0],
                 tv_signed=g.tv_signed.iloc[0],
                 n=len(g), mean=float(val.mean()), min=float(val.min()), max=float(val.max()),
                 outcome=("genes called (no-effect arms)" if kind == "null"
                          else "planted-gene AP (positive arms)"))
        if kind == "prog":
            r.update(tpr_mean=float(g.tpr.mean()), other_called_mean=float(g.other_called.mean()))
        rows.append(r)
    summ = pd.DataFrame(rows)
    kind = {"null": "no_effect", "prog": "positive"}       # "null" would read back as NaN in pandas
    summ["kind"] = summ.kind.map(kind)
    ms = pd.read_csv(os.path.join(d, "per_arm_mixscape.tsv"), sep="\t", keep_default_na=False,
                     na_values=[""])
    ko = ms.groupby(["kind", "f_inter_target"]).agg(
        n=("arm", "size"), ko_mean=("n_ko", "mean"), ko_min=("n_ko", "min"), ko_max=("n_ko", "max"),
        n_penetrant=("n_penetrant", "mean"), precision_mean=("ko_precision", "mean"),
        recall_mean=("ko_recall", "mean"), share_inter_arm=("share_arm_Interneurons", "mean"),
        share_inter_ko=("share_ko_Interneurons", "mean"), tv=("tv", "first")).reset_index()
    ko["share"] = 100 * ko.f_inter_target
    ko["kind"] = ko.kind.map(kind)
    return summ, ko, pd.DataFrame(a3)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="output folder (refused if it exists)")
    ap.add_argument("--gene-tests", nargs="+", action="append", default=[],
                    metavar=("KEY", "PER_PAIR_CSV"),
                    help="dataset key (shi, santinha, frangieh, replogle_essential) and its "
                         "per_pair.csv of mixscape_gene_tests.py (Shi: the three per-cell-type "
                         "files); repeatable")
    ap.add_argument("--joined", default=None,
                    help="per_pair_mixscape.csv.gz of an earlier run, instead of "
                         "--gene-tests")
    ap.add_argument("--per-seed-dir", required=True,
                    help="per_seed/ folder of analyses/rank_ratio/five_seeds.py "
                         "(seed<s>/per_pair_*.csv)")
    ap.add_argument("--labels-dir", default="labels/tables",
                    help="labels/tables of this repository")
    ap.add_argument("--composition-shift-tests", default=None,
                    help="per_arm_tests.tsv of the composition-shift scoring "
                         "(analyses/composition_shift)")
    ap.add_argument("--composition-shift-mixscape", default=None,
                    help="output folder of baselines/mixscape/mixscape_composition_shift.py")
    a = ap.parse_args()
    if bool(a.gene_tests) == bool(a.joined):
        sys.exit("FATAL: give either --gene-tests or --joined")
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    OUT = a.out
    os.makedirs(OUT)
    files = {}
    for spec in a.gene_tests:
        if spec[0] not in KEYS or len(spec) < 2:
            sys.exit(f"FATAL: --gene-tests {' '.join(spec)}: give one of {sorted(KEYS)} and its "
                     "per_pair.csv files")
        files[KEYS[spec[0]]] = spec[1:]
    joined = pd.read_csv(a.joined) if a.joined else None
    meta = dict(B=B, rng_seed=20261102, seeds=SEEDS, per_seed_dir=a.per_seed_dir,
                mixscape_tables=a.joined or {k: v for k, v in files.items()},
                composition_shift_tests=a.composition_shift_tests,
                checks={})
    rng = np.random.default_rng(20261102)
    rr, a2, det, pp_all = [], [], [], []
    for ds in DS:
        fin = from_joined(joined, ds) if joined is not None else load_final(ds, files.get(ds))
        if fin is None:
            print(f"[skip] {ds}: no gene-test table")
            continue
        m, a_ = merged(ds, fin, a.per_seed_dir)
        m["null_arm"] = null_arms(ds, m, a.labels_dir)
        a2 += a_
        rr += rank_ratios(ds, m, rng)
        det += detection(ds, m)
        keep = ["ct", "pert", "pos", "tier", "n_cells", "n_ko", "frac_ko", "abstained", "fw_cells",
                "fw_n"] + \
               [f"{t}_top{K}" for t in ("Welch", "Wilcoxon", "MS_wtWelch", "MS_filtWilcox")
                for K in KS]
        pp_all.append(m[keep].assign(dataset=DS[ds]))
    pd.DataFrame(a2).to_csv(os.path.join(OUT, "check_gene_tests_vs_rank_ratio.csv"), index=False)
    pd.DataFrame(rr).to_csv(os.path.join(OUT, "rank_ratios_mixscape.csv"), index=False)
    pd.DataFrame(det).to_csv(os.path.join(OUT, "mixscape_detection.csv"), index=False)
    pd.concat(pp_all).to_csv(os.path.join(OUT, "per_pair_mixscape.csv.gz"), index=False)
    meta["checks"]["A2_max_abs_diff"] = float(pd.DataFrame(a2).max_abs_diff.max())
    if a.composition_shift_tests and a.composition_shift_mixscape:
        summ, ko, a3 = composition_shift(a.composition_shift_mixscape, a.composition_shift_tests)
        summ.to_csv(os.path.join(OUT, "composition_shift_by_level.csv"), index=False)
        ko.to_csv(os.path.join(OUT, "composition_shift_ko_cells.csv"), index=False)
        a3.to_csv(os.path.join(OUT, "check_composition_shift_rows.csv"), index=False)
        meta["checks"]["A3_identical"] = bool(a3.identical.all())
    else:
        print("[skip] composition shift: give --composition-shift-tests and "
              "--composition-shift-mixscape")
    meta["datasets"] = sorted({r["dataset"] for r in rr})
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    r = pd.DataFrame(rr)
    show = r[r.scope == "pooled"][["dataset", "K", "Welch", "Wilcoxon", "MS_wtWelch",
                                   "MS_filtWilcox", "gpAE-NB_mean", "gpAE-NB-MS_filtWilcox",
                                   "gpAE-NB-MS_filtWilcox_ci_lo", "gpAE-NB-MS_filtWilcox_ci_hi"]]
    print(show.round(3).to_string(index=False))
    print(f"[mixscape_rank_ratios] wrote {OUT}")


if __name__ == "__main__":
    main()
