#!/usr/bin/env python
"""DE evidence ratio of gpAE-Welch, Welch and Wilcoxon for one training seed, four datasets.

For each dataset, cell type (Frangieh: condition) and K in {10, 50, 100} (Methods):
    DE evidence ratio = mean over positive pairs of S_K / mean over negative pairs of S_K
    S_K        = mean of -log10(max(p, 1e-300)) over the K smallest gene p-values of the pair
for gpAE-NB and gpAE-CRPS (gpAE-Welch, the pseudo-posterior-weighted Welch test of one run per
backbone) and the unweighted Welch and Wilcoxon tests of labels/deg_counts/gene_tests.py, from the
rows of top_k_signal.py, on the labelled pairs (a pair that lacks a method is dropped with a
warning). The script also computes AUROC and average precision and a stratified pair bootstrap
(positives and negatives resampled within each cell type, the same resample for every method;
B = 2,000, one numpy default_rng(20261030)).

Labels (labels/tables; ED = pertscan detected effect, ND = not detected): ED/ND tiers.csv of Shi,
Frangieh and Replogle essential (keys shiD, frangiehD, k562: own-target expression redrawn), whose
tiers WEAK, MID and STRONG are also compared with ND; Santinha's 12 arrayed-validated pairs of 84
and its pertscan ED/ND (--santinha-ed-nd, else derived from labels/tables/santinha into --out).

Signal files in --signal-dir (top_k_signal.py): ours_<key>_{nb,crps}.csv and base_<key>.csv.
Optional h200_<key>_{nb,crps}.csv (Frangieh, Replogle essential: their seed-42 runs trained a
second time) are scored as rows tagged _h200; they draw from the same random stream, so the CIs of
later rows depend on whether they are present (the paper's per-seed tables include them).
Outputs (--out, refused if it exists): rankratio_all_metrics.csv, wins_vs_best_baseline.csv,
tiers_vs_ND.csv, per_pair_<key>[_h200]_<labels>.csv and integrity.json.

Example (from the repository root):
    python -m analyses.rank_ratio.rank_ratios --signal-dir signal --labels-dir labels/tables \\
        --out rank_ratio_seed42
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SIG = None      # folder of the signal files (top_k_signal.py); set by main() or by the caller
LAB = None      # {label-file key: path}; set by main() or by the caller (label_paths())

KS = [10, 50, 100]
OURS = ["gpAE-NB", "gpAE-CRPS"]
BASES = ["Welch", "Wilcoxon"]
METHODS = OURS + BASES
METRICS = ["ratio", "auroc", "ap"]

CT_ORDER = {
    "shiD": ["005 L4-5 IT CTX Glut", "052 Pvalb Gaba", "151 TH Prkcd Grin2c Glut"],
    "santinha": ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"],
    "frangiehD": ["untreated", "IFNg", "coculture"],
    "k562": ["K562"],
}
# (label-set name, label-file key, role). The first entry of each dataset is the headline.
LABELS = {
    "shiD": [("ED/ND", "shi/tiers.csv", "primary")],
    "santinha": [("validated", "santinha/validated_pairs.csv", "primary"),
                 ("ED/ND", "santinha/pertscan_ed_nd.csv", "secondary")],
    "frangiehD": [("ED/ND", "frangieh/tiers.csv", "primary")],
    "k562": [("ED/ND", "replogle_essential/tiers.csv", "primary")],
}
EXPECT = {("shiD", "ED/ND"): (372, 5293), ("santinha", "validated"): (12, 84),
          ("santinha", "ED/ND"): (8, 84), ("frangiehD", "ED/ND"): (102, 630),
          ("k562", "ED/ND"): (1197, 1605)}


# -------------------------------------------------------- metrics (tie-aware, = sklearn on ties)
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
    prec = tp / (last + 1)
    rec = tp / yy.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


MFUN = {"ratio": m_ratio, "auroc": m_auroc, "ap": m_ap}
OUTDIR = None   # set by main()


# ---------------------------------------------------------------- inputs
def santinha_pertscan_labels(labels_dir):
    """Santinha's pertscan ED/ND labels on the 84 pairs: validated_pairs.csv (rows and order) with
    ed = 1 where pertscan's q (qval_l2_sam) < 0.05."""
    v = pd.read_csv(os.path.join(labels_dir, "santinha", "validated_pairs.csv"))
    sig = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(
        glob.glob(os.path.join(labels_dir, "santinha", "significance", "pval_df_*.tsv")))],
        ignore_index=True)
    q = dict(zip(zip(sig.cell_type, sig.perturbation), sig.qval_l2_sam))
    out = v[["cell_type", "perturbation"]].copy()
    out["ed"] = [int(q[(c, p)] < 0.05) for c, p in zip(out.cell_type, out.perturbation)]
    return out


def label_paths(labels_dir, santinha_ed_nd):
    """{label-file key: path} of the label sets of LABELS."""
    paths = {k: os.path.join(labels_dir, k) for v in LABELS.values() for _, k, _ in v}
    paths["santinha/pertscan_ed_nd.csv"] = santinha_ed_nd
    return paths


def load_labels(fname):
    d = pd.read_csv(LAB[fname])
    if "cell_type" in d.columns:   # Santinha label files
        d = d.rename(columns={"cell_type": "ct", "perturbation": "pert"})
    d["pos"] = d["ed"].astype(bool)
    if "tier" not in d.columns:
        d["tier"] = np.where(d.pos, "ED", "ND")
    return d[["ct", "pert", "pos", "tier"]].copy()


def load_signal(files):
    parts = []
    for f in files:
        p = os.path.join(SIG, f)
        if not os.path.exists(p):
            sys.exit(f"FATAL: missing signal file {p}")
        parts.append(pd.read_csv(p))
    return pd.concat(parts, ignore_index=True)


def wide(sig, methods):
    """(ct, pert) x (method, K) table of nlp_mean_topK."""
    s = sig[sig.method.isin(methods)]
    dup = s.duplicated(["method", "ct", "pert"]).sum()
    if dup:
        sys.exit(f"FATAL: {dup} duplicated (method, ct, pert) rows")
    out = {}
    for m in methods:
        sm = s[s.method == m].set_index(["ct", "pert"])
        for k in KS:
            out[(m, k)] = sm[f"nlp_mean_top{k}"]
    return pd.DataFrame(out)


# ---------------------------------------------------------------- bootstrap engine
def evaluate(W, y, strata, methods, B, rng):
    """Point estimates + stratified paired bootstrap for every (method, K, metric).
    W: DataFrame (pairs x (method, K)); y: bool array; strata: array of stratum ids (ct)."""
    S = {(m, k): W[(m, k)].to_numpy(float) for m in methods for k in KS}
    point = {(m, k, mt): MFUN[mt](S[(m, k)], y) for m in methods for k in KS for mt in METRICS}
    groups = []
    for st in pd.unique(strata):
        ii = np.nonzero(strata == st)[0]
        groups.append((ii[y[ii]], ii[~y[ii]]))
    boot = {key: np.empty(B) for key in point}
    for b in range(B):
        idx = np.concatenate([rng.choice(a, len(a)) for p, n in groups for a in (p, n) if len(a)])
        yb = y[idx]
        for (m, k), s in S.items():
            sb = s[idx]
            for mt in METRICS:
                boot[(m, k, mt)][b] = MFUN[mt](sb, yb)
    return point, boot


def summarise(ds, labset, scope, point, boot, n_pos, n_neg, methods):
    rows, wins = [], []
    for k in KS:
        for mt in METRICS:
            for m in methods:
                bb = boot[(m, k, mt)]
                rows.append(dict(dataset=ds, labels=labset, scope=scope, K=k, metric=mt, method=m,
                                 n_pos=n_pos, n_neg=n_neg, value=point[(m, k, mt)],
                                 ci_lo=np.nanpercentile(bb, 2.5), ci_hi=np.nanpercentile(bb, 97.5)))
            bvals = {b: point[(b, k, mt)] for b in BASES}
            best = max(bvals, key=bvals.get)
            maxbase_boot = np.maximum(boot[("Welch", k, mt)], boot[("Wilcoxon", k, mt)])
            for o in [m for m in methods if m in OURS]:
                d = boot[(o, k, mt)] - boot[(best, k, mt)]
                # like-for-like: the same test, with weights against without
                dw = boot[(o, k, mt)] - boot[("Welch", k, mt)]
                wins.append(dict(dataset=ds, labels=labset, scope=scope, K=k, metric=mt, ours=o,
                                 welch_value=point[("Welch", k, mt)],
                                 delta_vs_welch=point[(o, k, mt)] - point[("Welch", k, mt)],
                                 dw_ci_lo=np.nanpercentile(dw, 2.5),
                                 dw_ci_hi=np.nanpercentile(dw, 97.5),
                                 ours_value=point[(o, k, mt)], best_baseline=best,
                                 best_value=bvals[best],
                                 delta=point[(o, k, mt)] - bvals[best],
                                 delta_ci_lo=np.nanpercentile(d, 2.5),
                                 delta_ci_hi=np.nanpercentile(d, 97.5),
                                 p_boot_ours_gt_both=float(np.mean(boot[(o, k, mt)]
                                                                   > maxbase_boot)),
                                 win=point[(o, k, mt)] > bvals[best],
                                 robust_win=np.nanpercentile(d, 2.5) > 0,
                                 robust_loss=np.nanpercentile(d, 97.5) < 0))
    return rows, wins


# ---------------------------------------------------------------- main analysis
def run_dataset(ds, B, rng, integ, ours_files=None, tag=""):
    ours_files = ours_files or {"gpAE-NB": f"ours_{ds}_nb.csv", "gpAE-CRPS": f"ours_{ds}_crps.csv"}
    sig = load_signal(list(ours_files.values()) + [f"base_{ds}.csv"])
    W = wide(sig, METHODS)
    rows_all, wins_all, tiers_all = [], [], []
    for labset, fname, role in LABELS[ds]:
        lab = load_labels(fname)
        key = f"{ds}{tag}|{labset}"
        npos, ntot = int(lab.pos.sum()), len(lab)
        if (ds, labset) in EXPECT and EXPECT[(ds, labset)] != (npos, ntot):
            sys.exit(f"FATAL: {key} labels {npos}/{ntot} != expected {EXPECT[(ds, labset)]}")
        idx = pd.MultiIndex.from_frame(lab[["ct", "pert"]])
        missing = {m: int(W.reindex(idx)[(m, 10)].isna().sum()) for m in METHODS}
        extra = {m: int(len(set(W[(m, 10)].dropna().index) - set(idx))) for m in METHODS}
        Wl = W.reindex(idx)
        complete = Wl.notna().all(axis=1).to_numpy()
        integ[key] = dict(role=role, label_file=fname, n_pairs=ntot, n_pos=npos, n_neg=ntot - npos,
                          per_ct={ct: dict(pos=int(g.pos.sum()), neg=int((~g.pos).sum()))
                                  for ct, g in lab.groupby("ct")},
                          missing_per_method=missing, extra_pairs_per_method=extra,
                          n_complete=int(complete.sum()))
        if not complete.all():
            print(f"[{key}] WARNING: {int((~complete).sum())} labelled pairs lack a method "
                  "-> dropped", flush=True)
        lab = lab[complete].reset_index(drop=True)
        Wl = Wl[complete].reset_index(drop=True)
        y = lab.pos.to_numpy()
        if OUTDIR:   # the per-pair table behind every number (labels + the 4 methods' top-K scores)
            pp = lab.copy()
            for (m, k) in Wl.columns:
                pp[f"{m}_top{k}"] = Wl[(m, k)].to_numpy()
            pp.to_csv(os.path.join(OUTDIR, f"per_pair_{ds}{tag}_{labset.replace('/', '')}.csv"),
                      index=False)
        # per cell type
        for ct in CT_ORDER[ds]:
            sel = (lab.ct == ct).to_numpy()
            if sel.sum() == 0:
                continue
            p, bt = evaluate(Wl[sel].reset_index(drop=True), y[sel], lab.ct.to_numpy()[sel],
                             METHODS, B, rng)
            r, w = summarise(ds + tag, labset, ct, p, bt, int(y[sel].sum()),
                             int((~y[sel]).sum()), METHODS)
            rows_all += r; wins_all += w
        if len(CT_ORDER[ds]) > 1:   # pooled over cell types (stratified by ct)
            p, bt = evaluate(Wl, y, lab.ct.to_numpy(), METHODS, B, rng)
            r, w = summarise(ds + tag, labset, "all", p, bt, int(y.sum()), int((~y).sum()), METHODS)
            rows_all += r; wins_all += w
        # tiers vs ND (Replogle essential primary; Shi and Frangieh the same way, supplementary)
        if role == "primary" and set(lab.tier) >= {"ND"} and len(set(lab.tier) - {"ND"}) > 1:
            for tier in ["WEAK", "MID", "STRONG"]:
                sel = lab.tier.isin([tier, "ND"]).to_numpy()
                yt = (lab.tier[sel] == tier).to_numpy()
                if yt.sum() == 0:
                    continue
                p, bt = evaluate(Wl[sel].reset_index(drop=True), yt, lab.ct.to_numpy()[sel],
                                 METHODS, B, rng)
                r, w = summarise(ds + tag, f"{tier} vs ND", "all", p, bt, int(yt.sum()),
                                 int((~yt).sum()), METHODS)
                tiers_all += r; wins_all += [dict(x, tier=tier) for x in w]
    return rows_all, wins_all, tiers_all, sig


def gene_universe(sig, ds, integ):
    g = {}
    for m, s in sig.groupby("method"):
        g[m] = dict(n_tables=int(s.file.nunique()), n_genes_min=int(s.n_genes.min()),
                    n_genes_max=int(s.n_genes.max()),
                    gene_md5=sorted(s.gene_md5.unique().tolist()),
                    tables_with_nan_p=int((s.n_nan > 0).sum()),
                    tables_with_p_below_1e300=int((s.n_lt1e300 > 0).sum()),
                    max_genes_below_1e300=int(s.n_lt1e300.max()),
                    tables_top10_saturated=int((s.nlp_mean_top10 >= 300 - 1e-9).sum()),
                    tables_top100_saturated=int((s.nlp_mean_top100 >= 300 - 1e-9).sum()))
        if m in OURS:
            g[m]["n_ctrl_max_by_ct"] = {ct: float(x)
                                        for ct, x in s.groupby("ct").n_ctrl_max.max().items()}
    ours_md5 = set(sum((g[m]["gene_md5"] for m in OURS if m in g), []))
    base_md5 = set(sum((g[m]["gene_md5"] for m in BASES if m in g), []))
    integ[f"{ds}|gene_universe"] = dict(per_method=g, ours_equals_baseline=ours_md5 == base_md5,
                                        one_gene_set=len(ours_md5 | base_md5) == 1)


def setup_labels(labels_dir, santinha_ed_nd, out):
    """Set LAB; derive the Santinha pertscan ED/ND table into `out` when no file is given."""
    global LAB
    if santinha_ed_nd is None:
        santinha_ed_nd = os.path.join(out, "labels_santinha_pertscan_ed_nd.csv")
        santinha_pertscan_labels(labels_dir).to_csv(santinha_ed_nd, index=False)
    LAB = label_paths(labels_dir, santinha_ed_nd)
    return santinha_ed_nd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--signal-dir", required=True,
                    help="folder with ours_<key>_{nb,crps}.csv and base_<key>.csv "
                         "(top_k_signal.py)")
    ap.add_argument("--labels-dir", default="labels/tables",
                    help="labels/tables of this repository")
    ap.add_argument("--santinha-ed-nd", default=None,
                    help="Santinha pertscan ED/ND table (default: derived from --labels-dir)")
    ap.add_argument("--out", required=True, help="output folder (refused if it exists)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--datasets", default="shiD,santinha,frangiehD,k562")
    a = ap.parse_args()
    out = a.out
    if os.path.exists(out):
        sys.exit(f"FATAL: {out} exists (never overwrite)")
    os.makedirs(out)
    global OUTDIR, SIG
    OUTDIR = out
    SIG = a.signal_dir
    setup_labels(a.labels_dir, a.santinha_ed_nd, out)
    rng = np.random.default_rng(a.seed)
    integ = dict(boot=a.boot, seed=a.seed)
    rows, wins, tiers = [], [], []
    for ds in a.datasets.split(","):
        print(f"=== {ds}", flush=True)
        r, w, t, sig = run_dataset(ds, a.boot, rng, integ)
        rows += r; wins += w; tiers += t
        gene_universe(sig, ds, integ)
        # sensitivity (Replogle essential, Frangieh): gpAE-Welch from the second set of seed-42
        # runs, same baselines; scored after the main rows of the dataset, same random stream
        if ds in ("k562", "frangiehD") and os.path.exists(f"{SIG}/h200_{ds}_nb.csv"):
            r2, w2, _, _ = run_dataset(ds, a.boot, rng, integ, tag="_h200",
                                       ours_files={"gpAE-NB": f"h200_{ds}_nb.csv",
                                                   "gpAE-CRPS": f"h200_{ds}_crps.csv"})
            rows += r2; wins += w2
    pd.DataFrame(rows).to_csv(f"{out}/rankratio_all_metrics.csv", index=False)
    pd.DataFrame(wins).to_csv(f"{out}/wins_vs_best_baseline.csv", index=False)
    pd.DataFrame(tiers).to_csv(f"{out}/tiers_vs_ND.csv", index=False)
    with open(f"{out}/integrity.json", "w") as fh:
        json.dump(integ, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(f"[rank_ratios] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
