#!/usr/bin/env python3
"""Arrayed reference genes recovered at a matched 10% empirical FDR (Santinha; Fig. 5b).

For each Santinha combination of an arrayed-validated perturbation and cell type, the script
counts the arrayed reference genes that a gene test calls at its own 10% empirical-FDR cutoff.
It compares gpAE-Welch ("ours", the pseudo-posterior-weighted Welch table of a trained gpAE run),
unweighted Welch and Wilcoxon (labels/deg_counts/gene_tests.py, no variance moderation).

The reference is the pseudobulk edgeR result of the arrayed experiments (Santinha et al. 2023):
strong = FDR < 0.05 and |log2FC| > 0.5 (the paper's set), all = FDR < 0.05. The pooled p-values
of the negative pairs give the expected false calls per pair; FDR = expected false calls / calls,
pooled over the positive combinations or per combination (`_combo_fdr`). The cutoff is the
deepest with FDR <= 10% on a log grid of 800 points in [1e-8, 1e-1]. With --tptn (the paper's
mode) the positives are the 4 validated genes x 3 cell types (12 pairs, 9 combinations with
arrayed data, as Ufd1l has none) and the negatives the other 72 pairs; without it, the positives
are the pairs pertscan calls (qval_l2_sam < 0.05 in the --sam table).

Inputs: --run LABEL=DIR (repeatable; the meanstd_r_oof_train_<cell type>__<perturbation>.csv
tables, column pval, in probe_loop_1/stats/iter_1/ of a trained run), --baselines DIR (tables
baseline_<cell type>__<perturbation>.csv, columns welch_pval, wilcox_pval) and --truth CSV
(pert, ct, gene, logFC, FDR). Outputs in --out: summary.tsv (pooled cutoffs, recovered genes,
depth), per_combo.tsv (Fig. 5b: rec_combo_threshold, strong set) and curve.tsv.

Example (run labels nbvae_s42, nbvae_s1, ..., crps_s4):
    python analyses/arrayed_recovery/recovery.py --run nbvae_s42=runs/nbvae_s42 [...] \\
        --baselines labels/tables/santinha/gene_tests \\
        --truth labels/tables/santinha/arrayed_truth.csv --out arrayed_recovery --tptn
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

M = ["ours", "welch", "wilcox"]
TP_GENES = {"Dgcr14", "Dgcr8", "Ufd1l", "Gnb1l"}
CTS = ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"]
PERT_ORDER = ["Dgcr14", "Dgcr8", "Gnb1l", "Ufd1l"]
GRID = np.logspace(-8, -1.0, 800)
LFC_STRONG = 0.5


def load(od, bd, truth_csv, tptn, sam_path):
    if tptn:
        TP = {(ct, p) for ct in CTS for p in TP_GENES}
    else:
        sam = pd.read_csv(sam_path, sep="\t")
        q = "qval_l2_sam" if "qval_l2_sam" in sam.columns else "qval_l2"
        TP = {(r.cell_type, r.perturbation) for _, r in sam.iterrows() if r[q] < 0.05}
    ar = pd.read_csv(truth_csv)
    strong = {(p, c): set(g.gene) for (p, c), g in
              ar[(ar.FDR < 0.05) & (ar.logFC.abs() > LFC_STRONG)].groupby(["pert", "ct"])}
    alld = {(p, c): set(g.gene) for (p, c), g in ar[ar.FDR < 0.05].groupby(["pert", "ct"])}
    combos, tn = [], {m: [] for m in M}
    tp_all, tp_str, tp_av = ({m: [] for m in M} for _ in range(3))
    n_tn, pairs_seen = 0, 0
    for of in sorted(glob.glob(f"{od}/meanstd_r_oof_train_*__*.csv")):
        base = os.path.basename(of)[len("meanstd_r_oof_train_"):-4]
        ct, pert = base.rsplit("__", 1)
        bf = f"{bd}/baseline_{ct}__{pert}.csv"
        if not os.path.exists(bf) or pert == "control":
            continue
        pairs_seen += 1
        o = pd.read_csv(of, usecols=["gene", "pval"])
        b = pd.read_csv(bf, usecols=["gene", "welch_pval", "wilcox_pval"])
        common = set(o.gene) & set(b.gene)
        P = {"ours": pd.Series(dict(zip(o.gene, o.pval))).reindex(common),
             "welch": pd.Series(dict(zip(b.gene, b.welch_pval))).reindex(common),
             "wilcox": pd.Series(dict(zip(b.gene, b.wilcox_pval))).reindex(common)}
        if ((pert, ct) in strong) and (tptn or (ct, pert) in TP):
            st, an = strong[(pert, ct)] & common, alld.get((pert, ct), set()) & common
            for m in M:
                tp_all[m].append(P[m].values)
                tp_str[m].append(P[m].reindex(list(st)).values)
                tp_av[m].append(P[m].reindex(list(an)).values)
            combos.append({"ct": ct, "pert": pert, "st": st, "an": an,
                           **{m: P[m].sort_values() for m in M}})
        elif (ct, pert) not in TP:
            n_tn += 1
            for m in M:
                tn[m].append(P[m].values)
    tn = {m: np.sort(np.concatenate(tn[m])) for m in M}
    cat = lambda d: {m: np.sort(np.concatenate(d[m])) for m in M}  # noqa: E731
    return combos, tn, cat(tp_all), cat(tp_str), cat(tp_av), n_tn, pairs_seen


def _combo_fdr(full, tn_m, n_tn):
    called = np.searchsorted(full, GRID, "right").astype(float)
    expf = np.searchsorted(tn_m, GRID, "right") / n_tn
    with np.errstate(divide="ignore", invalid="ignore"):
        fdr = np.where(called > 0, expf / called, 1.0)
    return called, fdr


def _pstar_idx(called, fdr, tgt=0.10):
    ok = (fdr <= tgt) & (called > 0)
    if not ok.any():
        return None
    cand = np.where(ok)[0]
    return cand[np.argmax(called[cand])]


def _pooled(tp_all_m, tn_m, n_tn, n_tpc, tgt=0.10):
    called = np.searchsorted(tp_all_m, GRID, "right").astype(float)
    expf = (np.searchsorted(tn_m, GRID, "right") / n_tn) * n_tpc
    with np.errstate(divide="ignore", invalid="ignore"):
        fdr = np.where(called > 0, expf / called, 1.0)
    idx = _pstar_idx(called, fdr, tgt)
    return (GRID[idx], called[idx]) if idx is not None else (None, 0.0), called, fdr


def analyse(label, od, a):
    combos, tn, tp_all, tp_str, tp_av, n_tn, n_pairs = load(od, a.baselines, a.truth, a.tptn,
                                                            a.sam)
    n_tpc = len(combos)
    summ, per, curve = [], [], []
    for m in M:
        (ps, called_at), called, fdr = _pooled(tp_all[m], tn[m], n_tn, n_tpc)
        for tlab, rec_arr in (("strong", tp_str[m]), ("all", tp_av[m])):
            rec = np.searchsorted(rec_arr, GRID, "right").astype(float)
            summ.append(dict(run=label, method=m, truth=tlab, n_pairs=n_pairs, n_neg=n_tn,
                             n_combos=n_tpc, n_truth=len(rec_arr), p_star=ps if ps else np.nan,
                             recovered_10fdr=(float(np.searchsorted(rec_arr, ps, "right")) if ps
                                              else 0.0),
                             depth_10fdr=called_at / n_tpc if ps else np.nan))
            ok = called >= 5                        # pooled recovery curve, monotone envelope
            f, r = fdr[ok], rec[ok]
            o = np.argsort(f)
            for fv, rv in zip(f[o], np.maximum.accumulate(r[o])):
                curve.append(dict(run=label, method=m, truth=tlab, fdr=fv, recovered=rv))
        for c in combos:
            full = np.sort(c[m].values.astype(float))
            cfull_called, cfdr = _combo_fdr(full, tn[m], n_tn)
            idx = _pstar_idx(cfull_called, cfdr, 0.10)
            ps_c = GRID[idx] if idx is not None else 0.0
            for tlab, key in (("strong", "st"), ("all", "an")):
                arr = np.sort(c[m].reindex(list(c[key])).dropna().values.astype(float))
                per.append(dict(run=label, method=m, truth=tlab, cell_type=c["ct"],
                                perturbation=c["pert"], n_truth=len(c[key]),
                                rec_pooled_threshold=(float(np.searchsorted(arr, ps, "right")) if ps
                                                      else 0.0),
                                rec_combo_threshold=float(np.searchsorted(arr, ps_c, "right"))))
    return summ, per, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="append", required=True,
                    help="LABEL=DIR with meanstd_r_oof_train_*.csv")
    ap.add_argument("--baselines", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tptn", action="store_true")
    ap.add_argument("--sam", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S, P, C = [], [], []
    for spec in a.run:
        label, od = spec.split("=", 1)
        s, p, c = analyse(label, od, a)
        S += s; P += p; C += c
        r = pd.DataFrame(s)
        r = r[r.truth == "strong"].set_index("method")
        print(f"[{label}] pairs={r.n_pairs.iloc[0]} neg={r.n_neg.iloc[0]} "
              f"combos={r.n_combos.iloc[0]} "
              f"strong truth={r.n_truth.iloc[0]} | recovered@10%FDR ours/welch/wilcox = "
              f"{r.loc['ours','recovered_10fdr']:.0f}/{r.loc['welch','recovered_10fdr']:.0f}/"
              f"{r.loc['wilcox','recovered_10fdr']:.0f} | "
              f"depth = {r.loc['ours','depth_10fdr']:.0f}/"
              f"{r.loc['welch','depth_10fdr']:.0f}/{r.loc['wilcox','depth_10fdr']:.0f}", flush=True)
    pd.DataFrame(S).to_csv(f"{a.out}/summary.tsv", sep="\t", index=False)
    pd.DataFrame(P).to_csv(f"{a.out}/per_combo.tsv", sep="\t", index=False)
    pd.DataFrame(C).to_csv(f"{a.out}/curve.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
