#!/usr/bin/env python
"""Per-pair top-K gene-level signal of a folder of per-pair gene tables (input of the DE evidence
ratio).

Reads every per-(partition, perturbation) gene table in one folder and writes one row per (table,
p-value column) with the top-K signal of the DE evidence ratio (Methods), for k = 1, 10, 50, 100:

    nlp_mean_top{k} = mean of -log10(max(p, 1e-300)) over the k smallest p-values
    nlp_rank{k}     = -log10(max(p, 1e-300)) of the k-th smallest p-value

The p-values are sorted with pandas (NaN last), k is clipped to the table length and NaN
propagates; rank_ratios.py and five_seeds.py compute the DE evidence ratios from these rows. The
folder holds either the gpAE-Welch tables of one training run (column pval),
<run>/probe_loop_1/stats/iter_1/meanstd_r_oof_train_<partition>__<perturbation>.csv, or the Welch
and Wilcoxon tables of labels/deg_counts/gene_tests.py (columns welch_pval and wilcox_pval),
<out-dir>/<moderation>/baseline_<partition>__<perturbation>.csv. Each row also records the md5 of
the table and of its sorted gene list, n_genes, counts of NaN, zero and below-1e-300 p-values
(-log10 p saturates at 300) and, for gpAE tables, the largest n_pos_eff and n_ctrl.

Examples (from the repository root; refuses to overwrite --out):
    python -m analyses.rank_ratio.top_k_signal --dir <run>/probe_loop_1/stats/iter_1 \\
        --prefix meanstd_r_oof_train_ --pcol gpAE-NB=pval --dataset shiD --source gpAE-NB \\
        --out signal/ours_shiD_nb_s42.csv --workers 8
    python -m analyses.rank_ratio.top_k_signal --dir gene_tests/shi/s0_q0.05 --prefix baseline_ \\
        --pcol Welch=welch_pval --pcol Wilcoxon=wilcox_pval --dataset shiD --source baselines \\
        --out signal/base_shiD.csv --workers 8
"""
import argparse
import hashlib
import io
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

KS = [1, 10, 50, 100]


def _mean_neg_log_pval_top_k(sorted_pvals, k):
    # input already sorted ascending, NaN last
    if len(sorted_pvals) == 0:
        return np.nan
    k_actual = min(k, len(sorted_pvals))
    if k_actual == 0:
        return np.nan
    top_k = sorted_pvals[:k_actual]
    return float(np.mean(-np.log10(np.maximum(top_k, 1e-300))))


def _neg_log_pval_at_rank(sorted_pvals, rank):
    if len(sorted_pvals) == 0:
        return np.nan
    if rank > len(sorted_pvals):
        return np.nan
    p = sorted_pvals[rank - 1]
    return -np.log10(max(p, 1e-300))


def _one(job):
    path, prefix, pcols = job
    name = os.path.basename(path)
    stem = name[len(prefix):-len(".csv")]
    parts = stem.split("__")
    with open(path, "rb") as fh:
        raw = fh.read()
    md5 = hashlib.md5(raw).hexdigest()
    df = pd.read_csv(io.BytesIO(raw))
    genes = sorted(df["gene"].astype(str).tolist()) if "gene" in df.columns else []
    gmd5 = hashlib.md5("\n".join(genes).encode()).hexdigest() if genes else ""
    base = {"file": name, "file_md5": md5, "ct": parts[0] if len(parts) == 2 else "",
            "pert": parts[1] if len(parts) == 2 else "", "parse_ok": len(parts) == 2,
            "n_genes": len(df), "n_unique_genes": len(set(genes)), "gene_md5": gmd5,
            "n_pos_eff_max": float(df["n_pos_eff"].max()) if "n_pos_eff" in df.columns else np.nan,
            "n_ctrl_max": float(df["n_ctrl"].max()) if "n_ctrl" in df.columns else np.nan}
    rows = []
    for method, col in pcols:
        row = dict(base, method=method, pcol=col)
        if col not in df.columns:
            row["missing_col"] = True
            rows.append(row)
            continue
        s = df[col]
        sorted_p = s.sort_values().values
        row.update(missing_col=False, n_nan=int(s.isna().sum()), n_zero=int((s == 0).sum()),
                   n_lt1e300=int((s < 1e-300).sum()), min_p=float(s.min()),
                   n_p_lt_1e3=int((s < 1e-3).sum()))
        for k in KS:
            row[f"nlp_rank{k}"] = _neg_log_pval_at_rank(sorted_p, k)
            row[f"nlp_mean_top{k}"] = _mean_neg_log_pval_top_k(sorted_p, k)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", required=True, help="folder of per-pair gene tables")
    ap.add_argument("--prefix", required=True,
                    help="file-name prefix: meanstd_r_oof_train_ (gpAE-Welch) or baseline_")
    ap.add_argument("--pcol", action="append", required=True, help="METHOD=COLUMN (repeatable)")
    ap.add_argument("--dataset", required=True, help="dataset key written into the table")
    ap.add_argument("--source", required=True, help="source label written into the table")
    ap.add_argument("--out", required=True, help="output CSV (refuses to overwrite)")
    ap.add_argument("--workers", type=int, default=4, help="worker processes (paper's runs: 8)")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    pcols = [tuple(x.split("=", 1)) for x in a.pcol]
    files = sorted(f for f in os.listdir(a.dir) if f.startswith(a.prefix) and f.endswith(".csv"))
    if not files:
        sys.exit(f"FATAL: no {a.prefix}*.csv in {a.dir}")
    print(f"[top_k_signal] {a.dataset}/{a.source}: {len(files)} tables in {a.dir}, pcols={pcols}, "
          f"workers={a.workers}", flush=True)
    jobs = [(os.path.join(a.dir, f), a.prefix, pcols) for f in files]
    with Pool(a.workers) as pool:
        out = [r for rows in pool.imap(_one, jobs, chunksize=16) for r in rows]
    df = pd.DataFrame(out)
    df.insert(0, "source", a.source)
    df.insert(0, "dataset", a.dataset)
    df.insert(2, "dir", a.dir)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    bad = int((~df.parse_ok).sum())
    print(f"[top_k_signal] wrote {a.out}: {len(df)} rows, {df.file.nunique()} files, "
          f"parse failures={bad}, gene_md5 distinct={df.gene_md5.nunique()}, "
          f"n_genes range={df.n_genes.min()}-{df.n_genes.max()}", flush=True)
    for m, g in df.groupby("method"):
        print(f"  {m}: NaN p in {int((g.n_nan > 0).sum())} files, p<1e-300 in "
              f"{int((g.n_lt1e300 > 0).sum())} files (max {int(g.n_lt1e300.max())} genes), "
              f"median top10={g.nlp_mean_top10.median():.3f}", flush=True)


if __name__ == "__main__":
    main()
