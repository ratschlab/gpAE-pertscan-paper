#!/usr/bin/env python3
"""ED/ND labels and WEAK/MID/STRONG effect tiers per (partition, perturbation) pair.

The tier rule of every dataset in the paper (Supplementary Table 2), for the non-control pairs of
the model input (at least 76 cells each):
  ed          pertscan qval_l2_sam < 0.05 (the label run, own target excluded)
  n_deg       genes with wilcox_qval < 0.05 in the pair's gene-test table
              baseline_<partition>__<perturbation>.csv (labels/deg_counts/gene_tests.py), own
              target counted
  tier        ND if not ed; WEAK if n_deg <= 5, MID if 6 <= n_deg <= 49, STRONG if n_deg >= 50
  intergenic  a true-negative perturbation (--null-prefix: ONE_NON-GENE_SITE_ or NTCelem_)
Output columns: pair_key, ct, pert, ed, n_deg, qval_l2_sam, tier, n_cells, intergenic.
<out>_detail.csv adds reported-only columns: n_deg_excl_target, target_measured, target_is_deg,
null_arm and, with --exclude-genes-tsv (e.g. CRISPRi neighbour genes), n_listed_genes and
n_deg_excl_target_and_listed.

Inputs: --pairs, the model input (.h5ad; obs only, read with h5py); --sig-dir, the pertscan
significance folder with pval_df_<partition>.tsv (partition column cell_type); --deg-dir, the
folder of gene-test tables; --null-prefix; --control (default 'control'). --out refuses to
overwrite. Every universe pair must have a pertscan q and a gene-test table, or the script stops.

Example (Replogle essential):
  python -m labels.tiers.tier_rule --pairs replogle_essential_model_input.h5ad \\
      --sig-dir labels/tables/replogle_essential/significance --deg-dir <gene tests>/s0_q0.05 \\
      --null-prefix NTCelem_ \\
      --exclude-genes-tsv labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv \\
      --out tiers.csv
"""
import argparse
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

Q_ED = 0.05
Q_DEG = 0.05
WEAK_MAX, STRONG_MIN = 5, 50
MIN_PAIR = 76
SCHEMA = ["pair_key", "ct", "pert", "ed", "n_deg", "qval_l2_sam", "tier", "n_cells", "intergenic"]


def tier(ed, n):
    return "ND" if not ed else ("WEAK" if n <= WEAK_MAX
                                else ("MID" if n < STRONG_MIN else "STRONG"))


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def obs_col(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c)
                         for c in g["categories"][:]], dtype=object)
        codes = g["codes"][:]
        out = (cats[np.clip(codes, 0, None)] if len(cats)
               else np.full(len(codes), "nan", dtype=object))
        out[codes < 0] = "nan"           # code -1 is a missing value, not the last category
        return out
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[:]], dtype=object)


def read_listed(path):
    """{(partition or None, perturbation): set(genes)} from a pertscan --exclude-genes-tsv file
    (the rules of pertscan.exclusions.read_exclude_genes_tsv: strings, no NA parsing, stripped,
    other columns ignored)."""
    if path is None:
        return {}
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)
    if not {"perturbation", "gene"} <= set(d.columns) or d.empty:
        sys.exit(f"FATAL: {path} is not a perturbation<TAB>gene table")
    out = {}
    for r in d.itertuples(index=False):
        part = str(getattr(r, "partition", "")).strip()
        out.setdefault((part or None, str(r.perturbation).strip()), set()).add(str(r.gene).strip())
    return out


def pair_universe(h5, control):
    with h5py.File(h5, "r") as f:
        ct, pert = obs_col(f, "cell_type"), obs_col(f, "perturbation")
    df = pd.DataFrame({"ct": ct, "pert": pert})
    df = df[df.pert != control]
    n = df.groupby(["ct", "pert"]).size().rename("n_cells").reset_index()
    small = n[n.n_cells < MIN_PAIR]
    if len(small):
        sys.exit(f"FATAL: {len(small)} non-control pairs < {MIN_PAIR} cells in {h5} -- "
                 f"not a benchmark data object?")
    return n


def build(pairs, sig_dir, deg_dir, null_prefix, control="control", exclude_genes_tsv=None):
    uni = pair_universe(pairs, control)
    listed = read_listed(exclude_genes_tsv)
    q = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(Path(sig_dir).glob("pval_df_*.tsv"))])
    if "cell_type" not in q.columns:
        sys.exit("FATAL: pertscan output has no 'cell_type' column "
                 "(was it partitioned by another column?)")
    q = q.set_index(q.cell_type.astype(str) + "|" + q.perturbation.astype(str))["qval_l2_sam"]
    if q.index.duplicated().any():
        sys.exit("FATAL: duplicated (cell_type, perturbation) rows in the pertscan output")
    rows, missing_q, missing_deg = [], [], []
    for r in uni.itertuples(index=False):
        pk = f"{r.ct}|{r.pert}"
        if pk not in q.index or pd.isna(q[pk]):
            missing_q.append(pk)
            continue
        f = Path(deg_dir) / f"baseline_{r.ct}__{r.pert}.csv"
        if not f.exists():
            missing_deg.append(pk)
            continue
        d = pd.read_csv(f, usecols=["gene", "wilcox_qval"])
        sig = d.wilcox_qval < Q_DEG
        tg = d.gene.astype(str) == str(r.pert)
        ed = bool(q[pk] < Q_ED)
        n_deg = int(sig.sum())
        row = dict(pair_key=pk, ct=r.ct, pert=r.pert, ed=ed, n_deg=n_deg, qval_l2_sam=float(q[pk]),
                   tier=tier(ed, n_deg), n_cells=int(r.n_cells),
                   intergenic=str(r.pert).startswith(null_prefix),
                   null_arm=str(r.pert).startswith(null_prefix),
                   n_deg_excl_target=int((sig & ~tg).sum()), target_measured=bool(tg.any()),
                   target_is_deg=bool((sig & tg).any()))
        if exclude_genes_tsv is not None:
            lg = (listed.get((None, str(r.pert)), set())
                  | listed.get((str(r.ct), str(r.pert)), set()))
            ls = d.gene.astype(str).isin(lg)
            row.update(n_listed_genes=len(lg),
                       n_deg_excl_target_and_listed=int((sig & ~tg & ~ls).sum()))
        rows.append(row)
    if missing_q or missing_deg:
        sys.exit(f"FATAL: {len(missing_q)} universe pairs without a pertscan q "
                 f"(e.g. {missing_q[:5]}), {len(missing_deg)} without a DEG file "
                 f"(e.g. {missing_deg[:5]})")
    return pd.DataFrame(rows), uni


def summary(t):
    order = ["WEAK", "MID", "STRONG", "ND"]
    x = pd.crosstab([t.ct, t.intergenic], t.tier).reindex(columns=order, fill_value=0)
    x["ED"] = x[["WEAK", "MID", "STRONG"]].sum(1)
    alt = t.apply(lambda r: tier(r.ed, r.n_deg_excl_target), axis=1)
    moved = int((alt != t.tier).sum())
    if "n_deg_excl_target_and_listed" in t.columns:
        alt2 = t.apply(lambda r: tier(r.ed, r.n_deg_excl_target_and_listed), axis=1)
        moved_l = (f"\npairs with listed (--exclude-genes-tsv) genes: "
                   f"{int((t.n_listed_genes > 0).sum())}; tier would "
                   f"change if the target AND the listed genes were not counted: "
                   f"{int((alt2 != t.tier).sum())} (reported only)")
    else:
        moved_l = ""
    return (x.to_string()
            + f"\n\nnull/intergenic arms called ED: {int(t[t.intergenic].ed.sum())}"
              f"/{int(t.intergenic.sum())}"
            f"\ntargets called ED: {int(t[~t.intergenic].ed.sum())}/{int((~t.intergenic).sum())}"
            f"\ntarget gene itself a DEG (q<{Q_DEG}): {int(t.target_is_deg.sum())} of "
            f"{int(t.target_measured.sum())} "
            f"pairs whose target is measured\npairs whose tier would change if the target were not "
            f"counted: {moved} "
            f"(reported only; the primary tiers count the target)" + moved_l)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--sig-dir", required=True)
    ap.add_argument("--deg-dir", required=True)
    ap.add_argument("--null-prefix", required=True)
    ap.add_argument("--control", default="control")
    ap.add_argument("--exclude-genes-tsv", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    det = out.with_name(out.stem + "_detail.csv")
    for p in (out, det):
        if p.exists():
            sys.exit(f"FATAL: {p} exists -- refusing to overwrite")
    print(f"[provenance] md5 {md5(a.pairs)}  {a.pairs}")
    for p in sorted(Path(a.sig_dir).glob("pval_df_*.tsv")):
        print(f"[provenance] md5 {md5(p)}  {p}")
    print(f"[provenance] {len(list(Path(a.deg_dir).glob('baseline_*.csv')))} DEG files in "
          f"{a.deg_dir}")
    if a.exclude_genes_tsv:
        print(f"[provenance] md5 {md5(a.exclude_genes_tsv)}  {a.exclude_genes_tsv}")
    t, uni = build(a.pairs, a.sig_dir, a.deg_dir, a.null_prefix, a.control, a.exclude_genes_tsv)
    t[SCHEMA].to_csv(out, index=False)
    t.to_csv(det, index=False)
    print(f"{len(t)} pairs (universe {len(uni)}) -> {out}\n" + summary(t))
    print(f"[provenance] md5 {md5(out)}  {out}")


if __name__ == "__main__":
    main()
