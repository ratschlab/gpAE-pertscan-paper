#!/usr/bin/env python3
"""Santinha effect tiers: the 12 arrayed-validated pairs grouped by the tier rule of every dataset.

Santinha's positives are the 12 pairs that Santinha et al. validated in arrayed experiments
(Dgcr8, Dgcr14, Ufd1l and Gnb1l in three cell types; 12 of the 84 benchmark pairs), not the
pertscan calls. They are tiered with the rule of tier_rule.py: n_deg = the genes with
wilcox_qval < 0.05 in the pair's gene-test table baseline_<cell type>__<perturbation>.csv
(labels/deg_counts/gene_tests.py, variance moderation none, on the label input), own target
counted (it is a DEG in none of the 12 pairs); tier = ND if not positive, WEAK if n_deg <= 5, MID
if 6-49, STRONG if >= 50. The label input and the model input share the controls (2,155) and the
cells of all 84 benchmark pairs, so each gene-test table is the same on either object.

Inputs:
  --validated    the 84 benchmark pairs with the validated label (cell_type, perturbation, ed)
  --labels-dir   pertscan significance folder of Santinha (pval_df_<cell type>.tsv): qval_l2_sam
  --cell-counts  pertscan cell_counts.tsv of the label run (n_cells of each pair)
  --deg-dir      the 87 gene-test tables (optionally checked against --deg-md5, an md5sum list),
                 or --deg-counts, the DEG count table of labels/deg_counts/recount_without_target.py
  --out          tier table (pair_key, ct, pert, ed, n_deg, qval_l2_sam, tier); also writes
                 <out>_detail.csv

Example:
  python -m labels.tiers.build_tiers_santinha \\
      --validated labels/tables/santinha/validated_pairs.csv \\
      --labels-dir labels/tables/santinha/significance \\
      --cell-counts labels/tables/santinha/stats/cell_counts.tsv \\
      --deg-counts labels/tables/santinha/deg_counts.tsv --out santinha_tiers.csv
"""
import argparse
import glob
import hashlib
import os
import sys

import pandas as pd

from labels.tiers.tier_rule import Q_DEG, tier

VALIDATED = ("Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l")   # the arrayed-validated perturbations
N_PAIRS, N_POS, N_ED = 84, 12, 8                    # benchmark pairs, positives, pertscan calls
TIERS = ["STRONG", "MID", "WEAK"]
COLUMNS = ["pair_key", "ct", "pert", "ed", "n_deg", "qval_l2_sam", "tier"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_reference(path):
    """The benchmark pairs in canonical order (sorted cell_type, perturbation) with the label y."""
    r = pd.read_csv(path)
    r = r[["cell_type", "perturbation", "ed"]].copy()
    r["cell_type"] = r["cell_type"].astype(str)
    r["perturbation"] = r["perturbation"].astype(str)
    if r.duplicated(["cell_type", "perturbation"]).any():
        raise ValueError("duplicate pairs in the reference")
    r = r.sort_values(["cell_type", "perturbation"]).reset_index(drop=True)
    r["ed"] = r["ed"].astype(str).str.lower().isin({"1", "true"}).astype(int)
    r["y"] = r["perturbation"].isin(VALIDATED).astype(int)
    if not (r["y"] == r["ed"]).all():
        raise ValueError("validated labels != the validated perturbations")
    if len(r) != N_PAIRS or int(r["y"].sum()) != N_POS:
        raise ValueError(f"reference has {len(r)} pairs / {int(r['y'].sum())} positives, expected "
                         f"{N_PAIRS} / {N_POS}")
    return r


def load_cells(path):
    """n_cells per (cell type, perturbation) from a pertscan cell_counts.tsv."""
    c = pd.read_csv(path, sep="\t")
    return c.set_index(["cell_type", "perturbation"])["n_pert_cells"]


def load_labels(q_dir):
    q = pd.concat([pd.read_csv(f, sep="\t")
                   for f in sorted(glob.glob(os.path.join(q_dir, "pval_df_*.tsv")))])
    return q.set_index(q.cell_type.astype(str) + "|" + q.perturbation.astype(str))["qval_l2_sam"]


def build_tiers(ref, cells, log, q_dir, deg_dir, deg_md5=None):
    """Tiers from the per-pair gene-test tables."""
    if deg_md5:
        # md5 of every gene-test table == the list written where the tables were computed
        want = dict(reversed(ln.split(None, 1)) for ln in open(deg_md5).read().splitlines()
                    if ln.strip())
        want = {k.strip(): v for k, v in want.items()}
        bad = [f for f, h in want.items() if md5(os.path.join(deg_dir, f)) != h]
        assert not bad, f"DEG tables differ from the md5 list: {bad[:5]}"
    q = load_labels(q_dir)
    rows = []
    for r in ref.itertuples(index=False):
        pk = f"{r.cell_type}|{r.perturbation}"
        d = pd.read_csv(os.path.join(deg_dir, f"baseline_{r.cell_type}__{r.perturbation}.csv"),
                        usecols=["gene", "wilcox_qval"])
        sig = d.wilcox_qval < Q_DEG
        tg = d.gene.astype(str) == str(r.perturbation)
        pos = bool(r.y)
        n_deg = int(sig.sum())
        rows.append(dict(pair_key=pk, ct=r.cell_type, pert=r.perturbation, ed=pos, n_deg=n_deg,
                         qval_l2_sam=float(q[pk]), tier=tier(pos, n_deg),
                         n_cells=int(cells[(r.cell_type, r.perturbation)]),
                         label_source="arrayed_validated", pertscan_ed=bool(q[pk] < 0.05),
                         n_deg_excl_target=int((sig & ~tg).sum()), target_measured=bool(tg.any()),
                         target_is_deg=bool((sig & tg).any())))
    return finish(pd.DataFrame(rows), log)


def build_tiers_from_counts(ref, cells, log, q_dir, deg_counts):
    """The same table from the per-pair DEG count table instead of the gene-test tables."""
    q = load_labels(q_dir)
    c = pd.read_csv(deg_counts, sep="\t")
    c = c.set_index(c.cell_type.astype(str) + "|" + c.perturbation.astype(str))
    rows = []
    for r in ref.itertuples(index=False):
        pk = f"{r.cell_type}|{r.perturbation}"
        x = c.loc[pk]
        pos = bool(r.y)
        n_deg = int(x.n_deg_incl)
        rows.append(dict(pair_key=pk, ct=r.cell_type, pert=r.perturbation, ed=pos, n_deg=n_deg,
                         qval_l2_sam=float(q[pk]), tier=tier(pos, n_deg),
                         n_cells=int(cells[(r.cell_type, r.perturbation)]),
                         label_source="arrayed_validated", pertscan_ed=bool(q[pk] < 0.05),
                         n_deg_excl_target=int(x.n_deg_excl),
                         target_measured=bool(x.target_in_family),
                         target_is_deg=bool(x.target_is_deg)))
    return finish(pd.DataFrame(rows), log)


def finish(t, log):
    assert len(t) == N_PAIRS and int(t.ed.sum()) == N_POS, (len(t), int(t.ed.sum()))
    assert int(t.pertscan_ed.sum()) == N_ED
    sizes = t[t.ed].tier.value_counts().reindex(TIERS, fill_value=0).to_dict()
    log.append(f"[tiers] {len(t)} pairs, {N_POS} validated -> {sizes} (rule: n_deg <= 5 WEAK, "
               f"6-49 MID, >= 50 STRONG)")
    for r in t[t.ed].sort_values(["tier", "n_deg"]).itertuples():
        log.append(f"    {r.tier:6s} {r.ct:20s} {r.pert:7s} n_deg {r.n_deg:5d} "
                   f"(excl. target {r.n_deg_excl_target}) n_cells {r.n_cells}  "
                   f"pertscan q {r.qval_l2_sam:.3g}")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--validated", required=True)
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--cell-counts", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--deg-dir")
    src.add_argument("--deg-counts")
    ap.add_argument("--deg-md5", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    detail = a.out.replace(".csv", "_detail.csv")
    for p in (a.out, detail):
        if os.path.exists(p):
            sys.exit(f"FATAL: {p} exists -- refusing to overwrite")
    log = []
    ref = load_reference(a.validated)
    cells = load_cells(a.cell_counts)
    if a.deg_dir:
        t = build_tiers(ref, cells, log, a.labels_dir, a.deg_dir, a.deg_md5)
    else:
        t = build_tiers_from_counts(ref, cells, log, a.labels_dir, a.deg_counts)
    t[COLUMNS].to_csv(a.out, index=False)
    t.to_csv(detail, index=False)
    print("\n".join(log))
    print(f"[provenance] md5 {md5(a.out)}  {a.out}\n[provenance] md5 {md5(detail)}  {detail}")


if __name__ == "__main__":
    main()
