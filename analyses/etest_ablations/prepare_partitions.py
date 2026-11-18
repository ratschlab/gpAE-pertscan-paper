"""Extract a label input per partition as dense float32 (.npy) and per-cell labels (the input of
shared_space.py --mode prep: Frangieh, Replogle essential), and check the extraction against the
label run's stored per-replicate l2.

- Cells and perturbations: pertscan's own filter (pertscan.io._compute_keep_mask) with the label
  run's partitions and minimum cells, computed once over all listed partitions as the label run did,
  then split per partition in file order, so each partition's group codes are the label run's.
- .X is streamed from the CSR arrays (layers['counts'] is never read) into per-partition memmaps.
- Check 1: (partition, perturbation, cells) equals the label run's cell_counts.tsv exactly.
- Check 2: pertscan's own replicate function (pertscan.driver._one_rep, dense path, the label run's
  top-N, gene-level s0 and exclusions) on the extracted matrix, for a few seeds (--gate-seeds),
  reproduces the stored l2 of every perturbation (master_df of the label run).
Refuses to overwrite; exits non-zero if a check fails.

    python -m analyses.etest_ablations.prepare_partitions --h5ad frangieh_label_input.h5ad \
        --out prep/frangieh --cell-types untreated IFNg coculture \
        --cell-counts labels/tables/frangieh/stats/cell_counts.tsv --master master_df.parquet
"""
import argparse
import json
import os
import re
import time

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pertscan.io import _compute_keep_mask


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ct-col", default="cell_type")
    ap.add_argument("--pert-col", default="perturbation")
    ap.add_argument("--control", default="control")
    ap.add_argument("--cell-types", nargs="+", required=True)
    ap.add_argument("--min-cells", type=int, default=40)
    ap.add_argument("--block", type=int, default=20000)
    ap.add_argument("--cell-counts", required=True, help="the label run's stats/cell_counts.tsv")
    ap.add_argument("--master", required=True, help="the label run's stats/master_df.parquet")
    ap.add_argument("--exclude-genes-tsv", default=None, help="the label run's --exclude-genes-tsv")
    ap.add_argument("--gate-seeds", default="1,2,3,500,1000")
    ap.add_argument("--top-n", type=int, default=100)
    ap.add_argument("--gene-s0", type=float, default=5)
    ap.add_argument("--gate-tol", type=float, default=1e-9, help="max relative |dl2| allowed")
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/prep_report.json"):
        raise SystemExit(f"refusing to overwrite {a.out}")
    os.makedirs(a.out, exist_ok=True)

    t0 = time.time()
    adb = ad.read_h5ad(a.h5ad, backed="r")
    obs = adb.obs.copy()
    genes = np.asarray(adb.var_names).astype(str)
    adb.file.close()
    pd.Series(genes).to_csv(f"{a.out}/genes.tsv", sep="\t", index=False, header=False)
    log(f"obs {obs.shape}, genes {len(genes)}")

    keep = _compute_keep_mask(obs, a.ct_col, a.pert_col, a.control, a.cell_types, None,
                              a.min_cells, a.min_cells)
    ctv = obs[a.ct_col].astype(str).values
    pertv = obs[a.pert_col].astype(str).values
    cts = sorted(set(ctv[keep]))                 # the driver's order: sorted(set(ct))
    assert set(cts) == set(a.cell_types), (cts, a.cell_types)

    cc = pd.read_csv(a.cell_counts, sep="\t")
    pcol = [c for c in cc.columns if c not in ("perturbation", "n_pert_cells")][0]
    rows, report = {}, {}
    for ct in cts:
        idx = np.nonzero(keep & (ctv == ct))[0]
        pert = pertv[idx]
        u, n = np.unique(pert[pert != a.control], return_counts=True)
        mine = pd.DataFrame({"perturbation": u, "n_pert_cells": n})
        ref = cc[cc[pcol].astype(str) == ct][["perturbation", "n_pert_cells"]]
        m = mine.merge(ref, on="perturbation", how="outer", suffixes=("", "_label"), indicator=True)
        ok = bool((m["_merge"] == "both").all() and (m.n_pert_cells == m.n_pert_cells_label).all())
        if not ok:
            bad = m[(m["_merge"] != "both") | (m.n_pert_cells != m.n_pert_cells_label)]
            raise SystemExit(f"FATAL cell counts differ from the label run in {ct}:\n"
                             f"{bad.head(20)}")
        rows[ct] = idx
        pd.DataFrame({"obs_name": obs.index.values[idx], "cell_type": ct, "perturbation": pert}
                     ).to_csv(f"{a.out}/obs_{slug(ct)}.tsv.gz", sep="\t", index=False)
        report[ct] = {"n_cells": int(idx.size), "n_arms": int(u.size),
                      "n_control": int((pert == a.control).sum()),
                      "cell_counts_equal_label_run": ok,
                      "first_row": int(idx[0]), "last_row": int(idx[-1])}
        log(ct, report[ct])

    # one streamed pass over the CSR .X, scattering each block's rows into the per-partition memmaps
    with h5py.File(a.h5ad, "r") as f:
        Xg = f["X"]
        assert Xg.attrs["encoding-type"] == "csr_matrix"
        n_obs, G = (int(v) for v in Xg.attrs["shape"])
        indptr = Xg["indptr"][:]
        mm, pos, where = {}, {}, np.full(n_obs, -1, dtype=np.int8)
        for i, ct in enumerate(cts):
            mm[ct] = np.lib.format.open_memmap(f"{a.out}/X_{slug(ct)}.npy", mode="w+",
                                               dtype=np.float32, shape=(rows[ct].size, G))
            pos[ct] = 0
            where[rows[ct]] = i
        for r0 in range(0, n_obs, a.block):
            r1 = min(r0 + a.block, n_obs)
            sel = where[r0:r1]
            if (sel < 0).all():
                continue
            lo, hi = int(indptr[r0]), int(indptr[r1])
            blk = sp.csr_matrix((Xg["data"][lo:hi], Xg["indices"][lo:hi], indptr[r0:r1 + 1] - lo),
                                shape=(r1 - r0, G))
            for i, ct in enumerate(cts):
                loc = np.nonzero(sel == i)[0]
                if loc.size:
                    mm[ct][pos[ct]:pos[ct] + loc.size] = blk[loc].toarray()
                    pos[ct] += loc.size
            if (r0 // a.block) % 5 == 0:
                log(f"  rows {r1}/{n_obs}")
        for ct in cts:
            assert pos[ct] == rows[ct].size, (ct, pos[ct], rows[ct].size)
            mm[ct].flush()
            report[ct]["x_max_first50k"] = float(np.max(mm[ct][: min(50000, rows[ct].size)]))
            del mm[ct]
    log("extraction done")

    # ---- the gate: pertscan's own replicate function vs the stored master_df l2
    from pertscan.driver import _one_rep
    seeds = [int(s) for s in a.gate_seeds.split(",")]
    master = (pd.read_parquet(a.master) if a.master.endswith(".parquet")
              else pd.read_csv(a.master, sep="\t"))          # pertscan's own tsv.gz fallback
    mpcol = [c for c in master.columns if c not in ("perturbation", "l2", "rep", "n_cells")][0]
    exclusions = None
    if a.exclude_genes_tsv:
        from pertscan.exclusions import add_listed_genes, normalize_exclude_genes
        exclusions = normalize_exclude_genes(a.exclude_genes_tsv)
    gpos = {g: i for i, g in enumerate(genes)}
    gate = []
    for ct in cts:
        X32 = np.load(f"{a.out}/X_{slug(ct)}.npy")
        # as the driver: squared in float32, then widened
        X2 = (X32 * X32).astype(np.float64)
        X64 = X32.astype(np.float64)
        del X32
        pert = pd.read_csv(f"{a.out}/obs_{slug(ct)}.tsv.gz",
                           sep="\t")["perturbation"].astype(str).values
        group_names, codes = np.unique(pert, return_inverse=True)
        codes = codes.astype(np.int32)
        ctrl_group = int(np.nonzero(group_names == a.control)[0][0])
        group_names = list(group_names)
        blocked = {k: np.array([gpos[str(g)]]) for k, g in enumerate(group_names)
                   if k != ctrl_group and str(g) in gpos}           # --exclude-target-gene
        if exclusions is not None:
            blocked, rep = add_listed_genes(blocked, group_names, ctrl_group, genes, exclusions, ct)
            report[ct]["exclude_genes_report"] = rep
        report[ct]["n_blocked_arms"] = len(blocked)
        report[ct]["n_arms_blocking_2plus"] = int(sum(len(v) >= 2 for v in blocked.values()))
        ref = master[master[mpcol].astype(str) == ct]
        for s in seeds:
            t1 = time.time()
            res = pd.DataFrame(_one_rep(X64, X2, codes, len(group_names), ctrl_group, group_names,
                                        ct, s,
                                        a.top_n, a.gene_s0, True, False, False, 8192, None, mpcol,
                                        blocked))
            r = ref[ref["rep"] == s][["perturbation", "l2"]]
            m = res[["perturbation", "l2"]].merge(r, on="perturbation", how="outer", suffixes=("",
                    "_label"),
                                                   indicator=True)
            both = m["_merge"] == "both"
            rel = (m.l2 - m.l2_label).abs() / m.l2_label.abs().clip(lower=1e-300)
            g = {"partition": ct, "seed": s, "n_arms_new": int(len(res)),
                 "n_arms_label": int(len(r)),
                 "n_matched": int(both.sum()), "max_rel_dl2": float(rel[both].max()),
                 "n_exact": int((m.l2[both] == m.l2_label[both]).sum()),
                 "seconds": round(time.time() - t1, 1)}
            g["pass"] = bool(both.all() and g["max_rel_dl2"] <= a.gate_tol)
            gate.append(g)
            log("gate", g)
        del X64, X2
    gate = pd.DataFrame(gate)
    gate.to_csv(f"{a.out}/gate_l2_vs_label_master.tsv", sep="\t", index=False)
    report["_meta"] = {"h5ad": a.h5ad, "n_obs": n_obs, "n_genes": G, "cell_types": cts,
                       "min_cells": a.min_cells, "control": a.control,
                       "exclude_genes_tsv": a.exclude_genes_tsv, "gate_seeds": seeds,
                       "gate_pass": bool(gate["pass"].all()), "seconds": round(time.time() - t0)}
    with open(f"{a.out}/prep_report.json", "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    log(json.dumps(report["_meta"], indent=1))
    if not gate["pass"].all():
        raise SystemExit(
                "FATAL: the extracted input does not reproduce the label run's l2 (see gate tsv)")
    log("GATE PASS")


if __name__ == "__main__":
    main()
