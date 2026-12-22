"""Per-mouse pseudobulk counts of one Shi cell type, the input of run_trade.R (cluster).

TRADE starts from DESeq2 on raw counts. This reads the counts layer of the Shi label input
(shi_label_input.h5ad of data_prep/shi/, written with --label-counts) for the cells of one cell type,
keeps the cells that load_partition keeps (the universe's perturbations of the cell type and the
non-targeting controls) and sums the counts per perturbation and mouse (obs `source`). The checks,
which must all pass before anything is written:
  - the cells and genes are those of prepare_shi.py's object of the cell type, in its order;
  - on 400 sampled cells, the counts and X (log1p CP10K) have the same nonzero genes and expm1(X) /
    counts is constant within a cell, so the counts are the ones behind X;
  - every perturbation has the number of cells of master_shi.tsv.
Writes <out>.h5 (counts: int32 [groups x genes], rows sorted by perturbation, then mouse;
mouse_totals: int64 [mice x genes], the summed counts of all kept cells of each mouse, for the
pilots' gene filter), <out>.groups.tsv (row, arm, mouse, n_cells, total_counts), <out>.mice.tsv
(mouse, n_cells), <out>.genes.tsv and <out>.json (counts, checks and md5s); refuses to overwrite.
Memory: 22-39 GB per cell type in Shi, 6-10 minutes.

    python -m analyses.heldout_pilot.prepare_pseudobulk --h5ad shi_label_input.h5ad \\
        --object shi_005.h5ad --splits splits \\
        --master <deposit root>/analyses/pertscan_vs_etest/master/master_shi.tsv \\
        --cell-type "005 L4-5 IT CTX Glut" --out pseudobulk/shi_005
"""
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

from analyses.heldout_pilot.pilot_common import (CTRL, PARTITION_COL, PARTITIONS, PERT_COL, STRATUM_COL,
                                                 UNIVERSE, log, md5)

SEED = 20261220          # the 400 cells of the counts check
N_CHECK = 400


def csr_rows(g, ip, rows, n_genes, block=20000):
    """Yield (position in rows, CSR block) of the sorted source rows `rows` of the CSR group g, block by
    block."""
    for b0 in range(0, len(rows), block):
        r = rows[b0:b0 + block]
        s0, s1 = int(ip[r[0]]), int(ip[r[-1] + 1])
        blk = sparse.csr_matrix((g["data"][s0:s1], g["indices"][s0:s1].astype(np.int32), ip[r[0]:r[-1] + 2] - s0),
                                shape=(int(r[-1] - r[0] + 1), n_genes))
        yield b0, blk[r - r[0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the Shi label input, with its counts layer")
    ap.add_argument("--object", required=True, help="prepare_shi.py's object of the cell type")
    ap.add_argument("--splits", required=True, help="make_splits.py's folder (shi_universe.tsv)")
    ap.add_argument("--master", required=True, help="master_shi.tsv of pertscan_vs_etest")
    ap.add_argument("--cell-type", required=True, choices=PARTITIONS)
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()
    out = a.out
    for suffix in (".h5", ".groups.tsv", ".mice.tsv", ".genes.tsv", ".json"):
        if os.path.exists(out + suffix):
            raise SystemExit(f"refusing to overwrite {out + suffix}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    universe_f = Path(a.splits) / UNIVERSE
    ct = a.cell_type
    f = h5py.File(a.h5ad, "r")
    if "layers/counts" not in f:
        raise SystemExit(f"{a.h5ad} has no counts layer (data_prep/shi/01_select_cells.py --label-counts)")
    obs = read_elem(f["obs"])[[PARTITION_COL, PERT_COL, STRATUM_COL]]
    names = np.asarray(obs.index.astype(str))
    genes = np.asarray(read_elem(f["var"]).index.astype(str))
    gc, gx = f["layers/counts"], f["X"]
    for g in (gc, gx):
        enc = g.attrs["encoding-type"]
        assert (enc.decode() if isinstance(enc, bytes) else enc) == "csr_matrix"
    shape = tuple(int(v) for v in gc.attrs["shape"])
    assert shape == tuple(int(v) for v in gx.attrs["shape"]) and shape[1] == len(genes)
    ipc = gc["indptr"][:].astype(np.int64)
    ipx = gx["indptr"][:].astype(np.int64)
    assert np.array_equal(ipc, ipx), "counts and X differ in nonzeros per row"
    idx = np.sort(np.where(obs[PARTITION_COL].astype(str).values == ct)[0])
    log(f"[load] {shape}; {ct}: {len(idx)} cells")

    # the cells and genes of prepare_shi.py's object, in its order
    with h5py.File(a.object, "r") as fo:
        obj_names = np.asarray(read_elem(fo["obs"]).index.astype(str))
        obj_genes = np.asarray(read_elem(fo["var"]).index.astype(str))
    assert np.array_equal(names[idx], obj_names), "cells differ from the cell type's object"
    assert np.array_equal(genes, obj_genes), "genes differ from the cell type's object"

    # load_partition's cells: the universe's perturbations of the cell type and the controls
    u = pd.read_csv(universe_f, sep="\t", dtype={"partition": str, "arm": str})
    arms = sorted(set(u.loc[u.partition == ct, "arm"]))
    pert = obs[PERT_COL].astype(str).values[idx]
    mouse = obs[STRATUM_COL].astype(str).values[idx]
    keep = np.isin(pert, arms) | (pert == CTRL)
    missing = set(arms) - set(pert[keep])
    assert not missing, f"perturbations without cells: {sorted(missing)[:5]}"
    m = pd.read_csv(a.master, sep="\t", low_memory=False)
    m = m[m.partition_label == ct]
    cnt = pd.Series(pert).value_counts()
    bad = [(r.arm, r.n_cells, int(cnt.get(r.arm, 0))) for r in m.itertuples() if int(cnt.get(r.arm, 0)) != r.n_cells]
    assert not bad, f"cells per perturbation differ from master_shi.tsv: {bad[:5]}"
    assert set(m.arm) == set(arms), "the universe's perturbations differ from master_shi.tsv's"

    # groups (perturbation, mouse), sorted by perturbation, then mouse; the controls are the arm "Non_target"
    lab = pd.DataFrame({"arm": pert[keep], "mouse": mouse[keep]})
    grp = lab.drop_duplicates().sort_values(["arm", "mouse"], kind="mergesort").reset_index(drop=True)
    gid = pd.Series(np.arange(len(grp)), index=pd.MultiIndex.from_frame(grp))
    codes_keep = gid.loc[pd.MultiIndex.from_frame(lab)].values
    mice = sorted(set(mouse[keep]))
    mid = {mm: i for i, mm in enumerate(mice)}
    mcodes_keep = np.array([mid[mm] for mm in mouse[keep]])
    rows = idx[keep]
    log(f"[groups] {len(arms)} perturbations + controls, {len(mice)} mice, {len(grp)} groups, {len(rows)} cells")

    acc = np.zeros((len(grp), shape[1]), dtype=np.int64)
    macc = np.zeros((len(mice), shape[1]), dtype=np.int64)
    ncell = np.bincount(codes_keep, minlength=len(grp))
    for b0, blk in csr_rows(gc, ipc, rows, shape[1]):
        c = codes_keep[b0:b0 + blk.shape[0]]
        mc = mcodes_keep[b0:b0 + blk.shape[0]]
        blk = blk.astype(np.int64)
        G = sparse.csr_matrix((np.ones(len(c), dtype=np.int64), (c, np.arange(len(c)))), shape=(len(grp), len(c)))
        Gm = sparse.csr_matrix((np.ones(len(mc), dtype=np.int64), (mc, np.arange(len(mc)))),
                               shape=(len(mice), len(mc)))
        s = (G @ blk).tocoo()
        np.add.at(acc, (s.row, s.col), s.data)
        sm = (Gm @ blk).tocoo()
        np.add.at(macc, (sm.row, sm.col), sm.data)
        if b0 // 20000 % 5 == 0:
            log(f"[sum] {b0 + blk.shape[0]} / {len(rows)} cells")
    assert acc.min() >= 0 and acc.max() < 2 ** 31
    assert np.array_equal(acc.sum(0), macc.sum(0))

    # the counts are the raw counts behind X: the same nonzero genes, a constant ratio expm1(X) / counts per cell
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(rows, N_CHECK, replace=False))
    worst = 0.0
    for i in pick:
        s0, s1 = int(ipc[i]), int(ipc[i + 1])
        ic, ix = gc["indices"][s0:s1], gx["indices"][s0:s1]
        assert np.array_equal(ic, ix), f"row {i}: counts and X differ in their nonzero genes"
        cvals = gc["data"][s0:s1].astype(np.float64)
        xvals = gx["data"][s0:s1].astype(np.float64)
        assert (cvals > 0).all()
        ratio = np.expm1(xvals) / cvals
        worst = max(worst, float(ratio.max() / ratio.min() - 1))
    assert worst < 1e-3, f"expm1(X) / counts not constant within cells (largest relative spread {worst:.2e})"
    log(f"[check] {N_CHECK} cells: same nonzero genes, largest relative spread of expm1(X) / counts {worst:.2e}")

    grp["n_cells"] = ncell
    grp["total_counts"] = acc.sum(1)
    grp.insert(0, "row", np.arange(len(grp)))
    with h5py.File(out + ".h5", "w") as h:
        h.create_dataset("counts", data=acc.astype(np.int32), chunks=(min(32, len(grp)), shape[1]),
                         compression="gzip", compression_opts=4, shuffle=True)
        h.create_dataset("mouse_totals", data=macc)
    grp.to_csv(out + ".groups.tsv", sep="\t", index=False)
    pd.DataFrame({"mouse": mice, "n_cells": np.bincount(mcodes_keep, minlength=len(mice))}).to_csv(
        out + ".mice.tsv", sep="\t", index=False)
    pd.DataFrame({"gene": genes}).to_csv(out + ".genes.tsv", sep="\t", index=False)
    info = dict(cell_type=ct, n_cells_kept=int(len(rows)), n_cells_type=int(len(idx)), n_arms=len(arms),
                n_mice=len(mice), n_groups=int(len(grp)), n_genes=int(shape[1]), counts_sum=int(acc.sum()),
                ratio_spread_max=worst, h5ad=os.path.basename(a.h5ad), object_md5=md5(a.object),
                universe_md5=md5(universe_f), master_md5=md5(a.master), h5_md5=md5(out + ".h5"),
                groups_md5=md5(out + ".groups.tsv"))
    with open(out + ".json", "w") as fh:
        json.dump(info, fh, indent=2)
    log(json.dumps(info))


if __name__ == "__main__":
    main()
