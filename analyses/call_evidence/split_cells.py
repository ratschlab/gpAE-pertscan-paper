#!/usr/bin/env python
"""Split a data object 50/50 within every (cell type x perturbation) group, controls included, for
the held-out halves of Fig. 2c and the held-out check (Supplementary Table 7).

Rule (deterministic, independent of machine and library versions): inside each group the cells are
ranked by sha256("r6split|<seed>|<obs_name>"); the first floor(n/2) are half A (training), the rest
half B (held out). Half A has floor(n/2) cells and half B ceil(n/2) cells of every group, so a pair
with at least 76 cells keeps at least 38 cells in each half. The salt string "r6split" decides the
split: changing it changes the split.

Outputs (the output folder must not exist; <key> is --key, by default the source file's name
without .h5ad):
  <key>_half_a.h5ad, <key>_half_b.h5ad  the two halves: every X / layers / var / obs column / uns
                                        of the source, rows in source order; plus
                                        obs['split_half'] (A / B) and uns['split_half']
  <key>_halves.tsv                      obs_name, cell_type, perturbation, half (source order)
  MANIFEST.json                         source md5 and size, rule, seed, cells per half, fewest
                                        cells per pair per half, md5 of the table and both halves
  OK                                    written last, only when every check passed

    python -m analyses.call_evidence.split_cells --src shi_model_input.h5ad --src-md5 <md5> \
        --out split_shi --ct-col predicted_group --pert-col gene_target --ctrl Non_target \
        --cell-types "005 L4-5 IT CTX Glut" "052 Pvalb Gaba" "151 TH Prkcd Grin2c Glut" \
        --expect-cells <cells> --expect-pairs 5293
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import anndata as ad


def md5_file(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def fp(names):
    h = hashlib.sha1()
    for n in names:
        h.update(str(n).encode())
        h.update(b"\n")
    return h.hexdigest()


def log(msg):
    print(f"[split_cells {datetime.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True)
    ap.add_argument("--src-md5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ct-col", required=True)
    ap.add_argument("--pert-col", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--cell-types", nargs="+", required=True)
    ap.add_argument("--expect-cells", type=int, required=True)
    ap.add_argument("--expect-pairs", type=int, required=True)
    ap.add_argument("--min-half", type=int, default=38)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--key", default=None,
                    help="name stem of the outputs (default: the source file's name without .h5ad)")
    a = ap.parse_args()
    t0 = time.time()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists -- refusing to overwrite")
    stem = a.key or os.path.basename(a.src)[:-len(".h5ad")]
    log(f"source {a.src}")
    got = md5_file(a.src)
    size = os.path.getsize(a.src)
    log(f"[provenance] source md5 {got} ({size} bytes)")
    if got != a.src_md5:
        sys.exit(f"FATAL: source md5 {got} != pinned {a.src_md5}")

    A = ad.read_h5ad(a.src, backed="r")
    obs = A.obs[[a.ct_col, a.pert_col]].astype(str).copy()
    names = np.asarray(A.obs_names.astype(str))
    shape = tuple(A.shape)
    layers = list(A.layers.keys()) if hasattr(A, "layers") else []
    A.file.close()
    if len(set(names)) != len(names):
        sys.exit("FATAL: obs_names are not unique")
    if len(names) != a.expect_cells:
        sys.exit(f"FATAL: {len(names)} cells != expected {a.expect_cells}")
    bad_ct = sorted(set(obs[a.ct_col]) - set(a.cell_types))
    if bad_ct:
        sys.exit(f"FATAL: cells outside the cell types of interest: {bad_ct[:5]}")
    log(f"{shape[0]} cells x {shape[1]} genes; layers {layers}; obs names unique")

    # ---- the split: hash rank within each (ct, pert) group
    key = obs[a.ct_col].values + "|||" + obs[a.pert_col].values
    h = np.array([hashlib.sha256(f"r6split|{a.seed}|{n}".encode()).hexdigest() for n in names])
    df = pd.DataFrame({"i": np.arange(len(names)), "key": key, "h": h})
    df = df.sort_values(["key", "h"], kind="mergesort")
    df["rank"] = df.groupby("key").cumcount()
    df["n"] = df.groupby("key")["i"].transform("size")
    df["half"] = np.where(df["rank"] < df["n"] // 2, "A", "B")
    half = df.sort_values("i")["half"].to_numpy()
    tab = pd.DataFrame({"obs_name": names, "cell_type": obs[a.ct_col].values,
                        "perturbation": obs[a.pert_col].values,
                        "half": half})
    cnt = tab.groupby(["cell_type", "perturbation", "half"]).size().unstack("half", fill_value=0)
    is_ctrl = cnt.index.get_level_values("perturbation") == a.ctrl
    pert = cnt[~is_ctrl]
    if len(pert) != a.expect_pairs:
        sys.exit(f"FATAL: {len(pert)} perturbed pairs != expected {a.expect_pairs}")
    if int(pert["A"].min()) < a.min_half:
        sys.exit(f"FATAL: a pair has only {int(pert['A'].min())} cells in half A (< {a.min_half})")
    if not ((cnt["A"] == (cnt["A"] + cnt["B"]) // 2).all()):
        sys.exit("FATAL: half A is not floor(n/2) in every group")
    tsv = os.path.join(a.out, f"{stem}_halves.tsv")
    os.makedirs(a.out)
    tab.to_csv(tsv, sep="\t", index=False)
    tmd5 = md5_file(tsv)
    log(
            f"split table {tsv} md5 {tmd5}: A {int((half == 'A').sum())} / B "
            f"{int((half == 'B').sum())} cells; "
        f"{len(pert)} pairs, min cells per pair A {int(pert['A'].min())} B {int(pert['B'].min())}; "
        f"controls per cell type "
        f"{cnt[is_ctrl].to_dict('index')}")

    # ---- the two halves (full load, subset, write, verify)
    log("loading the full object into memory")
    full = ad.read_h5ad(a.src)
    if not np.array_equal(np.asarray(full.obs_names.astype(str)), names):
        sys.exit("FATAL: in-memory obs order differs from the backed read")
    man = {"dataset_source": os.path.abspath(a.src), "source_md5": got, "source_bytes": size,
           "source_shape": list(shape),
           "source_layers": layers, "seed": a.seed,
           "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "rule": "within every (cell type x perturbation) group incl. controls: rank cells by "
                   "sha256('r6split|<seed>|"
                   "<obs_name>'); first floor(n/2) -> half A (training), rest -> half B (held "
                   "out); rows keep source order",
           "ct_col": a.ct_col, "pert_col": a.pert_col, "ctrl": a.ctrl, "cell_types": a.cell_types,
           "n_pairs": int(len(pert)), "min_cells_pair_A": int(pert["A"].min()),
           "min_cells_pair_B": int(pert["B"].min()),
           "n_ctrl": {f"{k[0]}": {"A": int(v["A"]), "B": int(v["B"])} for k,
                      v in cnt[is_ctrl].iterrows()},
           "split_table": os.path.basename(tsv), "split_table_md5": tmd5, "halves": {}}
    for hh in ("A", "B"):
        m = half == hh
        sub = full[m].copy()
        sub.obs["split_half"] = pd.Categorical([hh] * sub.n_obs)
        sub.uns["split_half"] = {"half": hh, "source": os.path.basename(a.src),
                                 "source_md5": got, "seed": a.seed,
                                 "rule": man["rule"], "split_table_md5": tmd5}
        p = os.path.join(a.out, f"{stem}_half_{hh.lower()}.h5ad")
        log(f"writing half {hh}: {sub.n_obs} cells -> {p}")
        sub.write_h5ad(p)
        del sub
        chk = ad.read_h5ad(p, backed="r")
        ok = (chk.n_obs == int(m.sum()) and np.array_equal(np.asarray(chk.obs_names.astype(str)),
                                                           names[m])
              and set(chk.obs["split_half"].astype(str)) == {hh} and chk.n_vars == shape[1]
              and list(chk.layers.keys()) == layers)
        chk.file.close()
        if not ok:
            sys.exit(f"FATAL: re-read of half {hh} failed its checks")
        hm = md5_file(p)
        man["halves"][hh] = {"file": os.path.basename(p), "md5": hm, "bytes": os.path.getsize(p),
                             "n_cells": int(m.sum()),
                             "obs_names_sha1": fp(names[m])}
        log(f"[provenance] half {hh} md5 {hm} ({os.path.getsize(p)} bytes, {int(m.sum())} cells)")
    json.dump(man, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=2)
    open(os.path.join(a.out, "OK"),
         "w").write(f"{tmd5} {man['halves']['A']['md5']} {man['halves']['B']['md5']}\n")
    log(f"DONE in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
