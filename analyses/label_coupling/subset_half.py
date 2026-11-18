#!/usr/bin/env python3
"""Restrict full-data latents to the cells of half A and of half B of the 50/50 split.

The label-coupling check scores every full-data latent on the cells of one half at a time. For each
latent of --list (columns method, seed, name, latent_full, out_A, out_B), both halves are written
as new files. Checks: the latent's obs carries cell_type and perturbation; every cell of the half
is in the latent; the cells per (cell type, perturbation) equal those of the split table
(analyses/call_evidence/split_cells.py). A manifest lists every output with its md5.

Example:
  python -m analyses.label_coupling.subset_half --list latents_seed42.tsv \
      --split split/<key>_halves.tsv --manifest halves/MANIFEST_seed42.tsv
"""
import argparse
import hashlib
import os
import sys

import anndata as ad
import pandas as pd


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    if os.path.exists(a.manifest):
        sys.exit(f"FATAL: {a.manifest} exists")
    rows = pd.read_csv(a.list, sep="\t", dtype=str)
    for r in rows.itertuples():
        for out in (r.out_A, r.out_B):
            if os.path.exists(out):
                sys.exit(f"FATAL: {out} exists")
    split = pd.read_csv(a.split, sep="\t", dtype=str)
    print(f"[split] {a.split} md5 {md5(a.split)}: {len(split)} cells, half A "
          f"{int((split.half == 'A').sum())}, half B {int((split.half == 'B').sum())}", flush=True)
    man = []
    for r in rows.itertuples():
        full = ad.read_h5ad(r.latent_full)
        for c in ("cell_type", "perturbation"):
            assert c in full.obs.columns, f"{r.name}: obs lacks {c}"
        assert full.obs_names.is_unique, f"{r.name}: duplicate obs names"
        for half, out in (("A", r.out_A), ("B", r.out_B)):
            H = split[split["half"] == half]
            keep = full.obs_names.isin(set(H["obs_name"]))
            lost = len(set(H["obs_name"])) - int(keep.sum())
            assert lost == 0, f"{r.name}: {lost} half-{half} barcodes absent from the latent"
            sub = full[keep].copy()
            o = sub.obs[["cell_type", "perturbation"]].astype(str)
            g_lat = o.groupby(["cell_type", "perturbation"]).size().sort_index()
            g_spl = H.groupby(["cell_type", "perturbation"]).size().sort_index()
            assert g_lat.equals(g_spl), \
                f"{r.name}: half-{half} group sizes differ from the split table"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            sub.write_h5ad(out)
            man.append((r.method, r.seed, r.name, half, out, full.n_obs, sub.n_obs, sub.n_vars,
                        md5(r.latent_full), md5(out)))
            print(f"[ok] {r.method} seed {r.seed} half {half}: {full.n_obs} -> {sub.n_obs} cells x "
                  f"{sub.n_vars} dims, {len(g_lat)} groups == split", flush=True)
        del full
    pd.DataFrame(man, columns=["method", "seed", "name", "half", "h5ad", "n_full", "n_half", "dims",
                               "md5_full", "md5_half"]).to_csv(a.manifest, sep="\t", index=False)
    print("DONE", len(man), "half latents", flush=True)


if __name__ == "__main__":
    main()
