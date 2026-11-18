"""Seed-42 per-cell values of further candidate genes (the example genes of Extended Data Fig. 6d).

A second, light pass over the decodes that extract_per_gene.py reads: for each dataset of --genes,
the original and every seed-42 fit of --manifest, restricted to the listed genes. The example rule
of Extended Data Fig. 6d chooses among the genes whose values either pass extracted.

Output in --out (refuses to overwrite): values/<dataset>.npz (arrays genes, cells, orig,
x__<method>[_renorm] and obs__<column>), MANIFEST.json and COMPLETE.

Example:
    python -m analyses.zero_fraction_mechanism.extract_values --manifest manifest.tsv \\
        --genes analyses/zero_fraction_mechanism/candidate_genes_more.json --out values_more/
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dense(M):
    return np.asarray(M.toarray() if hasattr(M, "toarray") else M, dtype=np.float32)


def main(a):
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    import anndata as ad
    man = pd.read_csv(a.manifest, sep="\t")
    want = json.load(open(a.genes))
    os.makedirs(os.path.join(a.out, "values"))
    rec = dict(manifest_sha256=sha(a.manifest), genes_sha256=sha(a.genes), fits=[])
    for ds, genes_req in want.items():
        sub = man[(man.dataset == ds) & (man.seed == 42)]
        if sub.empty or not genes_req:
            continue
        o = ad.read_h5ad(os.path.join(sub.iloc[0].decode_dir, "original.h5ad"))
        genes = np.asarray(o.var_names.astype(str))
        gi = np.array([np.where(genes == g)[0][0] for g in genes_req])
        payload = dict(genes=genes[gi], cells=np.asarray(o.obs_names.astype(str)),
                       orig=dense(o.X[:, gi]))
        for c in o.obs.columns:
            if o.obs[c].dtype.name in ("category", "object") and o.obs[c].nunique() < 500:
                payload[f"obs__{c}"] = o.obs[c].astype(str).to_numpy()
        for _, r in sub.iterrows():
            assert sha(os.path.join(r.decode_dir, "cells.tsv")) == r.cells_sha256, r.tag
            R = ad.read_h5ad(os.path.join(r.decode_dir, "reconstructed.h5ad"))
            assert list(R.obs_names) == list(o.obs_names), r.tag
            name = r.method + ("_renorm" if r.variant == "renorm" else "")
            payload[f"x__{name}"] = dense(R.X[:, gi])
            rec["fits"].append(dict(tag=r.tag, decode_dir=r.decode_dir))
        np.savez_compressed(os.path.join(a.out, "values", f"{ds}.npz"), **payload)
        print(f"[values {time.strftime('%H:%M:%S')}] {ds}: {len(gi)} genes x {len(sub)} fits",
              flush=True)
    json.dump(rec, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    open(os.path.join(a.out, "COMPLETE"), "w").write("ok\n")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="the manifest of extract_per_gene.py")
    ap.add_argument("--genes", required=True, help="JSON {dataset: [genes]}")
    ap.add_argument("--out", required=True, help="new output folder")
    return ap.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
