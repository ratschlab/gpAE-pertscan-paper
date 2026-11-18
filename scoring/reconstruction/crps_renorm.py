#!/usr/bin/env python
"""CRPS-class draws renormalised to CP10K, for re-scoring with the unchanged reconstruction scorer.

The count-model readouts (scVI, NB-VAE, gpAE-NB, ContrastiveVI) are exactly CP10K by
construction (log1p(x / rowsum * 1e4)); the gpAE-CRPS and CRPS readouts are hurdle-quantile draws
in the decoder's log space whose per-cell sum(expm1) is not constrained. This script puts every
CRPS-class draw on the same scale, cell by cell: y = log1p(expm1(x) / sum_g expm1(x) * 1e4)
(Supplementary Table 12, renormalised CRPS rows). Nothing else changes: the new decode folder
<out-root>/decode/<tag>__renorm holds a symbolic link to the source original.h5ad, the
renormalised reconstructed.h5ad, the source cells.tsv and genes.tsv, and a COMPLETE.json copied
from the source with reconstruction_sha256 updated and the readout annotated. It also records
sum(expm1) of the source original and reconstruction (min / median / max). Then run
score_reconstruction.py on the new folder. Refuses to overwrite.

Example:
  python -m scoring.reconstruction.crps_renorm --src decode/shi__gpae_crps__s42 --out-root . \\
      --tag shi__gpae_crps__s42
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys

import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stats(v):
    return dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="decode folder of reconstruct_subset.py")
    ap.add_argument("--out-root", required=True, help="the new folder is <out-root>/decode/")
    ap.add_argument("--tag", required=True, help="name of the new folder (+ '__renorm')")
    a = ap.parse_args()
    import anndata as ad
    src = os.path.abspath(a.src)
    dst = os.path.join(a.out_root, "decode", a.tag + "__renorm")
    if os.path.exists(dst):
        sys.exit(f"FATAL: {dst} exists")
    meta = json.load(open(os.path.join(src, "COMPLETE.json")))
    assert sha(os.path.join(src, "reconstructed.h5ad")) == meta["reconstruction_sha256"]
    assert sha(os.path.join(src, "original.h5ad")) == meta["original_sha256"]
    R = ad.read_h5ad(os.path.join(src, "reconstructed.h5ad"))
    O = ad.read_h5ad(os.path.join(src, "original.h5ad"))
    x = np.asarray(R.X, dtype=np.float64)
    o = O.X.toarray() if hasattr(O.X, "toarray") else np.asarray(O.X)
    e = np.expm1(x)
    tot = e.sum(1)
    assert (tot > 0).all()
    y = np.log1p(e / tot[:, None] * 1e4).astype(np.float32)
    assert np.isfinite(y).all() and y.shape == R.shape
    tot_after = np.expm1(y.astype(np.float64)).sum(1)
    os.makedirs(dst)
    os.symlink(os.path.join(src, "original.h5ad"), os.path.join(dst, "original.h5ad"))
    ad.AnnData(X=y, obs=R.obs.copy(), var=R.var.copy()).write_h5ad(
        os.path.join(dst, "reconstructed.h5ad"))
    for f in ("cells.tsv", "genes.tsv"):
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    m2 = copy.deepcopy(meta)
    m2["reconstruction_sha256"] = sha(os.path.join(dst, "reconstructed.h5ad"))
    m2["readout"] = (meta["readout"]
                     + " | renormalised post hoc to CP10K: log1p(expm1(x)/rowsum*1e4)")
    m2["renorm"] = dict(source_decode=src,
                        source_reconstruction_sha256=meta["reconstruction_sha256"],
                        sum_expm1_before=stats(tot), sum_expm1_after=stats(tot_after),
                        original_sum_expm1=stats(np.expm1(o.astype(np.float64)).sum(1)))
    m2["status"] = "COMPLETE"
    json.dump(m2, open(os.path.join(dst, "COMPLETE.json"), "w"), indent=2)
    print(json.dumps(m2["renorm"], indent=1), flush=True)


if __name__ == "__main__":
    main()
