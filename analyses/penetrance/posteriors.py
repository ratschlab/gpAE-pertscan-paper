#!/usr/bin/env python
"""Export the per-cell pseudo-posteriors of trained gpAE runs.

obs['posterior'] of a gpAE run's latent
(`probe_loop_1/stats/iter_1/encoded_cells_<run>__all_iter1.h5ad`, see training/) holds one
pseudo-posterior per cell. For a perturbed cell it is the out-of-fold
pseudo-posterior of the nnNU classifier of its own (cell type, perturbation) pair, which is the
weight gpAE-Welch gives that cell. For a control cell it is the mean of its out-of-fold
pseudo-posteriors over all pairs of its cell type; the pair-specific control weights of gpAE-Welch
are not saved by the run.

analyses/penetrance/penetrance_table.py reads these files for the posterior summaries of each pair
(mean pseudo-posterior, Kish efficiency, enrichment of Mixscape knockout cells), which are columns
of the per-pair penetrance table but not of the paper's penetrance estimators.

Each --h5ad is NAME=PATH. The paper's files are named <dataset key>_<backbone> with the dataset
keys shiD (Shi), santinha, frangiehD (Frangieh), k562 (Replogle essential) and the backbones nb
(gpAE-NB) and crps (gpAE-CRPS), one seed-42 run each.

Writes <out>/posterior_<name>.csv.gz (obs_name, ct, pert, posterior) and
<out>/posterior_<name>.md5 (md5 of the source file). Refuses to overwrite.

Example (Santinha):
    python analyses/penetrance/posteriors.py --ct-col cell_types_broad --pert-col perturbation \\
        --out posteriors --h5ad santinha_nb=$R/encoded_cells_<run>__all_iter1.h5ad
    (R = <runs>/results/<run>/probe_loop_1/stats/iter_1, the seed-42 gpAE-NB run of Santinha)
"""
import argparse
import hashlib
import os
import sys

import h5py
import pandas as pd

try:
    from anndata.io import read_elem
except Exception:
    from anndata.experimental import read_elem


def md5(path, bs=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", action="append", required=True, help="NAME=PATH (repeatable)")
    ap.add_argument("--ct-col", required=True)
    ap.add_argument("--pert-col", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for it in a.h5ad:
        name, path = it.split("=", 1)
        o = os.path.join(a.out, f"posterior_{name}.csv.gz")
        if os.path.exists(o):
            sys.exit(f"FATAL: {o} exists")
        with h5py.File(path, "r") as f:
            obs = read_elem(f["obs"])
        df = pd.DataFrame({"obs_name": obs.index.astype(str),
                           "ct": obs[a.ct_col].astype(str).values,
                           "pert": obs[a.pert_col].astype(str).values,
                           "posterior": obs["posterior"].astype(float).values})
        df.to_csv(o, index=False)
        with open(os.path.join(a.out, f"posterior_{name}.md5"), "w") as fh:
            fh.write(f"{md5(path)}  {path}\n")
        print(name, df.shape, "posterior mean", round(df.posterior.mean(), 4), "->", o, flush=True)


if __name__ == "__main__":
    main()
