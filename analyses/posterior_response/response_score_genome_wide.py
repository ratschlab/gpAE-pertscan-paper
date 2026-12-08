"""The cross-fitted perturbation score of Replogle genome-wide.

The cross-fitted perturbation score of `response_score.py` (same pair and cell order, split seeds,
halves, Welch t, top-50 and top-200 signatures, projection and standardisation by the held-out
controls), for an object too large for that script: its 5.7e9 non-zero expression values do not fit
one sparse matrix with 32-bit indices. The expression is held as 20,000-row blocks and each pair's
rows are gathered from them. Only the score is computed; the covariates, programme scores and
own-target counts of `response_score.py` are not (the genome-wide object has no counts layer and
Extended Data Fig. 3 does not use them).

Inputs (read-only):
  --ref      the latent of the seed-42 gpAE-NB run (encoded_cells_<name>__all_iter1.h5ad): cell
             order, cell type and perturbation of every cell
  --config   that run's resolved config (column names, control condition)
  --data     replogle_genome_wide_model_input.h5ad
Outputs, in the new folder --out: pairs.csv, cells.csv.gz (idx, obs_name, ct, pert, is_ctrl),
arrays.npz (pos_idx, z50_pos, z200_pos, z50_ctrl, z200_ctrl, top50, genes, ctrl_idx_json),
provenance.json.

Example:
  python -m analyses.posterior_response.response_score_genome_wide \\
      --ref <runs>/encoded_cells_<name>__all_iter1.h5ad --config <runs>/config.yaml \\
      --data <data>/replogle_genome_wide_model_input.h5ad --expect-pairs 8916 \\
      --out response_score/replogle_genome_wide
"""
import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

from analyses.posterior_response.response_score import (TOPS, cross_fitted_scores, decode, md5,
                                                         read_h5_index, read_obs_column)

T0 = time.time()


def log(msg):
    print(f"[perturbation score {time.time() - T0:7.0f}s] {msg}", flush=True)


def run(a):
    import yaml
    cfg = yaml.safe_load(open(a.config))
    ct_col = cfg["cell_type_column"]
    pert_col = cfg["data"]["perturbation_column"]
    ctrl = cfg["control_condition"]

    # -------------------------------------------------- run cells (order of the classifier)
    with h5py.File(a.ref, "r") as f:
        run_names = read_h5_index(f["obs"])
        ct_vals = read_obs_column(f["obs"], ct_col).astype(str)
        pert_vals = read_obs_column(f["obs"], pert_col).astype(str)
        ct_cats = decode(f["obs"][ct_col]["categories"][:]).tolist()
        pert_cats = decode(f["obs"][pert_col]["categories"][:]).tolist()
    n = len(run_names)
    pert_nc = [p for p in pert_cats if p != ctrl]
    log(f"run cells {n}; {len(ct_cats)} cell types; {len(pert_nc)} perturbation categories")

    # ---------------------------------------------- data rows -> 20,000-row CSR blocks
    F = h5py.File(a.data, "r")
    data_names = read_h5_index(F["obs"])
    pos = pd.Series(np.arange(len(data_names)), index=data_names)
    assert pos.index.is_unique, "data obs names not unique"
    miss = ~np.isin(run_names, data_names)
    assert not miss.any(), f"{miss.sum()} run cells missing from the data file"
    rows = pos.loc[run_names].values.astype(np.int64)
    assert np.array_equal(ct_vals, read_obs_column(F["obs"], ct_col).astype(str)[rows])
    assert np.array_equal(pert_vals, read_obs_column(F["obs"], pert_col).astype(str)[rows])
    var_key = F["var"].attrs.get("_index", "_index")
    genes = decode(F["var"][var_key][:])
    G = len(genes)
    log(f"data {a.data}: {len(data_names)} cells x {G} genes")

    Xg = F["X"]
    indptr = Xg["indptr"][:].astype(np.int64)
    NR = len(data_names)
    blocks = []                                    # block b holds file rows [b*B, min((b+1)*B, NR))
    for r0 in range(0, NR, a.block):
        r1 = min(r0 + a.block, NR)
        lo, hi = indptr[r0], indptr[r1]
        d = Xg["data"][lo:hi].astype(np.float32, copy=False)
        ix = Xg["indices"][lo:hi].astype(np.int32, copy=False)
        ip = (indptr[r0:r1 + 1] - lo).astype(np.int64)
        assert hi - lo < 2 ** 31 - 1
        M = sp.csr_matrix((d, ix, ip.astype(np.int32)), shape=(r1 - r0, G))
        M.sort_indices()
        blocks.append(M)
        del d, ix
    nnz = int(indptr[-1])
    F.close()
    log(f"X read into {len(blocks)} blocks of {a.block} rows: nnz {nnz:,}")

    def rows_dense(run_idx):
        """dense float32 rows of X for the run cells run_idx, in that order"""
        fr = rows[run_idx]
        b = fr // a.block
        out = np.empty((len(fr), G), np.float32)
        for bb in np.unique(b):
            m = b == bb
            out[m] = blocks[bb][fr[m] - bb * a.block].toarray()
        return out

    pairs, z_pos, z_ctl, pos_idx_all, top50, ctrl_idx_by_ct = cross_fitted_scores(
        rows_dense, ct_vals, pert_vals, ct_cats, pert_nc, ctrl)
    if a.expect_pairs is not None:
        assert len(pairs) == a.expect_pairs, (len(pairs), a.expect_pairs)
    for K in TOPS:
        assert all(np.isfinite(v).all() for v in z_pos[K]) and \
            all(np.isfinite(v).all() for v in z_ctl[K])

    pd.DataFrame(pairs).to_csv(os.path.join(a.out, "pairs.csv"), index=False)
    pd.DataFrame({"obs_name": run_names, "ct": ct_vals, "pert": pert_vals,
                  "is_ctrl": pert_vals == ctrl}).to_csv(
        os.path.join(a.out, "cells.csv.gz"), index_label="idx", compression="gzip")
    np.savez_compressed(
        os.path.join(a.out, "arrays.npz"),
        pos_idx=np.concatenate(pos_idx_all).astype(np.int64),
        z50_pos=np.concatenate(z_pos[50]), z200_pos=np.concatenate(z_pos[200]),
        z50_ctrl=np.concatenate(z_ctl[50]), z200_ctrl=np.concatenate(z_ctl[200]),
        top50=np.stack(top50), genes=genes.astype(str),
        ctrl_idx_json=np.array(json.dumps(ctrl_idx_by_ct)),
    )
    st = os.stat(a.data)
    prov = dict(ref=a.ref, ref_md5=md5(a.ref), config=a.config, config_md5=md5(a.config),
                data=a.data,
                data_md5=md5(a.data), data_size=st.st_size, n_cells=n, n_pairs=len(pairs),
                n_ctrl={c: len(v) for c, v in ctrl_idx_by_ct.items()}, nnz=nnz, tops=TOPS,
                seeds="stable_seed(ctrl, ct) / stable_seed(ct, pert), base 20261030",
                wall_min=round((time.time() - T0) / 60, 2))
    with open(os.path.join(a.out, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    log(f"done: {len(pairs)} pairs -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True,
                    help="latent of the seed-42 gpAE-NB run (cell order, labels)")
    ap.add_argument("--config", required=True, help="resolved config of that run")
    ap.add_argument("--data", required=True, help="the expression object the runs trained on")
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--block", type=int, default=20000)
    ap.add_argument("--expect-pairs", type=int, default=None)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    os.makedirs(a.out)
    run(a)


if __name__ == "__main__":
    main()
