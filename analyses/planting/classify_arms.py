#!/usr/bin/env python
"""Planting design, step 3: gpAE's nnNU classifiers on the original and the planted arms.

gpAE-Welch weights each cell by its pseudo-posterior from the pair's nnNU classifier, so a planted
arm, whose perturbed group now holds added control cells, needs its classifier re-trained. The
script calls gpAE's classifier code (gpae/train/batched_clf.py) and writes out only the top-level
assembly of run_batched_clf_pipeline, because a planted arm shares cells with other arms and cannot
be expressed as one perturbation label per cell. Per arm, the local cells are the cell type's
comparison controls plus the arm's perturbed group. Fold seeds are _stable_seed(cell type, key,
base=--fold-base-seed), with key = the perturbation for an original ("anchor") arm, so that its
folds equal the training run's when the base is the run's seed, and '<perturbation>__dil<half><f>'
for a planted arm. The defaults are the classifier settings of the paper; gpAE-NB runs add
--clf-input-scale 0.03.

Inputs: --design (the folder of prepare_arms.py), --latent (the run's encoded_cells_*.h5ad) and
--surplus (the latents of encode_surplus.py for the same run); --torch-seed 1 and 2 give two
classifier runs per training run. Outputs (refuses to overwrite): --out (npz: per arm '<arm>::r',
'<arm>::names' and '<arm>::role'), <out>_meta.tsv (per arm pi*, calibration runs, cells, fold
seed) and <out>_info.json.

Example (Replogle essential, gpAE-NB of training seed 1, classifier seed 1):
    python analyses/planting/classify_arms.py --design planting/k562/design \\
        --latent <run>/probe_loop_1/stats/iter_1/encoded_cells_<run>__all_iter1.h5ad \\
        --surplus planting/k562_seed1/surplus_latent_nb.npz --backbone nb --torch-seed 1 \\
        --fold-base-seed 1 --clf-input-scale 0.03 --out planting/k562_seed1/clf_nb_s1.npz
"""
import argparse
import hashlib
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import torch

import gpae.train.batched_clf as bc
from gpae.utils.utils import _stable_seed, latent_global_scale


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", required=True)
    ap.add_argument("--latent", required=True)
    ap.add_argument("--surplus", required=True)
    ap.add_argument("--backbone", required=True, choices=["crps", "nb"])
    ap.add_argument("--torch-seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clf-input-scale", type=float, default=None,
                    help="target_std; gpAE-NB runs: 0.03")
    ap.add_argument("--fold-base-seed", type=int, default=42,
                    help="base of the fold seeds; the pipeline uses the training run's seed")
    ap.add_argument("--init-pi", type=float, default=0.9)
    ap.add_argument("--clf-iters", type=int, default=7000)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--ctrl-threshold", type=float, default=0.15)
    ap.add_argument("--oof-k", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--clamp-eps", type=float, default=1e-4)
    ap.add_argument("--only-anchor", action="store_true", help="debug: anchor arms only")
    ap.add_argument("--ct-col", default="cell_type", help="obs column of the cell type")
    ap.add_argument("--threads", type=int, default=8,
                    help="CPU threads for torch when no GPU is found")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    np.random.seed(a.torch_seed)
    torch.manual_seed(a.torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.torch_seed)
        dev = torch.device("cuda")
        log("device", torch.cuda.get_device_name(0))
    else:
        dev = torch.device("cpu")
        torch.set_num_threads(a.threads)
        log("device cpu, threads", torch.get_num_threads())

    lat = ad.read_h5ad(a.latent)
    Z = np.asarray(lat.X, dtype=np.float32)
    names = np.asarray(lat.obs_names)
    pos_of = {n: i for i, n in enumerate(names)}
    pert = lat.obs["perturbation"].astype(str).values
    ct = lat.obs[a.ct_col].astype(str).values
    if a.surplus == "from-latent":
        # the added cells are a held-back part of the run's own controls: their latent rows are
        # in the stored latent (identical to what the run's classifier saw). Not used for Fig. 5c.
        sroles = pd.read_csv(os.path.join(a.design, "design_surplus_roles.tsv"), sep="\t")
        s_names = sroles.obs_name.values
        ZS = Z[np.array([pos_of[n] for n in s_names])].copy()
        s_of = {n: i for i, n in enumerate(s_names)}
    else:
        sur = np.load(a.surplus)
        ZS = np.asarray(sur["Z"], dtype=np.float32)
        s_of = {n: i for i, n in enumerate(sur["obs_names"])}
    # a design_controls.tsv restricts the planted arms to its 'comparison' controls; the anchor arms
    # keep all controls. Not used for Fig. 5c.
    cmp_ctrl = None
    cpath = os.path.join(a.design, "design_controls.tsv")
    if os.path.exists(cpath):
        cd_ = pd.read_csv(cpath, sep="\t")
        cmp_ctrl = set(cd_.obs_name[cd_.role == "comparison"])
        log(f"design_controls.tsv: diluted arms use {len(cmp_ctrl)} comparison controls; "
            f"anchors use all controls")
    scale = 1.0
    if a.clf_input_scale is not None:
        # the pipeline's scalar, from all cells
        scale = latent_global_scale(Z, a.clf_input_scale)
        Z = (Z * scale).astype(np.float32)
        ZS = (ZS * scale).astype(np.float32)
        log(f"clf_input_scale ON: target {a.clf_input_scale}, scalar {scale:.6f}")

    pairs = pd.read_csv(os.path.join(a.design, "design_pairs.tsv"), sep="\t")
    arms = pd.read_csv(os.path.join(a.design, "design_arms.tsv"), sep="\t")
    cells = pd.read_csv(os.path.join(a.design, "design_cells.tsv.gz"), sep="\t")
    by_arm = {k: g for k, g in cells.groupby("arm_id", sort=False)}

    keys, pair_data, meta = [], [], []
    # ---- anchor arms: the run's own (cell type, perturbation) arm, cells in latent order ----
    for _, r in pairs.iterrows():
        m = (ct == r.ct) & ((pert == r.pert) | (pert == "control"))
        idx_m = np.where(m)[0]
        keys.append((r.ct, r.pert))
        pair_data.append(dict(idx_m=idx_m, Z_local=Z[idx_m].copy(),
                              u_local=np.zeros(len(idx_m), np.float32),
                              pos_local=(pert[idx_m] != "control")))
        meta.append(dict(arm_id=f"{r.dataset}|{r.pair_key}|anchor", kind="anchor",
                         pair_key=r.pair_key, names=names[idx_m],
                         role=np.where(pert[idx_m] == "control", "ctrl", "real")))
    # ---- planted arms: controls (latent order) + real (latent order) + added (design order) ----
    if not a.only_anchor:
        for _, r in arms.iterrows():
            g = by_arm[r.arm_id]
            c_idx = np.where((ct == r.ct) & (pert == "control"))[0]
            if cmp_ctrl is not None:
                c_idx = np.array([i for i in c_idx if names[i] in cmp_ctrl], dtype=int)
            real = g.obs_name[g.role == "real"].values
            real_idx = np.sort(np.array([pos_of[n] for n in real]))
            add = g.obs_name[g.role == "added"].values
            add_idx = np.array([s_of[n] for n in add], dtype=int)
            if len(real_idx) != r.n_real or len(add_idx) != r.n_add:
                sys.exit(f"FATAL: {r.arm_id} cell counts")
            if not (pert[real_idx] == r.pert).all():
                sys.exit(f"FATAL: {r.arm_id} real cells are not {r.pert}")
            Zl = np.concatenate([Z[c_idx], Z[real_idx], ZS[add_idx] if len(add_idx)
                                 else np.zeros((0, Z.shape[1]), np.float32)])
            pos = np.concatenate([np.zeros(len(c_idx), bool),
                                  np.ones(len(real_idx) + len(add_idx), bool)])
            keys.append((r.ct, r.clf_pert))
            pair_data.append(dict(idx_m=None, Z_local=Zl.astype(np.float32),
                                  u_local=np.zeros(len(Zl), np.float32), pos_local=pos))
            meta.append(dict(arm_id=r.arm_id, kind="diluted", pair_key=r.pair_key,
                             names=np.concatenate([names[c_idx], names[real_idx], add]),
                             role=np.array(["ctrl"] * len(c_idx) + ["real"] * len(real_idx)
                                           + ["added"] * len(add_idx))))
    N = len(pair_data)
    log(f"{N} arms ({len(pairs)} anchor), "
        f"max cells/arm {max(len(p['Z_local']) for p in pair_data)}")

    t0 = time.time()
    full_bd, valid = bc.build_batched_data(pair_data, Z.shape[1], dev)
    seeds = [_stable_seed(c_, k_, base=a.fold_base_seed) for c_, k_ in keys]
    fold_indices = bc.build_stratified_folds(pair_data, a.oof_k, seeds)
    pi_grid = list(np.arange(float(a.init_pi), 1e-3, -0.05).round(6)) + [1e-4]
    log(f"pi grid ({len(pi_grid)}): {pi_grid}")
    pi_star, fold0_preds, saved_w, n_calib = bc.calibration_sweep(
        full_data=full_bd, fold_indices=fold_indices, valid_pairs=valid, pi_grid=pi_grid,
        ctrl_threshold=a.ctrl_threshold, clf_iters=a.clf_iters, batch_size=a.batch_size,
        input_dim=Z.shape[1], hidden_dim=a.hidden, dropout=a.dropout, lr=a.lr,
        weight_decay=a.weight_decay, grad_clip=a.grad_clip, tau=a.tau, clamp_eps=a.clamp_eps,
        device=dev)
    log(f"calibration done in {(time.time() - t0) / 60:.1f} min; "
        f"pi* range {pi_star.min():.3f}-{pi_star.max():.3f}")
    oof = bc.run_oof_folds(full_data=full_bd, fold_indices=fold_indices, valid_pairs=valid,
                           pi_star=pi_star, n_folds=a.oof_k, clf_iters=a.clf_iters,
                           batch_size=a.batch_size, input_dim=Z.shape[1], hidden_dim=a.hidden,
                           dropout=a.dropout, lr=a.lr, weight_decay=a.weight_decay,
                           grad_clip=a.grad_clip, tau=a.tau, clamp_eps=a.clamp_eps, device=dev)
    log(f"OOF done; total {(time.time() - t0) / 60:.1f} min")

    out = {}
    rows = []
    for i, m_ in enumerate(meta):
        n_i = len(pair_data[i]["Z_local"])
        r_loc = np.full(n_i, np.nan, dtype=np.float32)
        ho0 = fold_indices[i][0]
        if len(ho0):
            r_loc[ho0] = fold0_preds[i, :len(ho0)].cpu().numpy().astype(np.float32)
        for fp, ho_list in oof:
            ho = ho_list[i]
            if ho is not None and len(ho):
                r_loc[ho] = fp[i, :len(ho)].cpu().numpy().astype(np.float32)
        if np.isnan(r_loc).any():
            sys.exit(
                f"FATAL: {m_['arm_id']}: {np.isnan(r_loc).sum()} cells without an OOF posterior")
        out[m_["arm_id"] + "::r"] = r_loc
        out[m_["arm_id"] + "::names"] = m_["names"].astype(str)
        out[m_["arm_id"] + "::role"] = m_["role"].astype(str)
        rows.append(dict(arm_id=m_["arm_id"], kind=m_["kind"], pair_key=m_["pair_key"],
                         pi_star=float(pi_star[i]), n_calib_runs=int(n_calib[i]), n_cells=n_i,
                         fold_seed=int(seeds[i])))
    np.savez_compressed(a.out, **out)
    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(a.out.replace(".npz", "_meta.tsv"), sep="\t", index=False)
    info = dict(args=vars(a), scale=scale, n_arms=N, pi_grid=pi_grid, latent_md5=md5(a.latent),
                surplus_md5=(md5(a.surplus) if a.surplus != "from-latent" else "from-latent"),
                torch=torch.__version__, device=str(dev), minutes=(time.time() - t0) / 60)
    with open(a.out.replace(".npz", "_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    log("wrote", a.out)
    print(meta_df.groupby("kind").pi_star.describe(), flush=True)


if __name__ == "__main__":
    main()
