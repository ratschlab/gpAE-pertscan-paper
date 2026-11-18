"""Re-run gpAE's nnNU classifiers on a trained Santinha latent space, with the classifier settings
of the Santinha gpAE runs (Fig. 3d, 3f; Extended Data Fig. 3a).

The unweighted models (CRPS, NB-VAE) never run the classifiers, so their pseudo-posteriors come from
this re-run on their latent space; on a gpAE latent it measures the classifiers' run-to-run spread.

As in gpAE's training code (`gpae/train/batched_clf.py` and the training script's data path), the
cells are the Santinha label input restricted to the three cell types and to the perturbation-cell
type pairs with at least 76 cells, all used for training and validation (the latent must hold the
same cells), and `run_batched_clf_pipeline` runs with the settings in CFG (folds from seed 42).
With --clf-input-scale-target T (the NB models: 0.03), the classifier input is the latent times one
global scalar that brings its mean per-dimension s.d. to T (`latent_global_scale`); the CRPS
models are not scaled. A guide-labelled cell's pseudo-posterior is its pair's out-of-fold output;
a control's is the mean output over the pairs of its cell type. Only the state of the global torch
random stream when the classifiers start cannot match training: --torch-seed seeds it once at the
start, and streams 42 and 43 give two replicates.

Inputs: --latent (a latent .h5ad of the Santinha model input's cells) and --label-input
(santinha_label_input.h5ad). Outputs (in a new folder): posteriors_rerun.tsv.gz (cell_id, model,
posterior_rerun and, for a gpAE latent, posterior_stored), pi_star.tsv (per pair, the classifiers'
estimated responder share) and RUN_INFO.json.

Example (the NB-VAE re-run of Fig. 3f, stream 42):
    python -m analyses.santinha_example.probe_rerun --latent nb_unw.h5ad --model nb_unw \\
        --label-input santinha_label_input.h5ad --out nb_unw_stream42 --device cuda \\
        --torch-seed 42 --clf-input-scale-target 0.03
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
EXPECT_N = 38941
CFG = dict(  # the Santinha gpAE and unweighted configurations: classifier, batch, seed, columns
    seed=42, batch_size=512, u_column="umi_rank_z", guide_column="guide_id",
    perturbation_column="perturbation", cell_type_column="cell_types_broad",
    control_condition="control",
    cell_types_of_interest=["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"],
    use_all_as_train=True, min_cells_per_ctpert=76, hidden=16, dropout=0.5, lr=1e-4,
    weight_decay=5e-4, clf_iters=7000, clf_tau=0.0, init_pi=0.9, ctrl_mean_r_threshold=0.15,
    oof_k_folds=3, gradient_clip=5.0, pu_clamp_eps=1e-4)


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--latent", required=True)
    ap.add_argument("--model", required=True, help="model name written to the output table")
    ap.add_argument("--label-input", required=True, help="santinha_label_input.h5ad")
    ap.add_argument("--expect-md5", default=None, help="refuse a label input with another md5")
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--torch-seed", type=int, default=42,
                    help="seed of the global random stream only (the folds keep seed 42)")
    ap.add_argument("--clf-input-scale-target", type=float, default=None,
                    help="scale the classifier input to this mean per-dimension s.d. (NB: 0.03)")
    ap.add_argument("--expect-native-std", type=float, default=None,
                    help="refuse unless the latent's mean per-dimension s.d. (4 decimals) is this")
    ap.add_argument("--expect-scalar", type=float, default=None,
                    help="refuse unless the scaling factor (4 decimals) is this")
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"REFUSE: {a.out} exists")
    import torch
    import scanpy as sc
    import anndata as ad
    from gpae.train.batched_clf import run_batched_clf_pipeline
    from gpae.utils.utils import seed_everything, latent_global_scale

    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit(17)                                 # fail fast: never fall back to CPU silently
    seed = seed_everything(a.torch_seed)
    device = torch.device(a.device)
    dev_name = (torch.cuda.get_device_name(0) if a.device == "cuda"
                else platform.processor() or "cpu")
    cap = torch.cuda.get_device_capability(0) if a.device == "cuda" else None
    log(f"device {device} ({dev_name}, capability {cap}), torch {torch.__version__}, seed {seed}")
    os.makedirs(a.out)

    # ---------------- data path, as in gpAE's training script
    m_label = md5(a.label_input)
    if a.expect_md5 and m_label != a.expect_md5:
        sys.exit(f"label input md5 {m_label} != {a.expect_md5}")
    adata = sc.read_h5ad(a.label_input)
    u_col, g_col, pert_col = CFG["u_column"], CFG["guide_column"], CFG["perturbation_column"]
    ctrl_cond, ct_col = CFG["control_condition"], CFG["cell_type_column"]
    if "train_split" not in adata.obs.columns:
        adata.obs["train_split"] = "train"
    elif CFG["use_all_as_train"]:
        n_over = int((adata.obs["train_split"] != "train").sum())
        if n_over > 0:
            adata.obs["train_split"] = "train"
    adata_ct = adata[adata.obs[ct_col].isin(CFG["cell_types_of_interest"])]
    poi = [p for p in adata_ct.obs[pert_col].unique() if p != ctrl_cond]
    _train_obs = adata_ct.obs[adata_ct.obs["train_split"] == "train"]
    _valid_ctpert, _poi_any = set(), set()
    for _p in poi:
        for _ct in list(CFG["cell_types_of_interest"]):
            _n = int(((_train_obs[ct_col] == _ct) & (_train_obs[pert_col] == _p)).sum())
            if _n >= CFG["min_cells_per_ctpert"]:
                _valid_ctpert.add((_ct, _p))
                _poi_any.add(_p)
    log(f"min_cells_per_ctpert={CFG['min_cells_per_ctpert']}: {len(_poi_any)} perts with >=1 "
        f"valid CT, {len(poi) - len(_poi_any)} fully excluded, {len(_valid_ctpert)} valid "
        f"(ct,pert) pairs")
    _obs = adata_ct.obs
    _valid_keys = set(f"{ct}|||{p}" for ct, p in _valid_ctpert)
    _keys = _obs[ct_col].astype(str) + "|||" + _obs[pert_col].astype(str)
    subset_mask = (_obs[pert_col] == ctrl_cond) | _keys.isin(_valid_keys)
    pert_adata = adata_ct[subset_mask]
    if u_col not in pert_adata.obs:     # as in training: absent u at clf_tau 0 -> zeros (u * tau)
        assert CFG["clf_tau"] == 0.0
        log(f"u_column '{u_col}' absent and clf_tau=0.0 -> filling zeros (as in training)")
        pert_adata.obs[u_col] = np.zeros(pert_adata.n_obs, dtype=np.float32)
    _split = pert_adata.obs["train_split"].astype(str).values
    train_adata = pert_adata[_split == "train"]
    assert train_adata.n_obs == pert_adata.n_obs == EXPECT_N, (train_adata.n_obs, pert_adata.n_obs)
    u_train = train_adata.obs[u_col].values.astype(np.float32)
    ct_cats_ = train_adata.obs[ct_col].astype("category").cat.categories.tolist()
    pert_all = train_adata.obs[pert_col].astype("category").cat.categories.tolist()
    pert_nc = [p for p in pert_all if p != ctrl_cond]
    pert_train = train_adata.obs[pert_col].values.astype(object)
    ct_train = train_adata.obs[ct_col].astype(str).values
    n_tr = train_adata.n_obs
    log(f"train_adata {n_tr} cells; ct_cats_ {len(ct_cats_)} {ct_cats_}; pert_nc {len(pert_nc)}")

    # ---------------- latent, aligned to train_adata's order
    m_lat = md5(a.latent)
    L = ad.read_h5ad(a.latent)
    same_set = set(L.obs_names) == set(train_adata.obs_names)
    same_order = bool(L.n_obs == n_tr and (L.obs_names == train_adata.obs_names).all())
    log(f"latent {a.latent}: {L.n_obs} x {L.n_vars}, md5 {m_lat}, same cells {same_set}, "
        f"same order {same_order}")
    if not same_set:
        sys.exit("latent cell set != train_adata cell set")
    L = L[train_adata.obs_names].copy()
    assert (L.obs[pert_col].astype(str).values
            == train_adata.obs[pert_col].astype(str).values).all()
    Z = np.asarray(L.X.toarray() if hasattr(L.X, "toarray") else L.X, dtype=np.float32)
    latent_dim = Z.shape[1]
    stored_post = (L.obs["posterior"].astype(np.float32).values if "posterior" in L.obs.columns
                   else None)

    # ---------------- classifier input scaling, as in training
    # Z_train_full = Z and Z_val_full = Z (every cell is a training cell); scalar from Z_train_full
    Z_train_full, Z_val_full = Z, Z
    _clf_scale_on = a.clf_input_scale_target is not None
    _clf_scale_tgt = float(a.clf_input_scale_target) if _clf_scale_on else 0.03
    _Zc_tr, _Zc_va = Z_train_full, Z_val_full
    scale_info = dict(enabled=_clf_scale_on, target_std=_clf_scale_tgt if _clf_scale_on else None)
    if _clf_scale_on:
        _s = latent_global_scale(Z_train_full, _clf_scale_tgt)
        _Zc_tr = (Z_train_full * _s).astype(np.float32)
        _Zc_va = (Z_val_full * _s).astype(np.float32)
        _cur = float(np.std(Z_train_full, axis=0).mean())
        print(f"[loop] clf_input_scale ON: native std={_cur:.4f} → target "
              f"{_clf_scale_tgt:.4f} (scalar={_s:.4f})", flush=True)
        scale_info.update(
            native_mean_perdim_std_logged=_cur,
            native_mean_perdim_std_float64=float(
                np.std(np.asarray(Z_train_full, dtype=np.float64), axis=0).mean()),
            scalar=float(_s),
            scaled_mean_perdim_std=float(
                np.std(np.asarray(_Zc_tr, dtype=np.float64), axis=0).mean()))
        if a.expect_native_std is not None and f"{_cur:.4f}" != f"{a.expect_native_std:.4f}":
            sys.exit(f"native std {_cur:.4f} != expected {a.expect_native_std:.4f}")
        if a.expect_scalar is not None and f"{_s:.4f}" != f"{a.expect_scalar:.4f}":
            sys.exit(f"scalar {_s:.4f} != expected {a.expect_scalar:.4f}")
        if a.expect_native_std is not None or a.expect_scalar is not None:
            log(f"scaling matches the expected values (native std {a.expect_native_std}, "
                f"scalar {a.expect_scalar})")
    else:
        log("clf_input_scale OFF (as configured for this model)")

    # ---------------- the classifier call, as in training (validation cells = training cells)
    t1 = time.time()
    res = run_batched_clf_pipeline(
        Z_train_full=_Zc_tr, u_train=u_train, pert_train=pert_train, ct_train=ct_train,
        ctrl_cond=ctrl_cond, ct_cats=ct_cats_, pert_nc=pert_nc, latent_dim=latent_dim,
        hidden_dim=CFG["hidden"], dropout=CFG["dropout"], lr=CFG["lr"],
        weight_decay=CFG["weight_decay"], clf_iters=CFG["clf_iters"], batch_size=CFG["batch_size"],
        clf_tau=CFG["clf_tau"], init_pi=CFG["init_pi"], ctrl_threshold=CFG["ctrl_mean_r_threshold"],
        oof_k=CFG["oof_k_folds"], grad_clip=CFG["gradient_clip"], clamp_eps=CFG["pu_clamp_eps"],
        seed=CFG["seed"], device=device, Z_val_full=_Zc_va, u_val=u_train, pert_val=pert_train,
        ct_val=ct_train)
    clf_min = (time.time() - t1) / 60
    log(f"classifier done in {clf_min:.1f} min")
    r_oof_by_ctpert = res["r_oof_by_ctpert"]

    # ---------------- pseudo-posterior assembly, as in training
    r_train_all = np.zeros(n_tr, dtype=np.float32)
    ctrl_acc = np.zeros(n_tr, dtype=np.float32)
    ctrl_cnt = np.zeros(n_tr, dtype=np.int32)
    for ct_name in ct_cats_:
        ctrl_mask_ct = (pert_train == ctrl_cond) & (ct_train == ct_name)
        for p_name in pert_nc:
            r_oof = r_oof_by_ctpert.get((ct_name, p_name), None)
            if r_oof is None:
                continue
            pos_mask = (ct_train == ct_name) & (pert_train == p_name)
            if np.any(pos_mask):
                r_train_all[pos_mask] = r_oof[pos_mask]
            if np.any(ctrl_mask_ct):
                ctrl_acc[ctrl_mask_ct] += r_oof[ctrl_mask_ct]
                ctrl_cnt[ctrl_mask_ct] += 1
    cm = pert_train == ctrl_cond
    if np.any(cm):
        valid = ctrl_cnt > 0
        avg = np.divide(ctrl_acc, np.maximum(ctrl_cnt, 1), out=np.zeros_like(ctrl_acc),
                        where=valid)
        r_train_all[cm] = avg[cm]
    r_train_all = np.nan_to_num(r_train_all, nan=0.0, posinf=0.0, neginf=0.0)

    out = pd.DataFrame({"cell_id": train_adata.obs_names, "model": a.model,
                        "posterior_rerun": r_train_all})
    if stored_post is not None:
        out["posterior_stored"] = stored_post
    out.to_csv(f"{a.out}/posteriors_rerun.tsv.gz", sep="\t", index=False, float_format="%.8g")
    pi = pd.DataFrame([dict(cell_type=r["ct"], perturbation=r["pert"], pi_star=r["pi_star"],
                            n_calib_runs=r["n_calib_runs"]) for r in res["results_list"]])
    pi.to_csv(f"{a.out}/pi_star.tsv", sep="\t", index=False)
    info = dict(model=a.model, torch_seed=a.torch_seed, probe_seed=CFG["seed"], latent=a.latent,
                latent_md5=m_lat, label_input=a.label_input, label_input_md5=m_label,
                latent_same_order_as_train_adata=same_order, device=str(device),
                device_name=dev_name, capability=cap, torch=torch.__version__, host=platform.node(),
                cfg=CFG, n_cells=int(n_tr), n_ct_cats=len(ct_cats_), n_pert_nc=len(pert_nc),
                n_pairs_total=len(r_oof_by_ctpert),
                n_pairs_with_cells=int(sum(1 for v in r_oof_by_ctpert.values() if np.any(v != 0))),
                clf_minutes=round(clf_min, 2), script="probe_rerun.py", clf_input_scale=scale_info,
                pi_star_min=float(pi.pi_star.min()), pi_star_max=float(pi.pi_star.max()),
                n_pairs_pi_star_at_floor=int((pi.pi_star <= 1e-4 + 1e-12).sum()),
                wall_s=round(time.time() - T0, 1))
    if stored_post is not None:
        pm = pert_train != ctrl_cond
        from scipy.stats import spearmanr, pearsonr
        info["vs_stored_perturbed_cells"] = dict(
            spearman=float(spearmanr(r_train_all[pm], stored_post[pm]).correlation),
            pearson=float(pearsonr(r_train_all[pm], stored_post[pm])[0]),
            mean_abs_diff=float(np.mean(np.abs(r_train_all[pm] - stored_post[pm]))),
            max_abs_diff=float(np.max(np.abs(r_train_all[pm] - stored_post[pm]))))
        log(f"vs stored posteriors (perturbed cells): {info['vs_stored_perturbed_cells']}")
    json.dump(info, open(f"{a.out}/RUN_INFO.json", "w"), indent=1, default=str)
    log("DONE")


if __name__ == "__main__":
    main()
