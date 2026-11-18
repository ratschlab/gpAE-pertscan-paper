"""Re-run gpAE's nnNU classifiers on a fixed latent, to get pseudo-posteriors for any model.

Extended Data Fig. 3c compares how well the pseudo-posteriors of gpAE and of its unweighted
counterpart track each cell's response. NB-VAE, CRPS, scVI-NB and MSE-AE never ran gpAE's
classifiers, so this script runs them on each model's seed-42 latent with gpAE's own classifier
function (`gpae.train.batched_clf.run_batched_clf_pipeline`) and the classifier settings of the
dataset's seed-42 gpAE config (scVI-NB: the gpAE-NB config; MSE-AE: the gpAE-CRPS config). NB
configs scale the probed latent by one global factor to a mean per-dimension SD of 0.03. The folds
use the config's seed; --torch-seed seeds the global RNG stream only (Extended Data Fig. 3c uses
the per-cell mean of streams 42 and 43).

The (cell type, perturbation) categories and cell order come from the latent of the dataset's gpAE
run (--ref); the probed latent is aligned to it by cell name. As in gpAE's training, a
guide-labelled cell gets its pair's out-of-fold value and a control the mean over the classifiers
of its cell type.

Outputs, in the new folder --out: posteriors_rerun.tsv.gz (cell_id, posterior_rerun and, where
the probed latent carries gpAE's posteriors from training, posterior_stored), pairs.npz (per pair,
the pseudo-posteriors of its guide-labelled cells and of the controls), pi_star.tsv (the
calibrated class prior per pair) and RUN_INFO.json (settings and input md5s).

Example (GPU):
  python -m analyses.posterior_response.probe_rerun \\
      --ref <runs>/encoded_cells_<name>__all_iter1.h5ad \\
      --latent <runs>/encoded_cells_<name>_unweighted.h5ad --config <gpAE-NB run>/config.yaml \\
      --model nbvae_unw --dataset frangieh --torch-seed 42 \\
      --out probe_reruns/frangieh/nbvae_unw_rng42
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


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", required=True,
                    help="the dataset's gpAE latent: cell order + obs for categories")
    ap.add_argument("--latent", required=True, help="the latent to probe (h5ad, .X = 50-d latent)")
    ap.add_argument("--config", required=True,
                    help="resolved config whose classifier settings apply")
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--torch-seed", type=int, required=True,
                    help="global RNG stream only (folds stay cfg.seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--expect-cells", type=int, default=None)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    import torch
    import yaml
    import anndata as ad
    from gpae.train.batched_clf import run_batched_clf_pipeline
    from gpae.utils.utils import seed_everything, latent_global_scale

    if a.device == "cuda" and not torch.cuda.is_available():
        # fail fast: never fall back to CPU silently
        sys.exit(17)
    seed = seed_everything(a.torch_seed)
    device = torch.device(a.device)
    dev_name = (torch.cuda.get_device_name(0) if a.device == "cuda"
                else platform.processor() or "cpu")
    cap = torch.cuda.get_device_capability(0) if a.device == "cuda" else None
    log(f"device {device} ({dev_name}, capability {cap}), torch {torch.__version__}, "
        f"stream seed {seed}")

    cfg = yaml.safe_load(open(a.config))
    probe = cfg["probe"]
    ct_col = cfg["cell_type_column"]
    pert_col = cfg["data"]["perturbation_column"]
    u_col = cfg["data"].get("u_column", "u")
    ctrl_cond = cfg["control_condition"]
    assert int(probe.get("max_outer_iters",
                         3)) == 1, "expects the paper's recipe (one training stage)"
    assert float(probe.get("clf_tau",
                           0.5)) == 0.0, "expects clf_tau 0 (the guide prior never enters)"

    # ---------------- reference obs = the training cells of the gpAE run (written by the run
    # itself)
    R = ad.read_h5ad(a.ref, backed="r")
    obs = R.obs.copy()
    ref_names = R.obs_names.astype(str).copy()
    R.file.close()
    n = len(obs)
    if a.expect_cells is not None:
        assert n == a.expect_cells, (n, a.expect_cells)
    ct_cats = obs[ct_col].astype("category").cat.categories.tolist()
    pert_all = obs[pert_col].astype("category").cat.categories.tolist()
    pert_nc = [p for p in pert_all if p != ctrl_cond]
    pert_train = obs[pert_col].values.astype(object)
    ct_train = obs[ct_col].astype(str).values
    u_train = (obs[u_col].values.astype(np.float32) if u_col in obs.columns
               else np.zeros(n, np.float32))
    log(f"ref {a.ref}: {n} cells; {len(ct_cats)} cell types x {len(pert_nc)} "
        "perturbation categories")

    # ---------------- probed latent, aligned to the reference order by cell name
    L = ad.read_h5ad(a.latent)
    lat_names = L.obs_names.astype(str)
    same_set = set(lat_names) == set(ref_names)
    same_order = bool(len(lat_names) == n and (lat_names == ref_names).all())
    log(f"latent {a.latent}: {L.n_obs} x {L.n_vars}; same cells as ref {same_set}, "
        f"same order {same_order}")
    if not (same_set and L.n_obs == n):
        sys.exit("latent cell set != reference cell set")
    if not same_order:
        L = L[ref_names].copy()
    # sanity: same labels where the latent carries them
    if pert_col in L.obs.columns:
        assert (L.obs[pert_col].astype(str).values == obs[pert_col].astype(str).values).all()
    Z = np.asarray(L.X.toarray() if hasattr(L.X, "toarray") else L.X, dtype=np.float32)
    assert Z.ndim == 2 and np.isfinite(Z).all()
    stored_post = None
    if "posterior" in L.obs.columns:
        sp = L.obs["posterior"].astype(np.float32).values
        # unweighted latents carry a placeholder of zeros
        if np.any(sp != 0):
            stored_post = sp
    del L

    # ---------------- classifier input scaling, as gpAE's training (configured per backbone)
    scale_cfg = probe.get("clf_input_scale") or {}
    scale_on = bool(scale_cfg.get("enabled", False))
    tgt = float(scale_cfg.get("target_std", 0.03))
    native = float(np.std(Z, axis=0).mean())
    if scale_on:
        s = float(latent_global_scale(Z, tgt))
        Zc = (Z * s).astype(np.float32)
        log(f"clf_input_scale on: native std {native:.4f} -> target {tgt:.4f} (scalar {s:.4f})")
    else:
        s, Zc = 1.0, Z
        log(f"clf_input_scale off (as configured); native mean per-dim std {native:.4f}")

    kw = dict(latent_dim=Z.shape[1], hidden_dim=int(probe.get("hidden", [128])[0]),
              dropout=float(probe.get("dropout", 0.1)), lr=float(probe.get("lr", 1e-4)),
              weight_decay=float(probe.get("weight_decay",
                                           0.0)), clf_iters=int(probe.get("clf_iters", 500)),
              batch_size=int(cfg["batch_size"]), clf_tau=float(probe.get("clf_tau", 0.5)),
              init_pi=float(probe.get("init_pi", 0.5)),
              ctrl_threshold=float(probe.get("ctrl_mean_r_threshold", 0.15)),
              oof_k=int(probe.get("oof_k_folds",
                                  4)), grad_clip=float(probe.get("gradient_clip", 5.0)),
              clamp_eps=float(probe.get("pu_clamp_eps", 1e-4)), seed=int(cfg.get("seed") or 0))
    log("classifier settings " + json.dumps(kw))
    os.makedirs(a.out)
    t1 = time.time()
    res = run_batched_clf_pipeline(Z_train_full=Zc, u_train=u_train, pert_train=pert_train,
                                   ct_train=ct_train,
                                   ctrl_cond=ctrl_cond, ct_cats=ct_cats, pert_nc=pert_nc,
                                   device=device, **kw)
    clf_min = (time.time() - t1) / 60
    log(f"classifier done in {clf_min:.1f} min")
    r_by = res["r_oof_by_ctpert"]
    info_by = {(d["ct"], d["pert"]): d for d in res["results_list"]}

    # ---------------- per-pair arrays + the posterior assembly of gpAE's training
    post = np.zeros(n, dtype=np.float32)
    ctrl_acc = np.zeros(n, dtype=np.float64)
    ctrl_cnt = np.zeros(n, dtype=np.int32)
    rows, r_pos, r_ctrl, pos_idx = [], [], [], []
    off_p = off_c = 0
    for c in ct_cats:
        cidx = np.where((ct_train == c) & (pert_train == ctrl_cond))[0]
        for p in pert_nc:
            r = r_by.get((c, p))
            if r is None:
                continue
            pidx = np.where((ct_train == c) & (pert_train == p))[0]
            if cidx.size:                                    # every classifier of the cell type
                ctrl_acc[cidx] += r[cidx]
                ctrl_cnt[cidx] += 1
            if pidx.size == 0:
                continue
            post[pidx] = r[pidx]
            r_pos.append(r[pidx].astype(np.float32))
            r_ctrl.append(r[cidx].astype(np.float16))
            pos_idx.append(pidx.astype(np.int64))
            rows.append(dict(ct=c, pert=p, n_pos=int(pidx.size), n_ctrl=int(cidx.size),
                             off_pos=off_p,
                             off_ctrl=off_c, pi_star=float(info_by[(c, p)]["pi_star"]),
                             n_calib_runs=int(info_by[(c, p)]["n_calib_runs"])))
            off_p += pidx.size
            off_c += cidx.size
    cm = pert_train == ctrl_cond
    post[cm] = (ctrl_acc[cm] / np.maximum(ctrl_cnt[cm], 1)).astype(np.float32)
    post = np.nan_to_num(post, nan=0.0, posinf=0.0, neginf=0.0)
    df = pd.DataFrame({"cell_id": ref_names, "posterior_rerun": post})
    if stored_post is not None:
        df["posterior_stored"] = stored_post
    df.to_csv(os.path.join(a.out, "posteriors_rerun.tsv.gz"), sep="\t", index=False,
              float_format="%.6g")
    np.savez_compressed(os.path.join(a.out, "pairs.npz"), pairs=np.array(json.dumps(rows)),
                        r_pos=np.concatenate(r_pos), r_ctrl=np.concatenate(r_ctrl),
                        pos_idx=np.concatenate(pos_idx))
    pi = pd.DataFrame(rows)[["ct", "pert", "n_pos", "n_ctrl", "pi_star", "n_calib_runs"]]
    pi.to_csv(os.path.join(a.out, "pi_star.tsv"), sep="\t", index=False)
    info = dict(dataset=a.dataset, model=a.model, torch_seed=a.torch_seed, probe_seed=kw["seed"],
                ref=a.ref,
                ref_md5=md5(a.ref), latent=a.latent, latent_md5=md5(a.latent), config=a.config,
                config_md5=md5(a.config), latent_same_order_as_ref=same_order,
                clf_input_scale=dict(enabled=scale_on, target_std=tgt if scale_on else None,
                                     scalar=s,
                                     native_mean_perdim_std=native),
                settings=kw, device=str(device), device_name=dev_name, capability=cap,
                torch=torch.__version__,
                n_cells=int(n), n_categories=len(r_by), n_pairs=len(rows),
                clf_minutes=round(clf_min, 2),
                pi_star_min=float(pi.pi_star.min()), pi_star_max=float(pi.pi_star.max()),
                n_pairs_pi_star_at_floor=int((pi.pi_star <= 1e-4 + 1e-12).sum()),
                wall_s=round(time.time() - T0, 1))
    if stored_post is not None:
        from scipy.stats import spearmanr, pearsonr
        pm = ~cm
        info["vs_stored_perturbed_cells"] = dict(
            spearman=float(spearmanr(post[pm], stored_post[pm]).correlation),
            pearson=float(pearsonr(post[pm], stored_post[pm])[0]),
            mean_abs_diff=float(np.mean(np.abs(post[pm] - stored_post[pm]))))
        log(f"vs stored posteriors (guide-labelled cells): {info['vs_stored_perturbed_cells']}")
    json.dump(info, open(os.path.join(a.out, "RUN_INFO.json"), "w"), indent=1, default=str)
    log(f"done: {len(rows)} pairs, pi* [{info['pi_star_min']:.4f}, {info['pi_star_max']:.4f}]")


if __name__ == "__main__":
    main()
