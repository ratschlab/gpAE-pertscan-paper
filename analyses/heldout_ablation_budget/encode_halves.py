#!/usr/bin/env python
"""Encode half A (training) and half B (held out) with the final model of a held-out run.

The model is built as gpAE's trainer builds it (NB-VAE or hurdle-CRPS autoencoder) from the run's
resolved config and loaded strictly from the final checkpoint. Both halves are encoded with gpAE's
`_encode_batched` (batch 4,096, float32, eval mode, no gradients), as in training. NB-VAE encodes
`layers['counts']` (posterior mean), CRPS encodes `X`.

Checks (written to the --report JSON; exit code 21 when one fails):
  every cell of each half lies in the cell types of interest, and every pair of half A clears the
  training filter (min_cells_per_ctpert); the final checkpoint and the checkpoint saved after the
  training steps hold the same network tensors; half A encoded here equals the run's latent (same
  cells in the same order, max |dZ| <= 1e-4 x s.d.); half B shares no cell with half A or with the
  run's latent.
Smoke mode (--smoke-n N --src <data object>): encode the first N cells of the data object with a
benchmark run's checkpoint and compare with its latent (tolerance 1e-3 x s.d., for CPU vs GPU).

Example:
  python -m analyses.heldout_ablation_budget.encode_halves --resolved run/resolved.yaml \
      --ckpt-final run/probe_loop_1/stats/iter_1/finetuned_model.pt \
      --ckpt-ae run/probe_loop_1/stats/iter_1/ae_model.pt \
      --pipeline-latent run/probe_loop_1/stats/iter_1/encoded_cells_<run>__all_iter1.h5ad \
      --run <run> --half A=split/<key>_half_a.h5ad --half B=split/<key>_half_b.h5ad \
      --out-dir encoded --report encoded/report.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import yaml
import anndata as ad
import pandas as pd


def md5_file(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(f"[encode_halves {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class NS(dict):
    """attribute access on a nested dict (what getattr(cfg.x, 'y', default) of the trainer
    needs)"""
    def __getattr__(self, k):
        if k in self:
            v = self[k]
            return NS(v) if isinstance(v, dict) else v
        raise AttributeError(k)


def load_resolved(path):
    """the trainer's `--cfg job --resolve` output: hardware lines (e.g. 'CUDA available: ...')
    precede the config; parse from the first top-level config key"""
    lines = open(path).read().split("\n")
    i = next(j for j, l in enumerate(lines) if l.startswith("project_name:"))
    return yaml.safe_load("\n".join(lines[i:]))


def build_model(cfg, input_dim, device):
    """the model construction of gpAE's trainer (gpae/scripts/train_gpae.py)"""
    from gpae.utils.utils import resolve_quantiles
    backbone = str(getattr(cfg.model, "backbone", "hurdle_crps"))
    hidden = cfg.model.hidden_units
    if backbone == "nb_vae":
        from gpae.models.nb_vae import NBVAE
        model = NBVAE(
            input_dim=input_dim,
            latent_dim=cfg.model.latent_dim,
            hidden_units=hidden,
            n_layers=int(getattr(cfg.model, "n_layers", 2)),
            beta_kl=float(getattr(cfg.model, "beta_kl", 1.0)),
            dropout=cfg.model.dropout,
            recon_weights=None,
            likelihood=str(getattr(cfg.model, "likelihood", "nb")),
            dispersion=str(getattr(cfg.model, "dispersion", "gene")),
            kl_warmup_iters=int(getattr(cfg.model, "kl_warmup_iters", 0)),
        ).to(device)
    else:
        from gpae.models.ae import AutoEncoder
        model = AutoEncoder(
            input_dim=input_dim,
            latent_dim=cfg.model.latent_dim,
            hidden_units=hidden,
            quantiles=resolve_quantiles(cfg.train_params),
            recon_strategy=getattr(cfg.train_params, "reconstruction", "sample"),
            beta=cfg.model.beta,
            recon_weights=None,
            dropout=cfg.model.dropout,
            lib_size_conditioning=bool(getattr(cfg.model, "lib_size_conditioning", False)),
        ).to(device)
    return model, backbone


def load_state(path, device):
    ck = torch.load(path, map_location=device)
    return ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck


def compare_states(a, b):
    diff, only = [], sorted(set(a) ^ set(b))
    for k in sorted(set(a) & set(b)):
        ta, tb = a[k], b[k]
        if not (isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor)):
            continue
        if ta.shape != tb.shape or not torch.equal(ta.cpu(), tb.cpu()):
            diff.append(k)
    return diff, only


def encode_matrix(model, backbone, A, device):
    from gpae.utils.utils import _encode_batched
    X = A.layers["counts"] if backbone == "nb_vae" else A.X
    return _encode_batched(model, X, device)


def compare_latent(Z, names, lat_path, n=None, tol=1e-4):
    L = ad.read_h5ad(lat_path)
    ln = np.asarray(L.obs_names.astype(str))
    Zp = np.asarray(L.X.toarray() if hasattr(L.X, "toarray") else L.X, dtype=np.float32)
    if n is not None:
        ln, Zp = ln[:n], Zp[:n]
    same_names = len(ln) == len(names) and np.array_equal(ln, names)
    res = {"pipeline_latent": lat_path, "n_pipeline": int(L.n_obs), "n_compared": int(len(names)),
           "same_obs_order": bool(same_names)}
    if same_names:
        d = np.abs(Z.astype(np.float64) - Zp.astype(np.float64))
        sd = float(Zp.astype(np.float64).std())
        corr = [np.corrcoef(Z[:, j], Zp[:, j])[0, 1] for j in range(Z.shape[1])
                if Zp[:, j].std() > 0]
        res.update({"max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                    "sd_Z": sd, "rel_max_diff": float(d.max() / sd) if sd > 0 else float("nan"),
                    "bitwise_equal": bool(np.array_equal(Z, Zp)),
                    "min_dim_corr": float(np.min(corr))})
        res["pass"] = bool(res["rel_max_diff"] <= tol)
    else:
        res["pass"] = False
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--resolved", required=True,
                    help="the run's resolved job config (--cfg job --resolve output)")
    ap.add_argument("--ckpt-final", required=True)
    ap.add_argument("--ckpt-ae", required=True)
    ap.add_argument("--pipeline-latent", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--half", action="append", default=[], help="A=<h5ad> / B=<h5ad>")
    ap.add_argument("--out-dir")
    ap.add_argument("--report", required=True)
    ap.add_argument("--smoke-n", type=int)
    ap.add_argument("--src", help="smoke mode: the data object the benchmark run trained on")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    t0 = time.time()
    rep = {"run": a.run, "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "guards": {}, "fail": []}
    import gpae
    rep["gpae"] = os.path.dirname(os.path.abspath(gpae.__file__))
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    rep["device"] = str(device) + (f" {torch.cuda.get_device_name(0)}" if device.type == "cuda"
                                   else "")
    cfg = NS(load_resolved(a.resolved))
    ctc, pc = cfg["cell_type_column"], cfg["data"]["perturbation_column"]
    ctrl = cfg["control_condition"]
    cts = list(cfg["cell_types_of_interest"])
    min_cells = int(cfg["probe"]["min_cells_per_ctpert"])
    if cfg.get("features", "all") != "all":
        rep["fail"].append("G0 features != 'all' (not supported here)")

    # ---- checkpoints (G1)
    sf, sa = load_state(a.ckpt_final, "cpu"), load_state(a.ckpt_ae, "cpu")
    d1, o1 = compare_states(sf, sa)
    net_diff = [k for k in d1 + o1 if "recon_weight" not in k]
    rep["guards"]["G1_final_eq_ae"] = {"differing_keys": d1, "keys_in_one_only": o1,
                                       "pass": not net_diff, "md5_final": md5_file(a.ckpt_final),
                                       "md5_ae": md5_file(a.ckpt_ae)}
    if net_diff:
        rep["fail"].append(f"G1 finetuned_model.pt and ae_model.pt differ in network tensors: "
                           f"{net_diff[:6]}")

    jobs = [("SMOKE", a.src)] if a.smoke_n else [tuple(h.split("=", 1)) for h in a.half]
    names_seen = {}
    model = None
    for hh, path in jobs:
        tt = time.time()
        log(f"half {hh}: reading {path}")
        A = ad.read_h5ad(path)
        if a.smoke_n:
            A = A[:a.smoke_n].copy()
        names = np.asarray(A.obs_names.astype(str))
        outside = int((~A.obs[ctc].astype(str).isin(cts)).sum())
        info = {"file": path, "md5": None if a.smoke_n else md5_file(path), "n_cells": int(A.n_obs),
                "n_genes": int(A.n_vars), "cells_outside_cts": outside}
        if outside:
            rep["fail"].append(f"G0 half {hh}: {outside} cells outside the cell types of "
                               f"interest")
        if hh == "A":   # the training filter must have kept every cell of half A
            o = A.obs[[ctc, pc]].astype(str)
            n = o[o[pc] != ctrl].groupby([ctc, pc]).size()
            info["n_pairs"], info["min_cells_pair"] = int(len(n)), int(n.min())
            if int(n.min()) < min_cells:
                rep["fail"].append(f"G0 half A has a pair with {int(n.min())} < {min_cells} cells")
        if model is None:
            model, backbone = build_model(cfg, A.n_vars, device)
            miss = model.load_state_dict({k: v.to(device) for k, v in sf.items()}, strict=True)
            rep["backbone"] = backbone
            rep["load_state_dict"] = str(miss)
        Z = encode_matrix(model, backbone, A, device).astype(np.float32)
        info["latent_shape"] = list(Z.shape)
        info["finite"] = bool(np.isfinite(Z).all())
        if not info["finite"]:
            rep["fail"].append(f"half {hh}: non-finite latent values")
        if hh in ("A", "SMOKE"):
            c = compare_latent(Z, names, a.pipeline_latent, n=a.smoke_n,
                               tol=1e-3 if a.smoke_n else 1e-4)
            rep["guards"][f"G2_half{hh}_eq_pipeline"] = c
            if not c["pass"]:
                rep["fail"].append(f"G2 half {hh} encoding != pipeline latent ({c})")
        names_seen[hh] = set(names)
        if a.out_dir and not a.smoke_n:
            os.makedirs(a.out_dir, exist_ok=True)
            out = os.path.join(a.out_dir, f"encoded_cells_{a.run}__half{hh}.h5ad")
            if os.path.exists(out):
                sys.exit(f"FATAL: {out} exists -- refusing to overwrite")
            E = ad.AnnData(X=Z, obs=A.obs.copy(),
                           var=pd.DataFrame(index=[f"LD{i + 1}" for i in range(Z.shape[1])]))
            E.uns["encode_halves"] = {
                "run": a.run, "half": hh, "half_file": os.path.basename(path),
                "half_md5": info["md5"], "checkpoint": a.ckpt_final,
                "checkpoint_md5": rep["guards"]["G1_final_eq_ae"]["md5_final"],
                "encoder": "gpae.utils.utils._encode_batched (batch 4096, eval, no_grad)",
                "backbone": backbone, "device": rep["device"]}
            E.write_h5ad(out)
            info["out"] = out
            info["out_md5"] = md5_file(out)
            log(f"wrote {out} ({Z.shape}) md5 {info['out_md5']}")
        info["seconds"] = round(time.time() - tt, 1)
        rep["guards"][f"half{hh}"] = info
        del A
    if "A" in names_seen and "B" in names_seen:
        ov = len(names_seen["A"] & names_seen["B"])
        L = ad.read_h5ad(a.pipeline_latent, backed="r")
        ovt = len(names_seen["B"] & set(np.asarray(L.obs_names.astype(str))))
        L.file.close()
        rep["guards"]["G3_disjoint"] = {"A_and_B": ov, "B_and_training_latent": ovt,
                                        "pass": ov == 0 and ovt == 0}
        if ov or ovt:
            rep["fail"].append(f"G3 half B overlaps half A ({ov}) or the training latent "
                               f"({ovt})")
    rep["seconds"] = round(time.time() - t0, 1)
    rep["pass"] = not rep["fail"]
    json.dump(rep, open(a.report, "w"), indent=2, default=str)
    log(f"report {a.report}: {'PASS' if rep['pass'] else 'FAIL ' + '; '.join(rep['fail'])}")
    for k, v in rep["guards"].items():
        if k.startswith("G2"):
            log(f"{k}: same order {v.get('same_obs_order')} bitwise {v.get('bitwise_equal')} "
                f"max|dZ| {v.get('max_abs_diff')} rel {v.get('rel_max_diff')} min dim corr "
                f"{v.get('min_dim_corr')}")
    sys.exit(0 if rep["pass"] else 21)


if __name__ == "__main__":
    main()
