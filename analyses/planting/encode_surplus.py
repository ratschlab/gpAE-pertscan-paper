#!/usr/bin/env python
"""Planting design, step 2: encode the surplus controls with a trained gpAE run's model.

gpAE's nnNU classifiers work on the latent of every cell after the run's single training stage (the
iteration-1 model, <run>/probe_loop_1/stats/iter_1/ae_model.pt). The surplus controls that the
planting adds to the arms are not in the run's data, so this script encodes them with the same
checkpoint, model class and gpAE's batched encoder (on .X for gpAE-CRPS, on layers['counts'] for
gpAE-NB). The model arguments must be those of the run's config (<run>/.hydra/config.yaml); the
defaults below are not those of any one run.

Check: the extract's cells from the model input (comparison controls and the selected pairs'
perturbed cells) are encoded too and compared with the run's stored latent. A CPU encode agrees
with it to float tolerance, not exactly; the largest difference is reported.

Inputs: --expr (expr.h5ad of prepare_arms.py; obs 'group' is pert, ctrl_comparison or surplus,
obs 'source' is frozen for cells from the model input and base for surplus controls), --ckpt and
--latent (the run's iteration-1 model and stored latent, as in the example). Outputs (refuses to
overwrite): --out (npz: obs_names and Z of the surplus controls, and the re-encoded check cells)
and <out>_anchor.json (the check).

Example (Replogle essential, gpAE-NB; beta-kl and kl-warmup from the run's config):
    python analyses/planting/encode_surplus.py --expr planting/k562/design/expr.h5ad \\
        --backbone nb --ckpt <run>/probe_loop_1/stats/iter_1/ae_model.pt \\
        --latent <run>/probe_loop_1/stats/iter_1/encoded_cells_<run>__all_iter1.h5ad \\
        --out planting/k562/surplus_latent_nb.npz --dropout 0.1 --n-layers 2 \\
        --beta-kl 0.0711 --kl-warmup 1800
"""
import argparse
import hashlib
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import torch

from gpae.utils.utils import _encode_batched, resolve_quantiles
from gpae.models.ae import AutoEncoder


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class _TP:  # minimal train_params for resolve_quantiles
    def __init__(self, depth):
        self.quantile_depth = depth


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--expr", required=True)
    ap.add_argument("--backbone", required=True, choices=["crps", "nb"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for torch")
    # the run's model config (<run>/.hydra/config.yaml)
    ap.add_argument("--latent-dim", type=int, default=50)
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    ap.add_argument("--dropout", type=float, required=True)
    ap.add_argument("--beta", type=float, default=0.01)              # crps
    ap.add_argument("--quantile-depth", type=int, default=5)         # crps
    ap.add_argument("--lib-cond", type=int, default=1)               # crps
    ap.add_argument("--n-layers", type=int, default=2)               # nb
    ap.add_argument("--beta-kl", type=float, default=1.0)            # nb
    ap.add_argument("--kl-warmup", type=int, default=0)              # nb
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    torch.set_num_threads(a.threads)
    t0 = time.time()
    E = ad.read_h5ad(a.expr)
    G = E.n_vars
    dev = torch.device("cpu")
    if a.backbone == "nb":
        from gpae.models.nb_vae import NBVAE
        model = NBVAE(input_dim=G, latent_dim=a.latent_dim, hidden_units=list(a.hidden),
                      n_layers=a.n_layers, beta_kl=a.beta_kl, dropout=a.dropout, recon_weights=None,
                      likelihood="nb", dispersion="gene", kl_warmup_iters=a.kl_warmup).to(dev)
        src = E.layers["counts"]
    else:
        model = AutoEncoder(input_dim=G, latent_dim=a.latent_dim, hidden_units=list(a.hidden),
                            quantiles=resolve_quantiles(_TP(a.quantile_depth)),
                            recon_strategy="sample", beta=a.beta, recon_weights=None,
                            dropout=a.dropout, lib_size_conditioning=bool(a.lib_cond)).to(dev)
        src = E.X
    st = torch.load(a.ckpt, map_location=dev, weights_only=False)
    missing = model.load_state_dict(st["model_state"], strict=True)
    print("state dict loaded strictly:", missing, flush=True)
    Z = _encode_batched(model, src, dev)
    print(f"encoded {Z.shape} in {time.time() - t0:.0f}s", flush=True)

    lat = ad.read_h5ad(a.latent, backed="r")
    fro = np.flatnonzero(E.obs["source"].values == "frozen")
    loc = lat.obs_names.get_indexer(E.obs_names[fro])
    if (loc < 0).any():
        sys.exit("FATAL: frozen cells of the extract are missing from the stored latent")
    order = np.argsort(loc)
    Zref = np.empty((len(fro), Z.shape[1]), dtype=np.float32)
    Zref[order] = np.asarray(lat[loc[order]].X)
    d = np.abs(Z[fro].astype(np.float64) - Zref.astype(np.float64))
    sd = float(np.asarray(lat.X).std(axis=0).mean()) if lat.n_obs < 400000 else float("nan")
    res = {"ckpt": a.ckpt, "ckpt_md5": md5(a.ckpt), "latent": a.latent, "latent_md5": md5(a.latent),
           "expr": a.expr, "expr_md5": md5(a.expr), "backbone": a.backbone,
           "n_anchor_cells": int(len(fro)), "anchor_max_abs": float(d.max()),
           "anchor_mean_abs": float(d.mean()), "anchor_frac_equal": float((d == 0).mean()),
           "latent_std_mean_all_cells": sd,
           "anchor_max_abs_over_std": float(d.max() / sd) if sd == sd else None,
           "torch": torch.__version__, "args": vars(a)}
    print(json.dumps(res, indent=1), flush=True)
    sur = np.flatnonzero(E.obs["group"].values == "surplus")
    np.savez_compressed(a.out, obs_names=np.asarray(E.obs_names[sur], dtype=str),
                        Z=Z[sur].astype(np.float32),
                        anchor_obs_names=np.asarray(E.obs_names[fro], dtype=str),
                        Z_anchor=Z[fro].astype(np.float32))
    with open(a.out.replace(".npz", "_anchor.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
