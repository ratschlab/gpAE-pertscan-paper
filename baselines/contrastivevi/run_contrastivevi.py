"""ContrastiveVI baseline: train ContrastiveVI on a model-input file and write its salient latent.

Uses scvi.external.ContrastiveVI (scvi-tools 1.3.3; needs a GPU) on the raw counts
(layers['counts']) of the chosen cell types, with the control cells as background set and all
other cells as target set: 512 hidden units, two layers, 50 salient and 50 background dimensions,
batch size 128, learning rate 1e-3 and scVI's default number of epochs,
min(round(20,000 / n_cells x 400), 400), without early stopping. --train-all trains on every cell
(ContrastiveVI holds out its own validation split). Unless --skip-recon is given, one sampled ZINB
reconstruction of every cell is then drawn. An existing model folder is reused if its
provenance.json matches this call (otherwise the run stops, unless --ignore-provenance is given);
a new model replaces an existing latent only with --overwrite.

Input: --data, an h5ad with raw counts in layers['counts'] and the obs columns named by
--cell-type-column and --perturbation-column. Outputs, in <out-base>/<run-prefix>_seed<seed>/,
with <run> = <run-prefix>_cvi_seed<seed>:
  <run>_latent.h5ad          salient latent (X), obs copied, obsm X_salient and X_background
  <run>_model/               the trained model and its provenance.json
  <run>_orig_recon_RAW.h5ad  every cell twice (obs 'status': original, reconstructed), raw counts

Example (Frangieh, seed 2):
  python baselines/contrastivevi/run_contrastivevi.py --seed 2 --train-all --skip-recon \\
      --data data/frangieh_model_input.h5ad --out-base runs/contrastivevi \\
      --run-prefix frangieh --cell-type-column cell_type --cell-types untreated IFNg coculture \\
      --perturbation-column perturbation --control-condition control
"""
import argparse, os, random, gc, json
import numpy as np
import scanpy as sc
import anndata as ad
import scvi
import torch
from scipy import sparse
from scvi.external import ContrastiveVI


@torch.no_grad()
def sample_cvi_recon(model, adata, batch_size=512):
    """SAMPLED ZINB reconstruction from native ContrastiveVI (module.sample() raises
    NotImplementedError): decode z+s via _generic_generative ->
    ZeroInflatedNegativeBinomial(px_rate, px_r, px_dropout).sample(). Per batch, into a sparse
    CSR matrix, so memory stays bounded."""
    from scvi.distributions import ZeroInflatedNegativeBinomial
    from scvi import REGISTRY_KEYS
    va = model._validate_anndata(adata)
    dl = model._make_data_loader(adata=va, batch_size=batch_size, shuffle=False)
    dev = next(model.module.parameters()).device
    chunks = []
    for tensors in dl:
        x = tensors[REGISTRY_KEYS.X_KEY].to(dev)
        bidx = tensors[REGISTRY_KEYS.BATCH_KEY].to(dev)
        inf = model.module._generic_inference(x=x, batch_index=bidx, n_samples=1)
        gen = model.module._generic_generative(z=inf["z"], s=inf["s"], library=inf["library"],
                                               batch_index=bidx)
        d = ZeroInflatedNegativeBinomial(mu=gen["px_rate"], theta=gen["px_r"],
                                         zi_logits=gen["px_dropout"])
        chunks.append(sparse.csr_matrix(d.sample().cpu().numpy().astype("float32")))
    return sparse.vstack(chunks).tocsr()


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", required=True, help="h5ad with raw counts in layers['counts']")
    ap.add_argument("--out-base", required=True,
                    help="output folder; the run writes into <out-base>/<run-prefix>_seed<seed>/")
    ap.add_argument("--recon-batch", type=int, default=512)
    ap.add_argument("--train-all", action="store_true",
                    help="train on ALL cells (skip the train_split filter); CVI still holds out "
                         "its own internal validation split")
    # The default dataset wiring is Shi's; every other dataset passes its own.
    ap.add_argument("--cell-type-column", default="predicted_group")
    ap.add_argument("--cell-types", nargs="+",
                    default=["005 L4-5 IT CTX Glut", "052 Pvalb Gaba", "151 TH Prkcd Grin2c Glut"])
    ap.add_argument("--perturbation-column", default="gene_target")
    ap.add_argument("--control-condition", default="Non_target")
    ap.add_argument("--run-prefix", default="contrastivevi",
                    help="dataset tag: run_name becomes <prefix>_cvi_seed<seed>, output dir "
                         "<out-base>/<prefix>_seed<seed>")
    # Both default off = refuse; see the module docstring.
    ap.add_argument("--overwrite", action="store_true",
                    help="when a NEW model is trained, replace an existing <run>_latent.h5ad")
    ap.add_argument("--ignore-provenance", action="store_true",
                    help="reuse an existing model even if its provenance.json differs from this "
                         "call")
    ap.add_argument("--skip-recon", action="store_true",
                    help="write the latent and stop; no reconstruction is drawn")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    seed = args.seed

    run_name = f"{args.run_prefix}_cvi_seed{seed}"
    output_dir = os.path.join(args.out_base, f"{args.run_prefix}_seed{seed}")
    _model_path = os.path.join(output_dir, f"{run_name}_model")
    _latent_path = os.path.join(output_dir, f"{run_name}_latent.h5ad")
    _sidecar = os.path.join(_model_path, "provenance.json")
    tag = f"[cvi seed{seed}]"
    provenance = {"data": os.path.abspath(args.data), "data_bytes": int(os.path.getsize(args.data)),
                  "train_all": bool(args.train_all), "cell_type_column": args.cell_type_column,
                  "cell_types": sorted(args.cell_types),
                  "perturbation_column": args.perturbation_column,
                  "control_condition": args.control_condition, "seed": int(seed)}

    def check_saved_provenance(saved, current):
        """Exit 1 naming every field of `current` the reused model was NOT trained with (a WARNING
        instead under --ignore-provenance). Returns True when everything matches."""
        bad = [k for k in current if saved.get(k) != current[k]]
        if not bad:
            return True
        diff = "; ".join(f"{k}: model={saved.get(k)!r} now={current[k]!r}" for k in bad)
        if not args.ignore_provenance:
            raise SystemExit(f"{tag} refusing to reuse {_model_path}: it was trained with "
                             f"different {', '.join(bad)} ({diff}). Move it away to retrain, or "
                             f"pass --ignore-provenance to reuse it anyway.")
        print(f"{tag} !!! WARNING --ignore-provenance: reusing a model trained with different "
              f"{diff}", flush=True)
        return False

    # Fail fast, before the (large) h5ad is read.
    saved_prov, model_status = None, "trained"
    if os.path.exists(_model_path):
        if os.path.exists(_sidecar):
            with open(_sidecar) as f:
                saved_prov = json.load(f)
            model_status = ("reused:verified" if check_saved_provenance(saved_prov, provenance)
                            else "reused:MISMATCH-ignored")
        else:
            model_status = "reused:legacy-unverified"
            print(f"{tag} !!! WARNING: reusing {_model_path}, which has NO provenance.json. What "
                  f"data/cells/seed it was trained on is UNVERIFIED; if in "
                  f"doubt, move it away and retrain.", flush=True)
    elif os.path.exists(_latent_path) and not args.overwrite:
        raise SystemExit(f"{tag} refusing to train a new model: {_latent_path} already exists and "
                         f"its model is gone. Move it away, or pass --overwrite to replace it.")
    os.makedirs(output_dir, exist_ok=True)

    scvi.settings.seed = seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    cell_type_column = args.cell_type_column
    cell_types_of_interest = list(args.cell_types)
    control_condition = args.control_condition
    perturbation_column = args.perturbation_column
    print(f"[cvi seed{seed}] cuda={torch.cuda.is_available()} data={args.data} out={output_dir}",
          flush=True)

    adata = sc.read_h5ad(args.data)
    adata.X = adata.layers['counts']
    print(f"[cvi seed{seed}] loaded {adata.shape}", flush=True)
    adata_ct = adata[adata.obs[cell_type_column].isin(cell_types_of_interest)].copy()
    del adata; gc.collect()
    adata_filtered = adata_ct[adata_ct.obs[perturbation_column] != 'nan'].copy()
    perturbations = adata_filtered.obs[perturbation_column].unique().tolist()
    del adata_filtered; gc.collect()
    pert_adata = adata_ct[adata_ct.obs[perturbation_column].isin(perturbations)].copy()
    del adata_ct; gc.collect()
    if args.train_all:
        train_adata = pert_adata
        print(f"[cvi seed{seed}] --train-all: handing CVI ALL {pert_adata.n_obs} cells", flush=True)
    else:
        train_adata = pert_adata[pert_adata.obs['train_split'] == 'train'].copy()

    background_indices = np.where(train_adata.obs[perturbation_column]
                                  == control_condition)[0].tolist()
    target_indices = np.where(train_adata.obs[perturbation_column]
                              != control_condition)[0].tolist()
    print(f"[cvi seed{seed}] pert={pert_adata.n_obs} train={train_adata.n_obs} "
          f"bg(control)={len(background_indices)} tg(pert)={len(target_indices)}", flush=True)
    provenance["n_train_cells"] = int(train_adata.n_obs)
    if saved_prov is not None and not check_saved_provenance(
            saved_prov, {"n_train_cells": provenance["n_train_cells"]}):
        model_status = "reused:MISMATCH-ignored"
    # = scvi's heuristic for max_epochs=None
    _max_ep = max(min(round(20000 / train_adata.n_obs * 400), 400), 1)
    print(f"[provenance] seed={seed} arm=cvi data={provenance['data']} "
          f"n_train_cells={train_adata.n_obs} train_all={args.train_all} likelihood=zinb "
          f"max_epochs={_max_ep} model={model_status}", flush=True)

    ContrastiveVI.setup_anndata(train_adata, layer="counts")
    if os.path.exists(_model_path):
        print(f"[cvi seed{seed}] loading existing model (skip training, resample recon): "
              f"{_model_path}", flush=True)
        model = ContrastiveVI.load(_model_path, adata=train_adata)
    else:
        model = ContrastiveVI(train_adata, n_hidden=512, n_background_latent=50,
                              n_salient_latent=50, n_layers=2)
        model.train(
            background_indices=background_indices,
            target_indices=target_indices,
            max_epochs=None,   # scVI's size heuristic
            batch_size=128,
            accelerator="gpu",
            devices=1,
            early_stopping=False,   # the same number of epochs for every seed
            early_stopping_patience=20,
            plan_kwargs={"lr": 0.001},
        )
        model.save(_model_path, overwrite=True)
        with open(_sidecar, "w") as f:   # what this model was trained on; checked on every reuse
            json.dump(provenance, f, indent=1)
    del train_adata; gc.collect()
    print(f"[cvi seed{seed}] training done, model saved", flush=True)

    # ===== Latent: salient = X; background in obsm (every cell), saved first =====
    salient = model.get_latent_representation(pert_adata, representation_kind="salient")
    background = model.get_latent_representation(pert_adata, representation_kind="background")
    enc = sc.AnnData(X=np.asarray(salient), obs=pert_adata.obs.copy())
    enc.var_names = [f"latent_{i}" for i in range(salient.shape[1])]
    enc.obsm["X_salient"] = np.asarray(salient)
    enc.obsm["X_background"] = np.asarray(background)
    enc.uns["provenance"] = dict(provenance, arm="cvi", likelihood="zinb", max_epochs=_max_ep,
                                 model=model_status)
    enc.write(_latent_path)
    print(f"[cvi seed{seed}] latent saved: {run_name}_latent.h5ad  ({salient.shape})", flush=True)
    del enc, salient, background; gc.collect()
    if args.skip_recon:   # latent only (the latent scoring never reads the reconstruction)
        print(f"[cvi seed{seed}] --skip-recon: latent written, reconstruction NOT drawn. DONE.",
              flush=True)
        raise SystemExit(0)

    # ===== Reconstruction: SAMPLED ZINB counts, per batch into a sparse matrix =====
    rec = sample_cvi_recon(model, pert_adata, batch_size=args.recon_batch)
    if 'counts' in pert_adata.layers:
        del pert_adata.layers['counts']; gc.collect()
    recon_adata = pert_adata.copy(); recon_adata.X = rec
    recon_adata.obs["status"] = "reconstructed"
    orig_adata = pert_adata.copy(); orig_adata.obs["status"] = "original"   # X = raw counts
    del pert_adata, rec; gc.collect()
    combined = ad.concat([orig_adata, recon_adata], join="outer", label="status",
                         keys=["original", "reconstructed"])
    del orig_adata, recon_adata; gc.collect()
    combined.write_h5ad(os.path.join(output_dir, f"{run_name}_orig_recon_RAW.h5ad"))
    print(f"[cvi seed{seed}] SAMPLED orig+recon saved (normalize before recon benchmark): "
          f"{run_name}_orig_recon_RAW.h5ad", flush=True)


if __name__ == "__main__":
    main()
