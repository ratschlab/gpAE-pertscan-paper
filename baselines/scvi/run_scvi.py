"""scVI baseline: train scVI on a model-input file and write its latent (and reconstruction).

Trains scvi-tools' SCVI (n_latent 50, n_hidden 512, two layers, learning rate 1e-3, batch size
256) on the raw counts of the chosen cell types and writes the latent of every cell. Four arms:

    arm   likelihood   max_epochs        early stopping
    A1    NB           scVI's default    no              -> scVI-NB
    A2    ZINB         scVI's default    no              -> scVI-ZINB
    A3    NB           400               scVI's default  -> early-stopped scVI-NB
    A4    ZINB         400               scVI's default

scVI's default number of epochs is min(round(20,000 / n_cells x 400), 400); --max-epochs
overrides it. --train-all trains on every cell (scVI holds out its own 10% for validation).
Unless --skip-recon is given, one reconstruction of every cell is then sampled, with z drawn from
q(z|x) or set to its mean (--recon-latent mean); --recon-only writes only the reconstruction,
from the model a --skip-recon run saved.

Outputs, in <out-base>/<run>/ with <run> = <run-prefix>_<arm>: <run>_scvi_latent.h5ad (latent of
every cell, obs copied; uns records the arm, epochs run, likelihood, KL settings and seed),
<run>_scvi_model/ and <run>_scvi_orig_recon_RAW.h5ad (every cell twice, obs 'status' original or
reconstructed, raw counts; *_zmean.h5ad for --recon-latent mean). A training run replaces an
existing latent or model only with --overwrite, so give every seed its own --run-prefix.

Example (Replogle essential, scVI-NB, seed 1):
  python baselines/scvi/run_scvi.py --arm A1 --train-all --skip-recon --seed 1 \\
      --data data/replogle_essential_model_input.h5ad --out-base runs/scvi \\
      --run-prefix replogle_essential_scvi_nb_seed1 --cell-type-column cell_type \\
      --cell-types K562 --perturbation-column perturbation --control-condition control
"""
import argparse, os, random, gc
import numpy as np
import scanpy as sc
import anndata as ad
import scvi
import torch
from scipy import sparse

ARMS = {  # arm -> (max_epochs, early_stopping, likelihood)
    "A1": (None, False, "nb"),
    "A2": (None, False, "zinb"),
    "A3": (400,  True,  "nb"),
    "A4": (400,  True,  "zinb"),
}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=42)
    # (%% because argparse %-formats help texts)
    ap.add_argument("--train-all", action="store_true",
                    help="train on ALL cells (skip the train_split filter); scVI still "
                         "holds out its own internal 10%% for validation")
    ap.add_argument("--data", required=True,
                    help="h5ad with raw counts in layers['counts']")
    ap.add_argument("--out-base", required=True,
                    help="output folder; the run writes into <out-base>/<run-prefix>_<arm>/")
    ap.add_argument("--recon-chunk", type=int, default=20000)
    ap.add_argument("--skip-recon", action="store_true",
                    help="write the latent and stop; reconstruct in a separate job")
    ap.add_argument("--recon-only", action="store_true",
                    help="do NOT train: load the saved model of a previous run of this arm and "
                         "write only the sampled reconstruction (pass the same data/split/naming "
                         "flags)")
    ap.add_argument("--recon-latent", default="sampled", choices=["sampled", "mean"],
                    help="reconstruction readout: 'sampled' = scVI's "
                         "posterior_predictive_sample (z ~ q(z|x), then x ~ p(x|z)); 'mean' = "
                         "decode the posterior mean qz.loc, then ONE draw from p(x|z) (gpAE-NB's "
                         "readout), written to <run>_scvi_orig_recon_RAW_zmean.h5ad")
    # The default dataset wiring is Shi's; every other dataset passes its own.
    ap.add_argument("--cell-type-column", default="predicted_group")
    ap.add_argument("--cell-types", nargs="+",
                    default=["005 L4-5 IT CTX Glut", "052 Pvalb Gaba", "151 TH Prkcd Grin2c Glut"])
    ap.add_argument("--perturbation-column", default="gene_target")
    ap.add_argument("--control-condition", default="Non_target")
    ap.add_argument("--n-latent", type=int, default=50)
    ap.add_argument("--max-kl-weight", type=float, default=None,
                    help="maximum KL weight; omit for scVI's library default of 1.0")
    ap.add_argument("--run-prefix", default="scvi",
                    help="output dir/file prefix; run_name becomes <prefix>_<arm>")
    ap.add_argument("--max-epochs", type=int, default=None,
                    help="override the arm's max_epochs (budget matching). Cell-updates, not "
                         "epochs, is the scale-free quantity: epochs = target_cell_updates / "
                         "n_train")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-epochs-kl-warmup", type=int, default=None,
                    help="scVI ramps KL over 400 epochs by default and may never finish the "
                         "ramp, so matching --max-kl-weight alone does NOT match the EFFECTIVE KL "
                         "weight; set this to match the schedule as well")
    ap.add_argument("--overwrite", action="store_true",
                    help="training only: replace an existing <run>_scvi_latent.h5ad / "
                         "<run>_scvi_model. Default: refuse, so one seed cannot overwrite another")
    return ap


# ---- reconstruction: RAW sampled counts, row-chunked -> sparse ----
@torch.inference_mode()
def zmean_posterior_predictive_sample(model, adata):
    """scvi's posterior_predictive_sample(adata, n_samples=1) with ONE change: z = qz.loc.

    Follows RNASeqMixin.posterior_predictive_sample and VAE.sample of scvi-tools 1.3.3 (the same
    data loader and generative kwargs, each cell with its own batch), but runs forward's two
    halves by hand so that z can be swapped between them:
      inference(**_get_inference_input(tensors))      -> qz, library
      z := z_transformation(qz.loc)                   the posterior MEAN instead of a draw
      generative(**_get_generative_input(tensors, .)) -> px (NB / ZINB / ...), ONE px.sample()
    The module's own input builders keep the covariates and the size-factor branch identical to
    the sampled path; the Poisson rate clamp of VAE.sample is kept. Returns a dense
    (n_obs, n_vars) float32 array of integer counts, in adata's row order.
    """
    from scvi.module._constants import MODULE_KEYS

    module = model.module
    adata = model._validate_anndata(adata)
    dataloader = model._make_data_loader(adata=adata, indices=None, batch_size=None)
    generative_kwargs = model._get_transform_batch_gen_kwargs(None)
    out = []
    for tensors in dataloader:
        inference_outputs = module.inference(**module._get_inference_input(tensors))
        qz = inference_outputs[MODULE_KEYS.QZ_KEY]
        inference_outputs = dict(inference_outputs)
        inference_outputs[MODULE_KEYS.Z_KEY] = module.z_encoder.z_transformation(qz.loc)
        generative_outputs = module.generative(
            **module._get_generative_input(tensors, inference_outputs), **generative_kwargs)
        dist = generative_outputs[MODULE_KEYS.PX_KEY]
        if module.gene_likelihood == "poisson":   # as VAE.sample
            from scvi.distributions import Poisson
            rate = dist.rate.to("cpu") if module.device.type == "mps" else dist.rate
            dist = Poisson(torch.clamp(rate, max=1e8))
        out.append(dist.sample().cpu())
    return torch.cat(out, dim=0).numpy()


def chunked_pps(model, adata, chunk, latent="sampled", tag="[scvi]"):
    """One sampled reconstruction of every cell, `chunk` rows at a time, as a sparse CSR matrix.
    `tag` only labels the progress lines."""
    n = adata.n_obs
    parts = []
    for i in range(0, n, chunk):
        sub = adata[i:i + chunk].copy()
        if latent == "sampled":   # scVI's own posterior predictive: z ~ q(z|x)
            s = model.posterior_predictive_sample(sub, n_samples=1)
        else:                     # z = posterior mean qz.loc, then one draw from p(x|z)
            s = zmean_posterior_predictive_sample(model, sub)
        s = np.asarray(s.todense()) if hasattr(s, "todense") else np.asarray(s)
        if s.ndim == 3:
            s = s[:, :, 0]
        parts.append(sparse.csr_matrix(s))
        del sub, s
        if (i // chunk) % 5 == 0:
            gc.collect()
            print(f"  {tag} pps{'' if latent == 'sampled' else '[z=mean]'} "
                  f"{min(i + chunk, n)}/{n}", flush=True)
    return sparse.vstack(parts).tocsr()


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.recon_only and args.skip_recon:
        ap.error("--recon-only and --skip-recon are mutually exclusive")
    if args.recon_only and args.overwrite:
        ap.error("--overwrite applies to training only; --recon-only never overwrites anything")
    if args.skip_recon and args.recon_latent != "sampled":
        ap.error("--recon-latent mean has no effect with --skip-recon (no reconstruction is "
                 "written); pass it to the --recon-only job instead")

    max_epochs, early_stopping, likelihood = ARMS[args.arm]
    if args.max_epochs is not None:                    # budget matching overrides the arm's value
        max_epochs = int(args.max_epochs)
    seed = args.seed
    run_name = f"{args.run_prefix}_{args.arm}"
    output_dir = os.path.join(args.out_base, run_name)
    tag = f"[scvi {args.arm}]"
    model_dir = os.path.join(output_dir, f"{run_name}_scvi_model")
    # the readout is in the file name, so the two readouts never overwrite each other
    _recon_suffix = "" if args.recon_latent == "sampled" else "_zmean"
    recon_path = os.path.join(output_dir, f"{run_name}_scvi_orig_recon_RAW{_recon_suffix}.h5ad")
    latent_path = os.path.join(output_dir, f"{run_name}_scvi_latent.h5ad")
    if args.recon_only:   # fail fast, before the (large) h5ad is read
        if not os.path.isdir(model_dir):
            raise SystemExit(f"{tag} --recon-only: no saved model at {model_dir} -- train this arm "
                             f"first, or pass the same --arm/--out-base/--run-prefix as its run")
        if os.path.exists(recon_path):
            raise SystemExit(f"{tag} --recon-only: refusing to overwrite existing {recon_path}")
    elif not args.overwrite:   # training: never replace another run's model/latent silently
        _taken = [p for p in (latent_path, model_dir) if os.path.exists(p)]
        if _taken:
            raise SystemExit(f"{tag} refusing to train: {' and '.join(_taken)} already exist(s). "
                             f"run_name '{run_name}' has no seed in it, so this is another run's "
                             f"output (e.g. seed 42's). Give this run its own --run-prefix (e.g. "
                             f"{args.run_prefix}_s{args.seed}), or pass --overwrite to replace it.")
    os.makedirs(output_dir, exist_ok=True)

    scvi.settings.seed = seed
    np.random.seed(seed); torch.manual_seed(seed); random.seed(seed)

    cell_type_column = args.cell_type_column
    cell_types_of_interest = list(args.cell_types)
    control_condition, perturbation_column = args.control_condition, args.perturbation_column
    latent_dim = args.n_latent

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{tag} device={device} likelihood={likelihood} max_epochs={max_epochs} "
          f"early_stopping={early_stopping} train_all={args.train_all}", flush=True)
    print(f"{tag} data={args.data}", flush=True)
    if args.recon_only:
        print(f"{tag} --recon-only: NO training; loading {model_dir} -> {recon_path}", flush=True)

    adata = sc.read_h5ad(args.data)
    adata.X = adata.layers['counts']
    print(f"{tag} loaded {adata.shape}", flush=True)
    adata_ct = adata[adata.obs[cell_type_column].isin(cell_types_of_interest)].copy()
    del adata; gc.collect()
    adata_filtered = adata_ct[adata_ct.obs[perturbation_column] != 'nan'].copy()
    perturbations = adata_filtered.obs[perturbation_column].unique().tolist()
    del adata_filtered; gc.collect()
    pert_adata = adata_ct[adata_ct.obs[perturbation_column].isin(perturbations)].copy()
    del adata_ct; gc.collect()

    if args.train_all:
        train_adata = pert_adata
        print(f"{tag} --train-all: handing scVI ALL {pert_adata.n_obs} cells "
              f"(it will hold out its own ~10% internally)", flush=True)
    else:
        train_adata = pert_adata[pert_adata.obs['train_split'] == 'train'].copy()
        print(f"{tag} train_split filter: {train_adata.n_obs} of {pert_adata.n_obs}", flush=True)

    _n_train = int(train_adata.n_obs)   # captured now: train_adata may be freed before uns is set
    heuristic = int(min(round((20000.0 / train_adata.n_obs) * 400.0), 400))
    if not args.recon_only:   # no epochs are run under --recon-only
        print(f"{tag} n_train={train_adata.n_obs} -> scvi size-heuristic max_epochs={heuristic}"
              f"{' (USED)' if max_epochs is None else f' (OVERRIDDEN to {max_epochs})'}",
              flush=True)
        provenance = {"seed": int(seed), "arm": args.arm, "data": os.path.abspath(args.data),
                      "n_train_cells": _n_train, "train_all": bool(args.train_all),
                      "likelihood": likelihood,
                      "max_epochs": int(heuristic if max_epochs is None else max_epochs)}
        print("[provenance] " + " ".join(f"{k}={v}" for k, v in provenance.items()), flush=True)

    scvi.model.SCVI.setup_anndata(train_adata, layer="counts")
    if args.recon_only:
        # same setup_anndata on the same cells, then load; architecture and likelihood come from
        # the saved model, not from this call's flags
        model = scvi.model.SCVI.load(model_dir, adata=train_adata)
        print(f"{tag} loaded saved model: gene_likelihood="
              f"{getattr(model.module, 'gene_likelihood', '?')} "
              f"n_latent={getattr(model.module, 'n_latent', '?')}", flush=True)
    else:
        model = scvi.model.SCVI(train_adata, n_latent=latent_dim, n_hidden=512, n_layers=2,
                                gene_likelihood=likelihood)
        _plan = {"lr": 0.001}
        if args.max_kl_weight is not None:
            _plan["max_kl_weight"] = float(args.max_kl_weight)
            print(f"{tag} max_kl_weight={args.max_kl_weight} (matched to gpAE's beta_kl; "
                  f"scVI's own default is 1.0)", flush=True)
        if args.n_epochs_kl_warmup is not None:
            _plan["n_epochs_kl_warmup"] = int(args.n_epochs_kl_warmup)
            print(f"{tag} n_epochs_kl_warmup={args.n_epochs_kl_warmup} (scVI's default 400 "
                  f"often never completes, so the EFFECTIVE KL weight differs even at a matched "
                  f"max)", flush=True)
        print(f"{tag} batch_size={args.batch_size} max_epochs={max_epochs} -> "
              f"{(max_epochs or 0) * _n_train / 1e6:.3f}M cell-updates "
              f"(the scale-free budget quantity)", flush=True)
        model.train(max_epochs=max_epochs, plan_kwargs=_plan,
                    early_stopping=early_stopping, batch_size=args.batch_size)
        n_ran = len(model.history['elbo_train']) if 'elbo_train' in model.history else -1
        print(f"{tag} training done. epochs actually run = {n_ran}", flush=True)
        # cells scVI actually fit on, after its own (default, kept) 10% validation holdout
        provenance["n_fit_cells"] = int(len(model.train_indices)
                                        if getattr(model, "train_indices", None) is not None
                                        else -1)
        # overwrite=False raises if another job created model_dir while this one trained
        model.save(model_dir, overwrite=args.overwrite)
    if train_adata is not pert_adata:
        del train_adata
    gc.collect()

    # ---- latent of every cell, saved first (--recon-only: already on disk, not rewritten) ----
    if not args.recon_only:
        latent_codes = model.get_latent_representation(pert_adata)
        enc = sc.AnnData(X=np.asarray(latent_codes), obs=pert_adata.obs.copy())
        enc.var_names = [f"latent_{i}" for i in range(latent_dim)]
        enc.uns["scvi_arm"] = args.arm
        enc.uns["scvi_epochs_run"] = n_ran
        enc.uns["scvi_likelihood"] = likelihood
        enc.uns["scvi_max_kl_weight"] = (1.0 if args.max_kl_weight is None
                                          else float(args.max_kl_weight))
        enc.uns["scvi_batch_size"] = int(args.batch_size)
        enc.uns["scvi_n_epochs_kl_warmup"] = (400 if args.n_epochs_kl_warmup is None
                                               else int(args.n_epochs_kl_warmup))
        enc.uns["scvi_cell_updates"] = int(n_ran) * _n_train
        enc.uns["provenance"] = provenance
        enc.write(latent_path)
        print(f"{tag} latent saved {latent_codes.shape} [epochs_run={n_ran}]", flush=True)
        del enc, latent_codes; gc.collect()

    if args.skip_recon:
        print(f"{tag} --skip-recon: latent written, reconstruction deferred to its own "
              f"job. DONE.", flush=True)
        raise SystemExit(0)

    print(f"[provenance] recon_readout_latent={args.recon_latent} recon_readout_likelihood=sampled "
          f"gene_likelihood={getattr(model.module, 'gene_likelihood', '?')} "
          f"recon_file={recon_path}", flush=True)
    try:
        recon = chunked_pps(model, pert_adata, args.recon_chunk, latent=args.recon_latent, tag=tag)
        if 'counts' in pert_adata.layers:
            del pert_adata.layers['counts']; gc.collect()
        recon_adata = pert_adata.copy(); recon_adata.X = recon
        recon_adata.obs["status"] = "reconstructed"
        original_adata = pert_adata.copy(); original_adata.obs["status"] = "original"
        del pert_adata, recon; gc.collect()
        combined = ad.concat([original_adata, recon_adata], join="outer", label="status",
                             keys=["original", "reconstructed"])
        del original_adata, recon_adata; gc.collect()
        if args.recon_latent != "sampled":   # the default file carries no readout key
            combined.uns["recon_readout"] = {"latent": "mean", "likelihood": "sampled"}
        if args.recon_only and os.path.exists(recon_path):   # re-check after the long sampling step
            raise SystemExit(f"{tag} --recon-only: {recon_path} appeared meanwhile; "
                             f"not overwriting")
        combined.write_h5ad(recon_path)
        print(f"{tag} RAW orig+recon saved (normalize before the recon benchmark).", flush=True)
    except Exception as e:
        if args.recon_only:   # the reconstruction IS this job: fail loudly
            raise
        import traceback; traceback.print_exc()
        print(f"{tag} !!! WARNING: reconstruction SKIPPED ({type(e).__name__}: {e}). "
              f"Latent is saved and is the priority.", flush=True)


if __name__ == "__main__":
    main()
