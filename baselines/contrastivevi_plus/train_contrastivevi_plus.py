#!/usr/bin/env python
"""ContrastiveVI+ baseline: train contrastiveVI+ on a model-input file and write its salient latent.

Uses ContrastiveVIPlusModel from a clone of insitro/contrastive_vi_plus at commit cf6805e0 (--repo;
a `models/` folder, not a package), in its own environment (environments/contrastivevi_plus.txt).
The paper uses --preset library (512 hidden units, two layers, 50 salient and 50 background
dimensions, ZINB on layers['counts'], no MMD or Wasserstein penalty; batch size 128, learning rate
1e-3) and --epoch-rule heuristic (min(round(20,000 / n_cells x 400), 400) epochs without early
stopping); --preset authors and --epoch-rule authors give the original authors' configuration.
--max-epochs must equal the epoch rule's value. The control cells are the background set and all
other cells the target set, each split 90/10 into training and validation cells. --cell-type-key
and --cell-types restrict training to those cell types; --expect-cells N requires exactly N cells.

The run fails (exit 1, verdict FAIL) if a check fails: input md5, integer counts, the number of
optimiser steps, finite losses, split sizes, and a finite, non-collapsed latent. Outputs, in --out
(which must not exist): latent_embeddings.h5ad (salient posterior mean of every cell, obsm
X_background; written only if every check passes), train_report.json and check_report.json
(settings, checks, verdict), training_split.csv, history_*.csv, optimizer_progress.jsonl, model/.

Example (Frangieh, seed 1, 72 epochs):
  python baselines/contrastivevi_plus/train_contrastivevi_plus.py --repo contrastive_vi_plus \\
      --input data/frangieh_model_input.h5ad --expect-md5 b36e1254b3db87c31ced671d8d94f20f \\
      --seed 1 --max-epochs 72 --out runs/cvip/frangieh_seed1 \\
      --perturbation-key perturbation --control-label control \\
      --preset library --epoch-rule heuristic
"""
import argparse, hashlib, json, os, sys, time
import numpy as np


def digest(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def make_progress_callback(path):
    from pytorch_lightning import Callback

    class Progress(Callback):
        last = None

        def _write(self, row):
            with open(path, "a") as fh: fh.write(json.dumps(row) + "\n")
            print("OPTIMIZER_PROGRESS " + json.dumps(row), flush=True)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if loss is None: raise RuntimeError("missing training loss in progress observer")
            value = float(loss.detach().cpu())
            if not np.isfinite(value):
                raise RuntimeError(f"non-finite training loss at global_step {trainer.global_step}")
            step = int(trainer.global_step); self.last = (step, value)
            if step in (1, 2, 10) or step % 100 == 0:
                self._write({"event": "step", "global_step": step,
                             "epoch": int(trainer.current_epoch), "batch": int(batch_idx),
                             "loss": value, "utc_unix": time.time()})

        def on_train_end(self, trainer, pl_module):
            self._write({"event": "train_end", "global_step": int(trainer.global_step),
                         "epoch": int(trainer.current_epoch),
                         "last_loss": self.last[1] if self.last else None,
                         "utc_unix": time.time()})

    return Progress()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--repo", required=True, help="clone of contrastive_vi_plus at commit cf6805e0")
    a.add_argument("--input", required=True); a.add_argument("--expect-md5", required=True)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--max-epochs", type=int, required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--perturbation-key", default="perturbation")
    a.add_argument("--control-label", default="control")
    a.add_argument("--preset", required=True, choices=["library", "authors"])
    a.add_argument("--epoch-rule", required=True, choices=["heuristic", "authors"])
    a.add_argument("--wasserstein-penalty", type=float, default=0.0)
    a.add_argument("--smoke", action="store_true",
                   help="CPU API smoke on a tiny input: counts may come from X, any epoch count; "
                        "never scored")
    a.add_argument("--cell-type-key", default=None, help="obs column of --cell-types")
    a.add_argument("--cell-types", nargs="+", default=None,
                   help="train on these cell types only")
    a.add_argument("--expect-cells", type=int, default=None,
                   help="abort unless exactly this many cells are trained on")
    a = a.parse_args(argv)
    if a.cell_types and not a.cell_type_key: sys.exit("FATAL: --cell-types needs --cell-type-key")
    PRESETS = {"library": dict(mmd_penalty=0.0, n_classifier_layers=2, learn_basal_mean=True,
                               inference_strategy="marginalize"),
               "authors": dict(mmd_penalty=1000.0, n_classifier_layers=3, learn_basal_mean=True,
                               inference_strategy="marginalize")}
    PS = PRESETS[a.preset]
    if os.path.exists(a.out): sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    md5 = digest(a.input, "md5")
    if md5 != a.expect_md5: sys.exit(f"FATAL: input md5 {md5} != {a.expect_md5}")
    sys.path.insert(0, a.repo)   # contrastive_vi_plus is a folder, not an installable package
    import anndata as ad, pandas as pd, scvi, torch, pytorch_lightning as pl
    from models.contrastive_vi_plus import ContrastiveVIPlusModel
    from scvi.dataloaders._data_splitting import validate_data_split
    src = ad.read_h5ad(a.input)
    n_file = int(src.n_obs)
    if a.cell_types:   # the cell types, then perturbation != 'nan', as the ContrastiveVI runner
        src_ct = src[src.obs[a.cell_type_key].isin(a.cell_types)].copy()
        perts = src_ct[src_ct.obs[a.perturbation_key] != 'nan'].obs[a.perturbation_key]\
            .unique().tolist()
        src = src_ct[src_ct.obs[a.perturbation_key].isin(perts)].copy()
        del src_ct
        print(f"[cvip] {a.cell_type_key} in {a.cell_types}: {n_file} -> {src.n_obs} cells",
              flush=True)
    if a.expect_cells is not None and src.n_obs != a.expect_cells:
        sys.exit(f"FATAL: {src.n_obs} cells to train on != --expect-cells {a.expect_cells}")
    if "counts" not in src.layers:
        if not a.smoke: sys.exit("FATAL: layers['counts'] missing")
        src.layers["counts"] = src.X.copy()
    c = src.layers["counts"]; v = c.data if hasattr(c, "data") else np.asarray(c)
    if not (np.isfinite(v).all() and (v >= 0).all() and np.array_equal(v, np.round(v))):
        sys.exit("FATAL: counts not finite non-negative integers")
    heur = int(min(round(20000 / src.n_obs * 400), 400))
    want_ep = heur if a.epoch_rule == "heuristic" else 500
    if want_ep != a.max_epochs and not a.smoke:
        sys.exit(f"FATAL: --max-epochs {a.max_epochs} != {want_ep} ({a.epoch_rule} rule; scVI "
                 f"heuristic {heur} for n={src.n_obs})")
    es = a.epoch_rule == "authors"
    lab = src.obs[a.perturbation_key].astype(str).values
    bg = np.flatnonzero(lab == a.control_label); tg = np.flatnonzero(lab != a.control_label)
    nb = lambda n: n // 128 + (1 if n % 128 >= 3 else 0)   # scvi BatchSampler length, drop_last=3
    n_tg_train, n_tg_val = validate_data_split(len(tg), 0.9, None) if len(tg) >= 3 else (0, 0)
    n_bg_train, n_bg_val = validate_data_split(len(bg), 0.9, None) if len(bg) >= 3 else (0, 0)
    if len(bg) < 3 or len(tg) < 3 or nb(n_bg_train) < 1 or nb(n_tg_train) < 1:
        sys.exit(f"FATAL: background {len(bg)} / target {len(tg)} cells (train {n_bg_train} / "
                 f"{n_tg_train}): each group needs >= 3 cells and a non-empty drop_last=3 loader")
    steps_per_epoch = max(nb(n_tg_train), nb(n_bg_train))
    exp_steps = a.max_epochs * steps_per_epoch
    os.makedirs(a.out)
    prog = os.path.join(a.out, "optimizer_progress.jsonl")
    adata = src.copy()
    scvi.settings.seed = a.seed
    ContrastiveVIPlusModel.setup_anndata(adata, layer="counts", labels_key=a.perturbation_key)
    settings = dict(n_hidden=512, n_background_latent=50, n_salient_latent=50, n_layers=2,
                    dropout_rate=0.1, use_observed_lib_size=True,
                    learn_basal_mean=PS["learn_basal_mean"], linear_classifier=False,
                    wasserstein_penalty=a.wasserstein_penalty,
                    n_classifier_layers=PS["n_classifier_layers"], mmd_penalty=PS["mmd_penalty"],
                    inference_strategy=PS["inference_strategy"])
    model = ContrastiveVIPlusModel(adata, **settings)
    t0 = time.time()
    model.train(background_indices=bg, target_indices=tg, max_epochs=a.max_epochs,
                use_gpu=not a.smoke, batch_size=128, early_stopping=es, plan_kwargs={"lr": 1e-3},
                callbacks=[make_progress_callback(prog)])
    train_s = time.time() - t0
    f = []
    gstep = int(model.trainer.global_step) if getattr(model, "trainer", None) is not None else None
    H0 = model.history_ or {}
    epochs_run = len(pd.DataFrame(H0["train_loss_epoch"])) if "train_loss_epoch" in H0 else None
    if es:   # early stopping: the run may end before max_epochs; every epoch is a full pass
        if epochs_run is None or not (1 <= epochs_run <= a.max_epochs):
            f.append(f"epochs_run {epochs_run} outside 1..{a.max_epochs}")
        exp_steps = (epochs_run or 0) * steps_per_epoch
    if gstep != exp_steps: f.append(f"global_step {gstep} != expected {exp_steps}")
    # full history: every key saved; epoch-level keys must be finite with max_epochs records
    H = model.history_ or {}; hist_summary = {}
    for k, df in H.items():
        df = pd.DataFrame(df); df.to_csv(os.path.join(a.out, f"history_{k}.csv"))
        vals = np.asarray(df.values, dtype=float).ravel()
        hist_summary[k] = {"records": int(vals.size), "finite": bool(np.isfinite(vals).all())}
        if k.endswith("_epoch") or k.endswith("_train") or k == "kl_weight":
            if not np.isfinite(vals).all(): f.append(f"history {k} has non-finite values")
    tl = hist_summary.get("train_loss_epoch")
    want_rec = epochs_run if es else a.max_epochs
    if not tl or tl["records"] != want_rec or not tl["finite"]:
        f.append(f"history train_loss_epoch {tl} != {want_rec} finite records")
    # observer rows
    rows = [json.loads(l) for l in open(prog)] if os.path.exists(prog) else []
    steps = [r["global_step"] for r in rows if r["event"] == "step"]
    end = [r for r in rows if r["event"] == "train_end"]
    if len(steps) < 2 or any(x >= y for x, y in zip(steps, steps[1:])):
        f.append("observer steps missing or not strictly increasing")
    if not all(np.isfinite(r["loss"]) for r in rows if r["event"] == "step"):
        f.append("observer non-finite loss")
    if len(end) != 1 or end[0]["global_step"] != exp_steps:
        f.append(f"observer train_end {end[:1]} != expected global_step {exp_steps}")
    # exact split indices
    tr = np.asarray(model.train_indices); va = np.asarray(model.validation_indices)
    split = np.full(src.n_obs, "test", dtype=object); split[tr] = "train"; split[va] = "validation"
    grp = np.where(lab == a.control_label, "background", "target")
    pd.DataFrame({"obs_name": src.obs_names.astype(str), "group": grp, "split": split,
                  "scvi_seed": a.seed}).to_csv(os.path.join(a.out, "training_split.csv"),
                                               index=False)
    got = {(g, s): int(((grp == g) & (split == s)).sum()) for g in ("background", "target")
           for s in ("train", "validation")}
    want = {("background", "train"): n_bg_train, ("background", "validation"): n_bg_val,
            ("target", "train"): n_tg_train, ("target", "validation"): n_tg_val}
    if got != want or len(np.intersect1d(tr, va)):
        f.append(f"split sizes {got} != {want} or train/validation overlap")
    # latents
    S = model.get_latent_representation(adata, representation_kind="salient")
    B = model.get_latent_representation(adata, representation_kind="background")
    pp = np.asarray(model.predict()).reshape(adata.n_obs, -1)
    finite = bool(np.isfinite(S).all()); sd = S.std(0) if finite else np.full(S.shape[1], np.nan)
    if S.shape != (src.n_obs, 50) or not finite: f.append(f"salient shape {S.shape} or non-finite")
    if finite and np.all(sd == 0): f.append("collapsed salient latent")
    zero_rows = int((np.abs(S).sum(1) == 0).sum())
    if zero_rows: f.append(f"{zero_rows} all-zero salient rows")
    model.save(os.path.join(a.out, "model"), save_anndata=False)
    R = {"method": "contrastiveVI+", "preset": a.preset, "epoch_rule": a.epoch_rule,
         "early_stopping": es, "epochs_run": epochs_run,
         "repo": os.path.abspath(a.repo), "repo_commit": "cf6805e0617072e4c515be7b3fe02bb88a320c76",
         "smoke": a.smoke, "input": os.path.abspath(a.input), "input_md5": md5, "seed": a.seed,
         "max_epochs": a.max_epochs, "settings": settings,
         "cell_type_key": a.cell_type_key, "cell_types": a.cell_types, "n_obs_file": n_file,
         "n_obs_trained": int(src.n_obs),
         "batch_size": 128, "lr": 1e-3, "n_background": int(len(bg)), "n_target": int(len(tg)),
         "n_background_train": int(n_bg_train), "n_target_train": int(n_tg_train),
         "split_counts": {f"{g}_{s}": n for (g, s), n in got.items()},
         "expected_global_step": exp_steps, "global_step": gstep, "observer_rows": len(rows),
         "history": hist_summary,
         "train_seconds": round(train_s, 1), "pert_prob_shape": list(pp.shape),
         "versions": {"scvi": scvi.__version__, "torch": torch.__version__,
                      "pytorch_lightning": pl.__version__, "anndata": ad.__version__,
                      "numpy": np.__version__},
         "failures": f}
    CR = {"method": "contrastiveVI+", "dataset_input": os.path.abspath(a.input), "input_md5": md5,
          "seed": a.seed, "replicate_type": "training_seed",
          "shape": list(S.shape), "native_dim": int(S.shape[1]), "expected_dim": 50,
          "finite": finite, "sd_min": float(np.nanmin(sd)), "sd_max": float(np.nanmax(sd)),
          "n_zero_var_dims": int(np.sum(sd == 0)), "all_zero_rows": zero_rows,
          "cell_order_identical_to_input": True, "max_epochs": a.max_epochs,
          "history_train_loss_epoch_records": tl["records"] if tl else None,
          "global_step": gstep, "expected_global_step": exp_steps, "failures": f}
    if not f:
        out = ad.AnnData(X=S.astype(np.float32), obs=src.obs.copy()); out.obs_names = src.obs_names
        out.var_names = [f"cvip_salient_{i}" for i in range(S.shape[1])]
        out.obsm["X_background"] = B.astype(np.float32)
        if pp.shape[1] == 1:   # a per-label matrix (n x n_labels) is not stored
            out.obs["cvip_pert_prob"] = pp[:, 0]
        out.uns["cvip_provenance"] = {"method": "contrastiveVI+",
                                      "representation": "salient posterior mean (qs_m), 50-d",
                                      "seed": a.seed, "preset": a.preset,
                                      "epoch_rule": a.epoch_rule, "max_epochs": a.max_epochs,
                                      "epochs_run": int(epochs_run) if epochs_run is not None
                                      else -1, "replicate_type": "training_seed"}
        p = os.path.join(a.out, "latent_embeddings.h5ad"); out.write_h5ad(p)
        R["latent"] = CR["latent"] = p; R["latent_sha256"] = CR["latent_sha256"] = digest(p)
    R["verdict"] = CR["verdict"] = "PASS" if not f else "FAIL"
    json.dump(R, open(os.path.join(a.out, "train_report.json"), "w"), indent=1)
    json.dump(CR, open(os.path.join(a.out, "check_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
