"""Encode held-out control cells with the benchmark's fitted PCA (the PCA row of Supplementary
Table 9).

The PCA latent of the benchmark is Z = pca.transform(X) in float32, X the log1p(CP10K) expression
of the data object, all genes (baselines/pca/run_pca.py, which also writes pca_model.pkl,
genes.json and pca_report.json). The same fitted PCA transforms X of the control input, which
holds the data object's reference controls and the held-out controls. Checks, before anything is
written: the control input's audit passed and attests this file (sha256); the PCA latent's sha256
is the one in pca_report.json; the latent's cells and labels are the data object's; the genes are
those of genes.json, in order; the reference controls' X, counts and labels in the control input
equal the data object's rows; the reference controls projected here equal their stored PCA latent
(absolute and relative tolerance 2e-4); the held-out controls are not in the data object. Writes
surplus_latent.h5ad (the held-out controls) and encoding_audit.json into --output, a new folder.

Example:
  python -m analyses.heldout_control_null.encode_controls_pca --data frangieh_model_input.h5ad \\
      --pca-dir pca/frangieh --control-input controls/frangieh_controls.h5ad \\
      --control-audit controls/frangieh_controls_audit.json --ct-col cell_type \\
      --pert-col perturbation --ctrl control --output encoded/frangieh_pca
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from analyses.heldout_control_null.encode_controls import (check, dense, read_meta, rows, sha,
                                                           verify_replay)


def ids_sha256(names):
    return hashlib.sha256(json.dumps(list(map(str, names)), separators=(",", ":")).encode()) \
        .hexdigest()


def encode(a):
    import anndata as ad
    import joblib
    import sklearn

    start = time.time()
    pdir = Path(a.pca_dir)
    latent_path, model_path = pdir / "latent_embeddings.h5ad", pdir / "pca_model.pkl"
    audit_in = json.loads(Path(a.control_audit).read_text())
    check(audit_in.get("status") == "PASS", "the control input's audit has not passed")
    control_sha = sha(a.control_input)
    check(audit_in.get("output_sha256") == control_sha,
          "the audit does not attest this control input")
    report = json.loads((pdir / "pca_report.json").read_text())
    latent_sha = sha(latent_path)
    check(latent_sha == report["latent_sha256"], "the PCA latent differs from pca_report.json")
    po, pv = read_meta(latent_path)
    do, dv = read_meta(a.data)
    pc, ct, cl = a.pert_col, a.ct_col, a.ctrl
    check(po.index.is_unique and do.index.is_unique and dv.index.is_unique and pv.index.is_unique,
          "duplicate cell or feature names")
    check(po.index.isin(do.index).all(), "latent cells missing from the data object")
    for col in (pc, ct):
        check(np.array_equal(po[col].astype(str), do.loc[po.index, col].astype(str)),
              f"latent and data object labels differ: {col}")
    genes = json.loads((pdir / "genes.json").read_text())
    check(list(map(str, genes)) == list(map(str, dv.index)),
          "PCA genes differ from the data object's")
    source = ad.read_h5ad(a.control_input)
    check(source.obs_names.is_unique and source.var_names.is_unique, "duplicate control names")
    check(np.array_equal(source.var_names, dv.index), "control input and data object genes differ")
    check(source.obs[pc].astype(str).eq(cl).all(), "non-control cells in the control input")
    refnames = po.index[po[pc].astype(str).eq(cl)]
    check(len(refnames) > 1 and refnames.isin(source.obs_names).all(),
          "reference controls missing from the control input")
    sr, tr = source.obs_names.get_indexer(refnames), do.index.get_indexer(refnames)
    gold = rows(a.data, tr, slice(None))
    check(np.array_equal(dense(gold.X), dense(source.X[sr])),
          "reference expression differs from the data object")
    check(np.array_equal(dense(gold.layers["counts"]), dense(source.layers["counts"][sr])),
          "reference counts differ from the data object")
    for col in (pc, ct):
        check(np.array_equal(gold.obs[col].astype(str), source.obs.iloc[sr][col].astype(str)),
              "reference labels differ from the data object")
    extra = ~source.obs_names.isin(do.index)
    check(extra.any() and not source.obs_names[extra].isin(po.index).any(),
          "held-out controls overlap the data object")
    pca = joblib.load(model_path)
    check(pca.n_components_ == len(pv) and pca.components_.shape[1] == source.n_vars,
          "PCA shape differs from the latent or the genes")
    z = pca.transform(dense(source.X).astype(np.float32)).astype(np.float32)
    check(z.shape == (source.n_obs, len(pv)) and np.isfinite(z).all(),
          "non-finite or wrong-shape PCA scores")
    stored = ad.read_h5ad(latent_path, backed="r")
    try:
        expected = dense(stored[po.index.get_indexer(refnames)].X)
    finally:
        stored.file.close()
    replay = verify_replay(z[sr], expected, a.replay_atol, a.replay_rtol)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    latent = ad.AnnData(X=z[extra], obs=source.obs.loc[extra].copy(), var=pv.copy())
    latent.write_h5ad(out / "surplus_latent.h5ad", compression="gzip")
    reread = ad.read_h5ad(out / "surplus_latent.h5ad")
    check(np.array_equal(reread.obs_names, source.obs_names[extra])
          and np.array_equal(reread.var_names, pv.index)
          and np.array_equal(dense(reread.X), z[extra]), "the written latent failed the round trip")
    audit = {"status": "PASS", "kind": "pca", "n_reference": len(sr), "n_surplus": int(extra.sum()),
             "n_dimensions": z.shape[1], "latent_replay_max_abs_error": replay["max_abs_error"],
             "reference_replay": replay,
             "controls_by_partition": latent.obs.groupby(ct, observed=True).size().to_dict(),
             "control_input_sha256": control_sha, "pca_model_sha256": sha(model_path),
             "pca_latent_sha256": latent_sha,
             "surplus_latent_sha256": sha(out / "surplus_latent.h5ad"),
             "reference_obs_sha256": ids_sha256(refnames),
             "surplus_obs_sha256": ids_sha256(latent.obs_names),
             "environment": {"python": sys.version, "numpy": np.__version__,
                             "sklearn": sklearn.__version__},
             "elapsed_seconds": time.time() - start}
    (out / "encoding_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False,
                                                        default=str) + "\n")
    return audit


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", required=True, help="the data object the PCA was fitted on")
    p.add_argument("--pca-dir", required=True,
                   help="run_pca.py output: latent_embeddings.h5ad, pca_model.pkl, genes.json, "
                        "pca_report.json")
    p.add_argument("--control-input", required=True,
                   help="reference and held-out controls (X, layers['counts'])")
    p.add_argument("--control-audit", required=True,
                   help="the control input's audit JSON (status PASS, output_sha256)")
    p.add_argument("--ct-col", required=True)
    p.add_argument("--pert-col", required=True)
    p.add_argument("--ctrl", required=True, help="the control label")
    p.add_argument("--replay-atol", type=float, default=2e-4)
    p.add_argument("--replay-rtol", type=float, default=2e-4)
    p.add_argument("--output", required=True, help="a new folder")
    print(json.dumps(encode(p.parse_args(argv)), default=str))


if __name__ == "__main__":
    main()
