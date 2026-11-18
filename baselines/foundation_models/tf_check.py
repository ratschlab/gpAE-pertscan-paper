"""Check a TranscriptFormer output and write it as the latent the scorer reads (all datasets).

Read-only on the TranscriptFormer output. TranscriptFormer writes a new AnnData whose obs is
rebuilt from the input obs columns with a RangeIndex, plus obsm['embeddings'] (the cell embedding,
mean-pooled over genes). The check requires:
  * the row count of the reference (the model-input file);
  * obs['source_cell_id'] (each cell's original name, written by the prepare step) equal to the
    reference obs_names in the same order, so no cell was dropped or reordered;
  * a finite embedding at the checkpoint's native dimension (--expected-dim: model_config.embed_dim,
    2,048 for TF-Exemplar; no reduction);
  * no all-zero rows and an embedding that is not collapsed.

Outputs in --out-dir: latent_embeddings.h5ad (X = the native embedding, obs = the reference obs
with its perturbation and cell-type labels; written only on PASS) and check_report.json. Exit
status 0 only on PASS.

Example (Frangieh):
    python baselines/foundation_models/tf_check.py \\
        --tf-output runs/tf_frangieh/tf_out/tf_exemplar_embeddings.h5ad \\
        --reference data/frangieh_model_input.h5ad --expected-dim 2048 --out-dir runs/tf_frangieh
"""
import argparse, hashlib, json, os, sys
import anndata as ad, numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--tf-output", required=True)
    a.add_argument("--reference", required=True)
    a.add_argument("--expected-dim", type=int, required=True)
    a.add_argument("--out-dir", required=True)
    a = a.parse_args()
    lat = os.path.join(a.out_dir, "latent_embeddings.h5ad")
    if os.path.exists(lat):
        sys.exit(f"FATAL: {lat} exists")
    T = ad.read_h5ad(a.tf_output)
    ref = ad.read_h5ad(a.reference, backed="r")
    f = []
    E = np.asarray(T.obsm["embeddings"], dtype=np.float32)
    ids = T.obs["source_cell_id"].astype(str).values.ravel() if "source_cell_id" in T.obs else None
    if E.shape[0] != ref.n_obs:
        f.append(f"rows {E.shape[0]} != reference {ref.n_obs}")
    if (ids is None or len(ids) != ref.n_obs
            or not np.array_equal(ids, ref.obs_names.astype(str).values)):
        f.append("source_cell_id order differs from the input's cell order")
    if not np.isfinite(E).all():
        f.append("non-finite embeddings")
    if E.ndim != 2 or E.shape[1] != a.expected_dim:
        f.append(f"dim {E.shape[1:]} != {a.expected_dim}")
    zr = int((np.abs(E).sum(1) == 0).sum())
    if zr:
        f.append(f"{zr} all-zero rows")
    sd = E.std(0)
    if np.all(sd == 0):
        f.append("collapsed embedding")
    R = {"tf_output": os.path.abspath(a.tf_output), "tf_output_sha256": sha(a.tf_output),
         "shape": list(E.shape), "sd_min": float(sd.min()), "sd_max": float(sd.max()),
         "n_unique_rows_first10k": int(len(np.unique(E[:10000], axis=0))), "failures": f}
    if not f:
        out = ad.AnnData(X=E, obs=ref.obs.to_memory() if hasattr(ref.obs, "to_memory")
                         else ref.obs.copy())
        out.obs_names = ref.obs_names
        out.var_names = [f"tf_exemplar_{i}" for i in range(E.shape[1])]
        out.uns["provenance"] = {
            "method": "TranscriptFormer TF-Exemplar",
            "representation": "cell (mean-pooled) embedding, native dim",
            "replicate_type": "single deterministic pretrained inference (no token sampling)"}
        out.write_h5ad(lat)
        R["latent"] = lat
        R["latent_sha256"] = sha(lat)
    R["verdict"] = "PASS" if not f else "FAIL"
    json.dump(R, open(os.path.join(a.out_dir, "check_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
