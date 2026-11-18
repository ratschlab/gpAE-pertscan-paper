"""Check a UCE output and write it as the latent the scorer reads (all datasets).

Read-only on the UCE output. UCE writes <dir>/uce_input_uce_adata.h5ad: its processed AnnData (the
genes with protein embeddings) plus obsm['X_uce']. The check requires:
  * the obs_names equal those of the reference (the model-input file) in the same order (UCE's
    filter could otherwise drop cells without a message);
  * a finite embedding at UCE's native dimension (--expected-dim, 1,280; no reduction);
  * no all-zero rows and an embedding that is not collapsed (some dimension varies).

Outputs in --out-dir: latent_embeddings.h5ad (X = X_uce, obs = the reference obs with its
labels; written only on PASS) and check_report.json. Exit status 0 only on PASS.

Example (Shi):
    python baselines/foundation_models/uce_check.py \\
        --uce-output runs/uce_shi/uce_out/uce_input_uce_adata.h5ad \\
        --reference data/shi_model_input.h5ad --expected-dim 1280 --seed 42 --out-dir runs/uce_shi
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
    a.add_argument("--uce-output", required=True)
    a.add_argument("--reference", required=True)
    a.add_argument("--expected-dim", type=int, default=1280)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--out-dir", required=True)
    a = a.parse_args()
    lat = os.path.join(a.out_dir, "latent_embeddings.h5ad")
    if os.path.exists(lat):
        sys.exit(f"FATAL: {lat} exists")
    U = ad.read_h5ad(a.uce_output, backed="r")
    ref = ad.read_h5ad(a.reference, backed="r")
    f = []
    E = np.asarray(U.obsm["X_uce"], dtype=np.float32)
    if U.n_obs != ref.n_obs:
        f.append(f"rows {U.n_obs} != reference {ref.n_obs} (cells dropped?)")
    elif not np.array_equal(U.obs_names.astype(str).values, ref.obs_names.astype(str).values):
        f.append("cell order / identity differs from reference")
    if not np.isfinite(E).all():
        f.append("non-finite X_uce")
    if E.ndim != 2 or E.shape[1] != a.expected_dim:
        f.append(f"dim {E.shape[1:]} != {a.expected_dim}")
    zr = int((np.abs(E).sum(1) == 0).sum())
    if zr:
        f.append(f"{zr} all-zero rows")
    sd = E.std(0)
    if np.all(sd == 0):
        f.append("collapsed embedding")
    R = {"uce_output": os.path.abspath(a.uce_output), "uce_output_sha256": sha(a.uce_output),
         "shape": list(E.shape), "n_genes_used_by_uce": int(U.n_vars), "sd_min": float(sd.min()),
         "sd_max": float(sd.max()), "failures": f}
    if not f:
        out = ad.AnnData(X=E, obs=ref.obs.to_memory() if hasattr(ref.obs, "to_memory")
                         else ref.obs.copy())
        out.obs_names = ref.obs_names
        out.var_names = [f"uce4_{i}" for i in range(E.shape[1])]
        out.uns["provenance"] = {
            "method": "UCE 4-layer", "representation": "X_uce (CLS), native 1280",
            "replicate_type": f"single pretrained inference, fixed gene-sampling seed {a.seed}"}
        out.write_h5ad(lat)
        R["latent"] = lat
        R["latent_sha256"] = sha(lat)
    R["verdict"] = "PASS" if not f else "FAIL"
    json.dump(R, open(os.path.join(a.out_dir, "check_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
