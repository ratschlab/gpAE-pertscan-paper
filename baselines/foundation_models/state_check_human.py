"""Check a STATE output on a human screen and write it as the latent the scorer reads.

For Frangieh, Replogle essential and Replogle genome-wide (for the mouse screens use
state_check_orthologs.py). Read-only on the STATE output. The check requires the same cells in the
same order as state_input.h5ad and a finite embedding in obsm[--embed-key] at its native dimension
(--expected-dim: SE-600M's output dimension 2,048 plus its 10 dataset-correction dimensions =
2,058; no PCA, no truncation) without all-zero rows.

Outputs in --out-dir: latent_embeddings.h5ad (X = the embedding, obs = the input obs unchanged;
written only on PASS) and check_report.json (shape, dimension, finiteness, range of the per-
dimension SD, sha256). Exit status 0 only on PASS.

Example (Replogle essential):
    python baselines/foundation_models/state_check_human.py \\
        --state-input runs/state_replogle_essential/state_input.h5ad \\
        --state-output runs/state_replogle_essential/state_output.h5ad --embed-key X_state_se \\
        --expected-dim 2058 --out-dir runs/state_replogle_essential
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
    a.add_argument("--state-input", required=True)
    a.add_argument("--state-output", required=True)
    a.add_argument("--embed-key", default="X_state_se")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--expected-dim", type=int, required=True,
                   help="SE-600M: output_dim 2048 + dataset-correction 10 = 2058")
    a = a.parse_args()
    lat = os.path.join(a.out_dir, "latent_embeddings.h5ad")
    if os.path.exists(lat):
        sys.exit(f"FATAL: {lat} exists")
    inp = ad.read_h5ad(a.state_input, backed="r")
    o = ad.read_h5ad(a.state_output)
    f = []
    if a.embed_key not in o.obsm:
        sys.exit(f"FATAL: {a.embed_key} not in obsm {list(o.obsm.keys())}")
    E = np.asarray(o.obsm[a.embed_key], dtype=np.float32)
    if not o.obs_names.equals(inp.obs_names):
        f.append("obs order differs from input")
    if E.shape[0] != inp.n_obs:
        f.append("row count differs")
    if not np.isfinite(E).all():
        f.append("non-finite embedding")
    if E.shape[1] != a.expected_dim:
        f.append(f"dim {E.shape[1]} != expected {a.expected_dim}")
    zero_rows = int((np.abs(E).sum(1) == 0).sum())
    if zero_rows:
        f.append(f"{zero_rows} all-zero embedding rows")
    sd = E.std(0)
    R = {"state_output": os.path.abspath(a.state_output),
         "state_output_sha256": sha(a.state_output), "shape": list(E.shape),
         "native_dim": int(E.shape[1]), "finite": bool(np.isfinite(E).all()),
         "sd_min": float(sd.min()), "sd_max": float(sd.max()),
         "n_zero_var_dims": int((sd == 0).sum()), "all_zero_rows": zero_rows,
         "expected_dim": a.expected_dim, "failures": f}
    if not f:
        L = ad.AnnData(X=E, obs=inp.obs.to_memory() if hasattr(inp.obs, "to_memory")
                       else inp.obs.copy())
        L.obs_names = inp.obs_names
        L.var_names = [f"state_se_{i}" for i in range(E.shape[1])]
        L.uns["provenance"] = {"method": "STATE-SE", "embed_key": a.embed_key,
                                      "native_dim": int(E.shape[1]),
                                      "state_input": os.path.abspath(a.state_input)}
        L.write_h5ad(lat)
        R["latent"] = lat
        R["latent_sha256"] = sha(lat)
    R["verdict"] = "PASS" if not f else "FAIL"
    json.dump(R, open(os.path.join(a.out_dir, "check_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
