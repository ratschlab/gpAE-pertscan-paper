"""Check a STATE output on a mouse screen (ortholog input) and write the latent the scorer reads.

For Shi and Santinha, whose STATE input is the strict one-to-one ortholog matrix from
state_orthologs.py. Read-only on every input and light on memory: from the STATE output only the
obs names and obsm[--embed-key] are read (with h5py; the output also holds a full copy of X, which
is never loaded). The check is made against the original model-input file, not only the ortholog
file: every cell present and in the same order (for a test subset: exactly the subset report's
row indices), every original obs column identical (as text) in the STATE input, and an embedding
that is finite, at its native dimension 2,058, without all-zero rows and without zero-variance
dimensions.

Outputs in --out-dir: latent_embeddings.h5ad (X = the 2,058-dimensional embedding, obs = the
original obs rows; uns records the strict ortholog input; written only on PASS) and
check_report.json. Exit status 0 only on PASS.

Example (Santinha):
    python baselines/foundation_models/state_check_orthologs.py \\
        --state-input runs/state_santinha/state_prep/state_input.h5ad \\
        --state-output runs/state_santinha/state_prep/state_output.h5ad \\
        --original data/santinha_model_input.h5ad \\
        --ortholog-md5 "$(cat runs/state_santinha/ortho/OUTPUT_MD5)" --dataset-label santinha \\
        --embed-key X_state_se --expected-dim 2058 --out-dir runs/state_santinha
"""
import argparse, hashlib, json, os, sys
import anndata as ad, h5py, numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def names(path):
    with h5py.File(path, "r") as f:
        g = f["obs"]
        i = g.attrs.get("_index", "_index")
        i = i.decode() if isinstance(i, bytes) else i
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[i][:]])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--state-input", required=True)
    a.add_argument("--state-output", required=True)
    a.add_argument("--original", required=True)
    a.add_argument("--subset-report", default=None)
    a.add_argument("--ortholog-md5", required=True)
    a.add_argument("--dataset-label", required=True)
    a.add_argument("--embed-key", default="X_state_se")
    a.add_argument("--expected-dim", type=int, default=2058)
    a.add_argument("--out-dir", required=True)
    a = a.parse_args()
    lat = os.path.join(a.out_dir, "latent_embeddings.h5ad")
    if os.path.exists(lat):
        sys.exit(f"FATAL: {lat} exists")
    with h5py.File(a.state_output, "r") as f:
        if a.embed_key not in f["obsm"]:
            sys.exit(f"FATAL: {a.embed_key} not in obsm")
        E = np.asarray(f["obsm"][a.embed_key][:], dtype=np.float32)
    out_names = names(a.state_output)
    in_names = names(a.state_input)
    O = ad.read_h5ad(a.original, backed="r")
    orig_obs = O.obs.to_memory() if hasattr(O.obs, "to_memory") else O.obs.copy()
    if a.subset_report:
        orig_obs = orig_obs.iloc[json.load(open(a.subset_report))["row_indices"]]
    I = ad.read_h5ad(a.state_input, backed="r")
    f = []
    if E.shape[0] != len(orig_obs):
        f.append(f"rows {E.shape[0]} != original {len(orig_obs)}")
    if not (np.array_equal(out_names, in_names)
            and np.array_equal(in_names, orig_obs.index.astype(str).values)):
        f.append("cell order / identity differs from the original Shi input")
    for c in orig_obs.columns:
        if (c not in I.obs
                or not np.array_equal(I.obs[c].astype(str).values, orig_obs[c].astype(str).values)):
            f.append(f"obs column {c} differs from original")
    finite = bool(np.isfinite(E).all())
    if not finite:
        f.append("non-finite embedding")
    if E.ndim != 2 or E.shape[1] != a.expected_dim:
        f.append(f"dim {E.shape[1:]} != {a.expected_dim}")
    zr = int((~(E != 0).any(1)).sum()) if E.ndim == 2 else -1
    if zr:
        f.append(f"{zr} all-zero rows")
    sd = E.std(0) if finite else np.full(E.shape[1], np.nan)
    nzv = int(np.sum(sd == 0))
    if nzv:
        f.append(f"{nzv} zero-variance dims")
    R = {"method": "STATE-SE", "dataset": a.dataset_label,
         "data_variant": "supplementary strict MGI 1:1 human-ortholog input",
         "state_output": os.path.abspath(a.state_output),
         "state_output_sha256": sha(a.state_output), "ortholog_md5": a.ortholog_md5,
         "original": os.path.abspath(a.original), "subset": bool(a.subset_report),
         "shape": list(E.shape), "native_dim": int(E.shape[1]), "expected_dim": a.expected_dim,
         "finite": finite, "sd_min": float(np.nanmin(sd)), "sd_max": float(np.nanmax(sd)),
         "n_zero_var_dims": nzv, "all_zero_rows": zr,
         "obs_identical_to_original": not any("obs column" in x or "order" in x for x in f),
         "failures": f}
    if not f:
        L = ad.AnnData(X=E, obs=orig_obs.copy())
        L.var_names = [f"state_se_{i}" for i in range(E.shape[1])]
        L.uns["provenance"] = {
            "method": "STATE-SE SE-600M", "replicate_type": "fixed_pretrained_inference (seed 42)",
            "input": f"SUPPLEMENTARY cross-species: strict MGI 1:1 mouse->human orthologs "
                     f"({a.dataset_label})",
            "ortholog_md5": a.ortholog_md5}
        L.write_h5ad(lat)
        R["latent"] = lat
        R["latent_sha256"] = sha(lat)
    R["verdict"] = "PASS" if not f else "FAIL"
    json.dump(R, open(os.path.join(a.out_dir, "check_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
