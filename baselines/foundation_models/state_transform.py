"""Seeded STATE (SE-600M) embedding of a prepared input (all datasets).

Calls arc-state 0.10.2's own `state emb transform` implementation
(state._cli._emb._transform.run_emb_transform) with identical arguments, after two steps:
  1. the sha256 of the checkpoint, config.yaml and protein_embeddings.pt are checked against the
     model folder's DOWNLOAD_MANIFEST.json (se600m_download_manifest.json in this folder, copied
     into the SE-600M folder); a mismatch stops the run, and the checkpoint must be the manifest
     folder's se600m_epoch16.ckpt;
  2. Python's random, numpy, torch and CUDA are seeded with --seed.
STATE builds each cell sentence by random gene sampling (torch.randperm / torch.randint in
state/emb/data/loader.py), and its command line exposes no seed, so the seed is set here. The
output is one fixed-seed inference per dataset, not a training seed.

All arguments of `state emb transform` are accepted (--model-folder, --checkpoint, --input,
--output, --embed-key, --batch-size, ...), plus --seed and --download-manifest.

Outputs: STATE writes --output (the input AnnData with the embedding in obsm[--embed-key]); this
script also writes <output>.provenance.json (seed, checksum checks, arguments, torch version, GPU).

Example (Replogle essential; prepare with state_prepare.py first):
    python baselines/foundation_models/state_transform.py --seed 42 \\
        --download-manifest SE-600M/DOWNLOAD_MANIFEST.json --model-folder SE-600M \\
        --checkpoint SE-600M/se600m_epoch16.ckpt \\
        --input runs/state_replogle_essential/state_input.h5ad \\
        --output runs/state_replogle_essential/state_output.h5ad --embed-key X_state_se \\
        --batch-size 64
"""
import argparse, hashlib, json, os, random, sys, time
import numpy as np, torch
from state._cli._emb._transform import add_arguments_transform, run_emb_transform


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    add_arguments_transform(p)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--download-manifest", required=True)
    a = p.parse_args()
    m = json.load(open(a.download_manifest))
    d = os.path.dirname(os.path.abspath(a.download_manifest))
    checks = {}
    for f, path in (("se600m_epoch16.ckpt", a.checkpoint),
                    ("protein_embeddings.pt", os.path.join(d, "protein_embeddings.pt")),
                    ("config.yaml", os.path.join(d, "config.yaml"))):
        got = sha(path)
        want = m["files"][f]["sha256"]
        checks[f] = {"path": os.path.abspath(path), "sha256": got, "ok": got == want}
        if got != want:
            sys.exit(f"FATAL: {f} sha256 {got} != manifest {want}")
    if os.path.abspath(a.checkpoint) != os.path.join(d, "se600m_epoch16.ckpt"):
        sys.exit("FATAL: checkpoint is not the manifest's se600m_epoch16.ckpt")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    prov = {"seed": a.seed, "seeded": ["random", "numpy", "torch", "torch.cuda"],
            "repo": m["repo"], "revision": m["revision"], "hash_checks": checks, "argv": sys.argv,
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "note": "one fixed-seed inference run; gene-sentence sampling is stochastic in "
                    "STATE-SE",
            "started": time.time()}
    print(json.dumps(prov, indent=1), flush=True)
    run_emb_transform(a)
    prov["finished"] = time.time()
    json.dump(prov, open(a.output + ".provenance.json", "w"), indent=1)
    print("STATE_TRANSFORM_DONE", flush=True)


if __name__ == "__main__":
    main()
