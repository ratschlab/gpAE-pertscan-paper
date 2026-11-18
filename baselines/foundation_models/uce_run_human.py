"""Seeded UCE run on a human screen: Frangieh, Replogle essential, Replogle genome-wide.

Runs the unmodified official UCE script eval_single_anndata.py (commit 9c416007) in the same
process (runpy), after two steps:
  * every model file's sha256 is checked against <uce-repo>/model_files/DOWNLOAD_RECORDS.tsv, one
    tab-separated line per downloaded file of figshare article 24320806, version 5 (file id, name,
    bytes, md5, sha256, status, download time); the status must be MD5_OK, i.e. the file's md5
    matched figshare's computed_md5 at download;
  * Python's random, numpy's global RNG and torch are seeded with --seed. UCE samples each cell
    sentence with numpy's global RNG, which the official script does not seed; the data loader is
    not shuffled, so the RNG is consumed in cell order. One seed gives one fixed pretrained
    inference, not a training replicate.

UCE's default arguments are passed explicitly (--species human --nlayers 4 --batch_size 25
--pad_length 1536 --sample_size 1024 --output_dim 1280 --d_hid 5120 --token_dim 5120), with
absolute model-file paths so that UCE never tries a download. The UCE repository is not an
installable package, so the runner changes into --uce-repo and puts it first on sys.path.

Outputs in --dir (which must not exist): UCE's own files, among them uce_input_uce_adata.h5ad with
obsm['X_uce'] (read by uce_check.py), and run_provenance.json (seed, arguments, checksums,
package versions).

Example (Replogle essential; prepare with uce_prepare_human.py first):
    python baselines/foundation_models/uce_run_human.py --uce-repo UCE \\
        --input runs/uce_replogle_essential/prep/uce_input.h5ad \\
        --dir runs/uce_replogle_essential/uce_out --seed 42
"""
import argparse, hashlib, json, os, random, runpy, sys
import numpy as np


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--uce-repo", required=True)
    a.add_argument("--input", required=True)
    a.add_argument("--dir", required=True)
    a.add_argument("--seed", type=int, default=42)
    a = a.parse_args()
    M = os.path.join(a.uce_repo, "model_files")
    rec = {}
    for line in open(os.path.join(M, "DOWNLOAD_RECORDS.tsv")):
        fid, name, size, md5, s256, status, ts = line.rstrip("\n").split("\t")
        if status != "MD5_OK":
            sys.exit(f"FATAL: {name} download status {status}")
        rec[name] = s256
    for name in ("species_chrom.csv", "species_offsets.pkl", "all_tokens.torch",
                 "4layer_model.torch"):
        got = sha(os.path.join(M, name))
        if got != rec[name]:
            sys.exit(f"FATAL: {name} sha256 {got} != {rec[name]}")
    pe_human = os.path.join(M, "protein_embeddings",
                            "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt")
    d = a.dir.rstrip("/") + "/"
    os.makedirs(d, exist_ok=False)
    argv = ["eval_single_anndata.py", "--adata_path", os.path.abspath(a.input), "--dir", d,
            "--species", "human", "--model_loc", os.path.join(M, "4layer_model.torch"),
            "--nlayers", "4", "--batch_size", "25", "--pad_length", "1536", "--sample_size", "1024",
            "--output_dim", "1280", "--d_hid", "5120", "--token_dim", "5120",
            "--spec_chrom_csv_path", os.path.join(M, "species_chrom.csv"),
            "--token_file", os.path.join(M, "all_tokens.torch"),
            "--protein_embeddings_dir", os.path.join(M, "protein_embeddings") + "/",
            "--offset_pkl_path", os.path.join(M, "species_offsets.pkl")]
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    prov = {"seed": a.seed, "argv": argv, "uce_repo": os.path.abspath(a.uce_repo),
            "model_file_sha256": {k: rec[k] for k in sorted(rec)},
            "human_protein_embeddings_sha256": sha(pe_human), "input_sha256": sha(a.input),
            "versions": {m: __import__(m).__version__
                         for m in ("numpy", "torch", "scanpy", "anndata", "accelerate", "pandas")}}
    json.dump(prov, open(d + "run_provenance.json", "w"), indent=1)
    sys.path.insert(0, a.uce_repo)
    os.chdir(a.uce_repo)
    sys.argv = argv
    runpy.run_path(os.path.join(a.uce_repo, "eval_single_anndata.py"), run_name="__main__")


if __name__ == "__main__":
    main()
