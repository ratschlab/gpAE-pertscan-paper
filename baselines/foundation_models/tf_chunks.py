"""Split a TranscriptFormer input into row chunks, and merge the chunk outputs back in order.

For inputs too large for TranscriptFormer's in-memory loader, which densifies the whole matrix and
tokenises every cell before it starts. Splitting does not change the embeddings: each cell is
embedded from its own counts only, and this configuration has no step over the whole dataset
(filter_to_vocabs is applied by the prepare step, no cell is filtered, normalize_to_scale is 0,
clip_counts acts per cell, sort_genes and randomize_genes are off). The prediction DataLoader is
not shuffled and the batch size is 4; every chunk boundary is a multiple of 4, so each cell sits
in the same batch, with the same partners, as in an unsplit run.

  split: writes <out-dir>/chunk_<i>.h5ad and <out-dir>/chunks.json (row ranges, cell ids, sha256).
  merge: reads <chunks-dir>/out_<i>/tf_exemplar_embeddings.h5ad (the CLI output of chunk i) and
         writes one AnnData in TranscriptFormer's output layout (obs with source_cell_id,
         obsm['embeddings']), rows in input order. Stops if any chunk's source_cell_id differ from
         its input rows.

Examples (Shi):
    python baselines/foundation_models/tf_chunks.py split \\
        --input runs/tf_shi/prep/tf_input.h5ad --n-chunks 6 --out-dir runs/tf_shi/chunks
    python baselines/foundation_models/tf_chunks.py merge --chunks-dir runs/tf_shi/chunks \\
        --out runs/tf_shi/tf_out/tf_exemplar_embeddings.h5ad
"""
import argparse
import hashlib
import json
import os
import sys

import anndata as ad
import numpy as np
import pandas as pd

BATCH = 4


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def split(a):
    if os.path.exists(a.out_dir):
        sys.exit(f"FATAL: {a.out_dir} exists")
    src = ad.read_h5ad(a.input)
    n = src.n_obs
    step = int(np.ceil(n / a.n_chunks / BATCH)) * BATCH
    os.makedirs(a.out_dir)
    rec = {"input": os.path.abspath(a.input), "input_sha256": sha(a.input), "n_obs": n,
           "batch": BATCH, "chunks": []}
    for i, s in enumerate(range(0, n, step)):
        e = min(n, s + step)
        p = os.path.join(a.out_dir, f"chunk_{i}.h5ad")
        src[s:e].copy().write_h5ad(p)
        rec["chunks"].append({"i": i, "start": s, "stop": e, "file": p, "sha256": sha(p),
                              "first_id": str(src.obs["source_cell_id"].iloc[s]),
                              "last_id": str(src.obs["source_cell_id"].iloc[e - 1])})
        print(f"chunk {i}: rows {s}-{e}", flush=True)
    json.dump(rec, open(os.path.join(a.out_dir, "chunks.json"), "w"), indent=1)


def merge(a):
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    rec = json.load(open(os.path.join(a.chunks_dir, "chunks.json")))
    obs, emb, fails = [], [], []
    for c in rec["chunks"]:
        i = c["i"]
        out = os.path.join(a.chunks_dir, f"out_{i}", "tf_exemplar_embeddings.h5ad")
        T = ad.read_h5ad(out)
        inp = ad.read_h5ad(c["file"], backed="r")
        want = inp.obs["source_cell_id"].astype(str).values
        got = T.obs["source_cell_id"].astype(str).values
        if len(got) != c["stop"] - c["start"] or not np.array_equal(got, want):
            fails.append(f"chunk {i}: source_cell_id differ from its input rows")
        obs.append(T.obs.reset_index(drop=True))
        emb.append(np.asarray(T.obsm["embeddings"], dtype=np.float32))
        inp.file.close()
    if fails:
        sys.exit("FATAL: " + "; ".join(fails))
    o = pd.concat(obs, ignore_index=True)
    o.index = o.index.astype(str)
    E = np.concatenate(emb, axis=0)
    if E.shape[0] != rec["n_obs"]:
        sys.exit(f"FATAL: merged rows {E.shape[0]} != input {rec['n_obs']}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    M = ad.AnnData(obs=o, obsm={"embeddings": E})
    M.uns["fm_chunked"] = {"chunks": len(rec["chunks"]), "input_sha256": rec["input_sha256"],
                           "batch": BATCH}
    M.write_h5ad(a.out)
    print(f"merged {len(rec['chunks'])} chunks -> {a.out} {E.shape}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("split")
    s.add_argument("--input", required=True)
    s.add_argument("--n-chunks", type=int, required=True)
    s.add_argument("--out-dir", required=True)
    m = sp.add_parser("merge")
    m.add_argument("--chunks-dir", required=True)
    m.add_argument("--out", required=True)
    a = p.parse_args()
    split(a) if a.cmd == "split" else merge(a)


if __name__ == "__main__":
    main()
