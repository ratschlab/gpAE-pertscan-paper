"""UCE (4-layer) and TranscriptFormer TF-Exemplar inputs for a mouse screen: Shi, Santinha.

The mouse version of uce_prepare_human.py and tf_prepare_human.py, with the same stopping rules:
  * UCE: species mouse; the gene support is UCE's mouse ESM2 protein-embedding file
    (Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt, matched without regard to case, as UCE
    does) and the species_chrom.csv rows of species 'mouse'.
  * TranscriptFormer: gene symbols are mapped to ENSMUSG ids with --symbol-map, the features table
    of the 10x Cell Ranger reference mm10-3.0.0 (exact match; symbols listed twice stay unmapped),
    and only genes in TranscriptFormer's mus_musculus vocabulary are written.
  * The counts are read straight from layers/counts (CSR or CSC), so the Shi file fits in memory.

The source file is never modified. The script stops before reading the data when the input md5
differs from --expect-md5 or when --out exists; when a stopping rule fires it writes only the
report and exits with status 1. Outputs in --out: uce_input.h5ad or tf_input.h5ad, and
prepare_report.json (gene coverage, count fractions, failures).

Examples (Santinha):
    python baselines/foundation_models/prepare_mouse.py --model uce \\
        --input data/santinha_model_input.h5ad --expect-md5 0a15ca52cd7534d951c84f0a52e85ad0 \\
        --model-files UCE/model_files --out runs/uce_santinha/prep
    python baselines/foundation_models/prepare_mouse.py --model tf \\
        --input data/santinha_model_input.h5ad --expect-md5 0a15ca52cd7534d951c84f0a52e85ad0 \\
        --checkpoint checkpoints/tf_exemplar \\
        --symbol-map gene_maps/10x_mm10-3.0.0_features_GSE216909_S3_B2.tsv.gz \\
        --out runs/tf_santinha/prep
"""
import argparse
import hashlib
import json
import os
import sys

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.experimental import read_elem


def digest(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def read_counts(path):
    """obs, var and the counts as CSR float32 of an anndata h5ad; counts = layers['counts']
    (required)."""
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
        g = f["layers"]["counts"]
        enc = g.attrs.get("encoding-type")
        if enc not in ("csr_matrix", "csc_matrix"):
            sys.exit(f"FATAL: layers/counts is {enc}, expected csr_matrix or csc_matrix")
        shape = tuple(int(x) for x in g.attrs["shape"])
        cls = sp.csr_matrix if enc == "csr_matrix" else sp.csc_matrix   # Santinha stores CSC
        X = cls((g["data"][...].astype(np.float32), g["indices"][...], g["indptr"][...]),
                shape=shape).tocsr()
    return obs, var, X


def check_counts(X):
    v = X.data
    if not (np.isfinite(v).all() and (v >= 0).all() and np.array_equal(v, np.round(v))):
        sys.exit("FATAL: counts not finite non-negative integers")


def prep_uce(a, obs, var, X, R):
    import torch
    pe_path = os.path.join(a.model_files, "protein_embeddings",
                           "Mus_musculus.GRCm39.gene_symbol_to_embedding_ESM2.pt")
    pe = {k.lower() for k in torch.load(pe_path, map_location="cpu", weights_only=True).keys()}
    ch = pd.read_csv(os.path.join(a.model_files, "species_chrom.csv"))
    chrom = {s.lower() for s in ch.loc[ch.species == "mouse", "gene_symbol"].astype(str)}
    f = []
    names = pd.Index(var.index.astype(str))
    low = names.str.lower()
    if names.duplicated().any():
        f.append(f"{int(names.duplicated().sum())} duplicated var_names")
    if low.duplicated().any():
        f.append(f"{int(low.duplicated().sum())} var_names collide after lower(): "
                 f"{sorted(set(low[low.duplicated()]))[:10]}")
    # UCE default --filter (process_raw_anndata): filter_genes(min_cells=10) THEN
    # filter_cells(min_genes=25)
    Xb = X.copy()
    Xb.eliminate_zeros()
    cells_per_gene = np.diff(Xb.tocsc().indptr)
    g_keep = cells_per_gene >= 10
    genes_per_cell = np.diff(Xb[:, np.flatnonzero(g_keep)].indptr)
    c_drop = int((genes_per_cell < 25).sum())
    if c_drop:
        f.append(f"{c_drop} cells would be dropped by UCE filter_cells(min_genes=25)")
    in_pe = np.asarray(low.isin(list(pe)))
    keep = g_keep & in_pe
    no_chrom = sorted(set(low[keep]) - chrom)
    if no_chrom:
        f.append(f"{len(no_chrom)} kept genes lack a mouse species_chrom.csv entry: "
                 f"{no_chrom[:10]}")
    Xk = Xb[:, np.flatnonzero(keep)]
    zero_cells = int((np.diff(Xk.indptr) == 0).sum())
    if zero_cells:
        f.append(f"{zero_cells} cells have zero counts in the genes UCE keeps")
    tot = float(X.sum())
    cnt = np.asarray(X.sum(0)).ravel()
    R.update({"species": "mouse", "protein_embeddings": pe_path,
              "protein_embeddings_sha256": digest(pe_path), "n_mouse_pe_symbols": len(pe),
              "genes_removed_by_filter_min_cells10": int((~g_keep).sum()),
              "genes_without_protein_embedding": int((~in_pe).sum()),
              "genes_kept_by_uce": int(keep.sum()),
              "frac_counts_in_kept_genes": float(cnt[keep].sum() / tot),
              "cells_dropped_by_filter": c_drop,
              "zero_count_cells_after_gene_subset": zero_cells,
              "per_cell_kept_nonzero_genes": {"min": int(np.diff(Xk.indptr).min()),
                                              "median": float(np.median(np.diff(Xk.indptr)))},
              "examples_without_pe": list(names[~in_pe][:10]), "failures": f})
    if f:
        return None
    return (ad.AnnData(X=X, obs=pd.DataFrame(index=obs.index.astype(str)),
                       var=pd.DataFrame(index=names)), "uce_input.h5ad")


def prep_tf(a, obs, var, X, R):
    cfg = json.load(open(os.path.join(a.checkpoint, "config.json")))["model"]
    dc, mc = cfg["data_config"], cfg["model_config"]
    seq_len = int(mc["seq_len"])
    aux_cols = dc.get("aux_cols")
    with h5py.File(os.path.join(a.checkpoint, "vocabs", "mus_musculus_gene.h5"), "r") as h:
        vocab = {k.decode("utf-8") for k in h["keys"][:]}
    assay_vocab = json.load(open(os.path.join(a.checkpoint, "vocabs", "assay_vocab.json")))
    m = pd.read_csv(a.symbol_map, sep="\t", header=None, names=["ens", "sym", "type"], dtype=str)
    m = m[m.type == "Gene Expression"]
    dup_sym = set(m.sym[m.sym.duplicated(keep=False)])
    m = m[~m.sym.isin(dup_sym)].set_index("sym").ens
    f = []
    names = pd.Index(var.index.astype(str))
    ids = names.map(lambda s: m.get(s, ""))
    ids = pd.Series(np.asarray(ids, dtype=object)).fillna("").astype(str)
    inv = ids.isin(vocab).to_numpy()
    dups = ids[inv][ids[inv].duplicated(keep=False)]
    if len(dups):
        f.append(f"{dups.nunique()} duplicated in-vocabulary Ensembl ids: {sorted(set(dups))[:10]}")
    Xv = X[:, np.flatnonzero(inv)]
    nz_v = np.diff(Xv.indptr)
    tot, tot_v = float(X.sum()), float(Xv.sum())
    zero_cells = int((nz_v == 0).sum())
    if zero_cells:
        f.append(f"{zero_cells} cells with zero counts in vocabulary genes")
    o = pd.DataFrame({"source_cell_id": obs.index.astype(str), "organism": "mus_musculus"},
                     index=obs.index.astype(str))
    if aux_cols:
        for c in str(aux_cols).split(","):
            if c == "assay":
                if a.assay not in assay_vocab or a.assay == "unknown":
                    f.append(f"assay {a.assay!r} not a known assay_vocab key")
                o["assay"] = a.assay
            else:
                f.append(f"checkpoint aux column {c} has no defined value")
    v = pd.DataFrame({"ensembl_id": ids.values[inv]}, index=names[inv])
    R.update({"organism": "mus_musculus", "symbol_map": os.path.abspath(a.symbol_map),
              "symbol_map_md5": digest(a.symbol_map, "md5"),
              "symbol_map_note": "10x Cell Ranger mm10-3.0.0 (Ensembl 93) features table; "
                                 "symbols present twice there are left unmapped",
              "n_symbol_map_dup_symbols": len(dup_sym),
              "checkpoint": os.path.abspath(a.checkpoint),
              "checkpoint_config_sha256": digest(os.path.join(a.checkpoint, "config.json")),
              "seq_len": seq_len, "aux_cols": aux_cols, "assay": a.assay,
              "n_vocab_ids_mouse": len(vocab),
              "n_genes_mapped_to_ensembl": int((ids != "").sum()),
              "n_genes_in_vocab": int(inv.sum()),
              "frac_genes_in_vocab": float(inv.mean()), "frac_counts_in_vocab_genes": tot_v / tot,
              "unmapped_top_by_counts": [
                  str(g)
                  for g in names[~inv][np.argsort(-np.asarray(X.sum(0)).ravel()[~inv])][:20]],
              "per_cell_nonzero_vocab_genes": {"min": int(nz_v.min()),
                                               "median": float(np.median(nz_v)),
                                               "max": int(nz_v.max())},
              "frac_cells_truncated_at_seq_len": float((nz_v > seq_len).mean()),
              "truncation_rule": "official default sort_genes=false, randomize_genes=false: the "
                                 "first seq_len NON-ZERO vocabulary genes in var order",
              "zero_vocab_count_cells": zero_cells, "failures": f})
    if f:
        return None
    return ad.AnnData(X=Xv.tocsr(), obs=o, var=v), "tf_input.h5ad"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True, choices=["uce", "tf"])
    a.add_argument("--input", required=True)
    a.add_argument("--expect-md5", required=True)
    a.add_argument("--model-files", default=None, help="UCE model_files dir")
    a.add_argument("--checkpoint", default=None, help="TF tf_exemplar dir")
    a.add_argument("--symbol-map", default=None, help="10x features.tsv.gz (ENSMUSG, symbol, type)")
    a.add_argument("--assay", default="single-cell RNA sequencing")
    a.add_argument("--out", required=True)
    a = a.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    md5 = digest(a.input, "md5")
    if md5 != a.expect_md5:
        sys.exit(f"FATAL: input md5 {md5} != {a.expect_md5}")
    obs, var, X = read_counts(a.input)
    check_counts(X)
    R = {"model": a.model, "input": os.path.abspath(a.input), "input_md5": md5,
         "counts_source": "layers['counts'] (h5py CSR)",
         "n_cells": int(X.shape[0]), "n_genes": int(X.shape[1])}
    res = prep_uce(a, obs, var, X, R) if a.model == "uce" else prep_tf(a, obs, var, X, R)
    os.makedirs(a.out)
    if res is not None:
        out, fname = res
        p = os.path.join(a.out, fname)
        out.write_h5ad(p)
        R[fname.replace(".h5ad", "_sha256")] = digest(p)
    R["status"] = "PREPARED" if res is not None else "FAILED"
    json.dump(R, open(os.path.join(a.out, "prepare_report.json"), "w"), indent=1, default=str)
    print(json.dumps(R, indent=1, default=str))
    sys.exit(0 if res is not None else 1)


if __name__ == "__main__":
    main()
