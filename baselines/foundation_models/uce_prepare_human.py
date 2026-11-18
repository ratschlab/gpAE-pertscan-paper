"""UCE (4-layer) input for a human screen: Frangieh, Replogle essential, Replogle genome-wide.

CPU only; the source file is never modified. Writes <out>/uce_input.h5ad for the official UCE
script eval_single_anndata.py (commit 9c416007):
  * X = the raw integer counts (layers['counts'] if present, else X), CSR float32, all genes (UCE
    itself keeps the genes that have a human ESM2 protein embedding, matching var_names.upper());
  * var_names = the original human gene symbols;
  * obs = minimal (index = the original obs_names, no 'cell_type' column, so UCE attaches no label
    processing). UCE keeps the obs_names through its scanpy steps; uce_check.py aligns on them.

Stops with exit status 1 (and writes no input) when: the input md5 differs from --expect-md5; the
counts are not finite non-negative integers; var_names are duplicated or collide after upper()
(UCE matches on upper()); a kept gene has no human entry in species_chrom.csv (UCE would raise a
KeyError); a cell would be dropped by UCE's default filter (sc.pp.filter_genes(min_cells=10), then
sc.pp.filter_cells(min_genes=25), reproduced here exactly); a cell has zero counts in the genes UCE
keeps (its gene-sampling weights would be 0/0).

Outputs in --out (which must not exist): uce_input.h5ad and prepare_report.json (genes kept or
removed by the filter and by protein-embedding coverage, count fractions, failures).

Example (Frangieh):
    python baselines/foundation_models/uce_prepare_human.py \\
        --input data/frangieh_model_input.h5ad --expect-md5 b36e1254b3db87c31ced671d8d94f20f \\
        --model-files UCE/model_files --out runs/uce_frangieh/prep
"""
import argparse, hashlib, json, os, sys
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp


def digest(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--input", required=True)
    a.add_argument("--expect-md5", required=True)
    a.add_argument("--model-files", required=True,
                   help="the model_files folder of the UCE repository")
    a.add_argument("--out", required=True)
    a = a.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    md5 = digest(a.input, "md5")
    if md5 != a.expect_md5:
        sys.exit(f"FATAL: input md5 {md5} != {a.expect_md5}")
    import torch
    pe_path = os.path.join(a.model_files, "protein_embeddings",
                           "Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt")
    pe = set(torch.load(pe_path, map_location="cpu", weights_only=True).keys())
    ch = pd.read_csv(os.path.join(a.model_files, "species_chrom.csv"))
    chrom = set(ch.loc[ch.species == "human", "gene_symbol"])

    src = ad.read_h5ad(a.input)
    X = src.layers["counts"] if "counts" in src.layers else src.X
    X = (sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()).astype(np.float32)
    v = X.data
    f = []
    if not (np.isfinite(v).all() and (v >= 0).all() and np.array_equal(v, np.round(v))):
        sys.exit("FATAL: counts not finite non-negative integers")
    names = pd.Index(src.var_names.astype(str))
    up = names.str.upper()
    if names.duplicated().any():
        f.append(f"{int(names.duplicated().sum())} duplicated var_names")
    if up.duplicated().any():
        f.append(f"{int(up.duplicated().sum())} var_names collide after upper(): "
                 f"{sorted(set(up[up.duplicated()]))[:10]}")
    # UCE default --filter (process_raw_anndata): filter_genes(min_cells=10) THEN
    # filter_cells(min_genes=25), on all genes
    Xb = X.copy()
    Xb.eliminate_zeros()   # scanpy counts X > 0, not stored entries
    cells_per_gene = np.diff(Xb.tocsc().indptr)
    g_keep = cells_per_gene >= 10
    genes_per_cell = np.diff(Xb[:, np.flatnonzero(g_keep)].indptr)
    c_drop = int((genes_per_cell < 25).sum())
    if c_drop:
        f.append(f"{c_drop} cells would be dropped by UCE filter_cells(min_genes=25)")
    in_pe = np.asarray(up.isin(list(pe)))
    keep = g_keep & in_pe
    no_chrom = sorted(set(up[keep]) - chrom)
    if no_chrom:
        f.append(f"{len(no_chrom)} kept genes lack a human species_chrom.csv entry: "
                 f"{no_chrom[:10]}")
    Xk = Xb[:, np.flatnonzero(keep)]
    zero_cells = int((np.diff(Xk.indptr) == 0).sum())
    if zero_cells:
        f.append(f"{zero_cells} cells have zero counts in the genes UCE keeps")
    tot = float(X.sum())
    cnt = np.asarray(X.sum(0)).ravel()
    R = {"input": os.path.abspath(a.input), "input_md5": md5,
         "protein_embeddings": pe_path, "protein_embeddings_sha256": digest(pe_path),
         "n_human_pe_symbols": len(pe), "n_cells": int(src.n_obs), "n_genes": int(src.n_vars),
         "genes_removed_by_filter_min_cells10": int((~g_keep).sum()),
         "genes_without_protein_embedding": int((~in_pe).sum()),
         "genes_kept_by_uce": int(keep.sum()),
         "frac_counts_in_kept_genes": float(cnt[keep].sum() / tot),
         "cells_dropped_by_filter": c_drop, "zero_count_cells_after_gene_subset": zero_cells,
         "per_cell_kept_nonzero_genes": {"min": int(np.diff(Xk.indptr).min()),
                                         "median": float(np.median(np.diff(Xk.indptr)))},
         "examples_without_pe": list(names[~in_pe][:10]), "failures": f}
    os.makedirs(a.out)
    if not f:
        out = ad.AnnData(X=X, obs=pd.DataFrame(index=src.obs_names.astype(str)),
                         var=pd.DataFrame(index=names))
        p = os.path.join(a.out, "uce_input.h5ad")
        out.write_h5ad(p)
        R["uce_input_sha256"] = digest(p)
    R["status"] = "PREPARED" if not f else "FAILED"
    json.dump(R, open(os.path.join(a.out, "prepare_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
