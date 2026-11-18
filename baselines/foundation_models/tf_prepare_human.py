"""TranscriptFormer TF-Exemplar input for a human screen: Frangieh and the two Replogle screens.

CPU only; the source file is never modified. Builds the input that the transcriptformer 0.6.1
command line expects from a model-input file: X holds the raw integer counts (layers['counts'] if
present, else X) as CSR float32, without .raw; var keeps the original var_names, with
var['ensembl_id'] = the id without its version suffix; obs holds source_cell_id (the original
obs_name, the only cell key once TranscriptFormer rebuilds obs), organism = homo_sapiens and
assay = --assay, which must be a key of vocabs/assay_vocab.json (TranscriptFormer silently maps
unknown values to the "unknown" token).

Only genes whose id is in the TranscriptFormer vocabulary are written, in their original order.
This applies TranscriptFormer's own filter_to_vocabs step in advance and leaves the embedding
unchanged; it is needed because TranscriptFormer raises on duplicated ids before that step, and
some of Frangieh's non-Ensembl clone names collide once the version suffix is removed.

Stops with exit status 1, writing no input, if the input md5 differs from --expect-md5, the
counts are not non-negative integers, fewer than 95% of the ids look like ENSG ids, in-vocabulary
ids are duplicated, or a cell has zero counts in vocabulary genes. Outputs in --out (which must
not exist): tf_input.h5ad and prepare_report.json (gene and count coverage, and the share of
cells above the model's seq_len, which keep their first seq_len non-zero vocabulary genes).

Example (Replogle essential):
    python -I baselines/foundation_models/tf_prepare_human.py \\
        --input data/replogle_essential_model_input.h5ad \\
        --expect-md5 5697998522fba896615c47853fa203a0 --gene-id-col gene_ids \\
        --checkpoint checkpoints/tf_exemplar --out runs/tf_replogle_essential/prep
"""
import argparse, hashlib, json, os, re, sys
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
    a.add_argument("--gene-id-col", required=True,
                   help="Replogle essential and genome-wide: gene_ids; Frangieh: ensembl_id")
    a.add_argument("--checkpoint", required=True, help="tf_exemplar dir (config.json + vocabs/)")
    a.add_argument("--assay", default="single-cell RNA sequencing")
    a.add_argument("--out", required=True)
    a = a.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    md5 = digest(a.input, "md5")
    if md5 != a.expect_md5:
        sys.exit(f"FATAL: input md5 {md5} != {a.expect_md5}")
    cfg = json.load(open(os.path.join(a.checkpoint, "config.json")))["model"]
    dc, mc = cfg["data_config"], cfg["model_config"]
    seq_len = int(mc["seq_len"])
    aux_cols = dc.get("aux_cols")
    maps = list(dc["esm2_mappings"])
    import h5py
    vocab = set()
    for m in maps:
        with h5py.File(os.path.join(a.checkpoint, "vocabs", m), "r") as h:
            vocab |= {k.decode("utf-8") for k in h["keys"][:]}
    assay_vocab = json.load(open(os.path.join(a.checkpoint, "vocabs", "assay_vocab.json")))

    src = ad.read_h5ad(a.input)
    X = src.layers["counts"] if "counts" in src.layers else src.X
    X = (sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()).astype(np.float32)
    v = X.data
    f = []
    if not (np.isfinite(v).all() and (v >= 0).all() and np.array_equal(v, np.round(v))):
        sys.exit("FATAL: counts not finite non-negative integers")
    ids = src.var[a.gene_id_col].astype(str).str.split(".").str[0]
    ensg = ids.str.match(r"^ENSG\d+$")
    if ensg.mean() < 0.95:
        f.append(f"only {int(ensg.sum())}/{len(ids)} ids look like ENSG")
    inv = ids.isin(vocab).values
    dups = ids[inv][ids[inv].duplicated(keep=False)]
    if len(dups):
        f.append(f"{dups.nunique()} duplicated in-vocabulary Ensembl ids after version stripping: "
                 f"{sorted(set(dups))[:10]}")
    dups_out = sorted(set(ids[~inv][ids[~inv].duplicated(keep=False)]))
    Xv = X[:, np.flatnonzero(inv)]
    nz_v = np.diff(Xv.indptr)
    tot = float(X.sum())
    tot_v = float(Xv.sum())
    zero_cells = int((nz_v == 0).sum())
    if zero_cells:
        f.append(f"{zero_cells} cells with zero counts in vocabulary genes")

    obs = pd.DataFrame({"source_cell_id": src.obs_names.astype(str), "organism": "homo_sapiens"},
                       index=src.obs_names.astype(str))
    if aux_cols:
        for c in str(aux_cols).split(","):
            if c == "assay":
                if a.assay not in assay_vocab or a.assay == "unknown":
                    f.append(f"assay {a.assay!r} not a known assay_vocab key")
                obs["assay"] = a.assay
            else:
                f.append(f"checkpoint aux column {c} has no defined value")
    var = pd.DataFrame({"ensembl_id": ids.values[inv]}, index=src.var_names.astype(str)[inv])
    R = {"input": os.path.abspath(a.input), "input_md5": md5,
         "gene_id_col": a.gene_id_col, "checkpoint": os.path.abspath(a.checkpoint),
         "checkpoint_config_sha256": digest(os.path.join(a.checkpoint, "config.json")),
         "esm2_mappings": maps, "seq_len": seq_len, "aux_cols": aux_cols, "assay": a.assay,
         "n_vocab_ids": len(vocab), "n_cells": int(src.n_obs), "n_genes": int(src.n_vars),
         "n_ensg_like": int(ensg.sum()), "n_genes_in_vocab": int(inv.sum()),
         "frac_genes_in_vocab": float(inv.mean()), "frac_counts_in_vocab_genes": tot_v / tot,
         "n_genes_excluded_not_in_vocab": int((~inv).sum()),
         "duplicated_ids_among_excluded": dups_out,
         "excluded_non_ensg_examples": sorted(set(ids[~inv & ~ensg.values]))[:10],
         "per_cell_nonzero_vocab_genes": {"min": int(nz_v.min()), "median": float(np.median(nz_v)),
                                          "max": int(nz_v.max())},
         "frac_cells_truncated_at_seq_len": float((nz_v > seq_len).mean()),
         "truncation_rule": "official default sort_genes=false, randomize_genes=false: the first "
                            "seq_len NON-ZERO vocabulary genes in var order",
         "zero_vocab_count_cells": zero_cells, "failures": f}
    os.makedirs(a.out)
    if not f:
        out = ad.AnnData(X=Xv.tocsr(), obs=obs, var=var)
        p = os.path.join(a.out, "tf_input.h5ad")
        out.write_h5ad(p)
        R["tf_input_sha256"] = digest(p)
    R["status"] = "PREPARED" if not f else "FAILED"
    json.dump(R, open(os.path.join(a.out, "prepare_report.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
    sys.exit(0 if not f else 1)


if __name__ == "__main__":
    main()
