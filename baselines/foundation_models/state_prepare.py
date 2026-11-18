"""STATE (SE-600M) input for one dataset: the raw counts with the dataset's cells, obs and genes.

CPU only; the source file is never modified. Builds a STATE input h5ad whose X holds the raw counts
(layers['counts'] if present, else X after an integer check), with the same cells and obs in the
same order and var_names = the source var_names unchanged. STATE maps genes by exact string match
of var_names to the keys of protein_embeddings.pt (arc-state 0.10.2, emb/data/loader.py); it falls
back to a var column it detects itself only when no var_name matches. The input is the
model-input file for the human screens (Frangieh, Replogle essential and genome-wide) and the
output of state_orthologs.py for the mouse screens (Shi, Santinha).

--expect-md5 (optional) stops the script on a mismatch. --min-exact-gene-frac (default 0.5) gates
the run: below it the report is written with status INSUFFICIENT_NATIVE_SUPPORT and the script
exits with status 3 without writing an input (Shi's mouse symbols give 4 of 11,727; hence the
ortholog step). --dataset only labels the report.

Outputs in --out (which must not exist): state_input.h5ad and prepare_report.json (md5 and sha256
of the inputs; exact gene coverage, i.e. genes whose var_name is a protein-embedding key; exact
count coverage, the share of all counts in those genes; coverage without regard to case, for
information only and never used for mapping).

Example (Frangieh):
    python baselines/foundation_models/state_prepare.py \\
        --input data/frangieh_model_input.h5ad --dataset frangieh \\
        --protein-embeddings SE-600M/protein_embeddings.pt --out runs/state_frangieh \\
        --expect-md5 b36e1254b3db87c31ced671d8d94f20f --min-exact-gene-frac 0.5
"""
import argparse, hashlib, json, os, sys, time
import anndata as ad, numpy as np, torch
from scipy import sparse


def digest(p, alg):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--input", required=True)
    a.add_argument("--dataset", required=True,
                   choices=["shi", "santinha", "frangieh", "replogle_essential",
                            "replogle_genome_wide"])
    a.add_argument("--protein-embeddings", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--expect-md5", default=None)
    a.add_argument("--min-exact-gene-frac", type=float, default=0.5)
    a = a.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists")
    os.makedirs(a.out)
    t0 = time.time()
    R = {"dataset": a.dataset, "input": os.path.abspath(a.input),
         "input_md5": digest(a.input, "md5"), "input_sha256": digest(a.input, "sha256"),
         "protein_embeddings": os.path.abspath(a.protein_embeddings),
         "protein_embeddings_sha256": digest(a.protein_embeddings, "sha256")}
    if a.expect_md5 and R["input_md5"] != a.expect_md5:
        sys.exit(f"FATAL: md5 {R['input_md5']} != expected {a.expect_md5}")
    src = ad.read_h5ad(a.input)
    if "counts" in src.layers:
        C, R["counts_source"] = src.layers["counts"], "layers['counts']"
    else:
        C, R["counts_source"] = src.X, "X"
    C = sparse.csr_matrix(C)
    d = C.data   # ALL stored values are checked (finite, non-negative, integer-valued)
    if d.size and (not np.isfinite(d).all() or np.any(d < 0)
                   or not np.all(np.equal(d, np.floor(d)))):
        sys.exit("FATAL: counts source is not finite non-negative integer-valued over all stored "
                 "values")
    R["n_stored_values_checked"] = int(d.size)
    assert src.obs_names.is_unique and src.var_names.is_unique, "obs/var names must be unique"
    keys = set(torch.load(a.protein_embeddings, map_location="cpu", weights_only=False).keys())
    genes = np.asarray(src.var_names.astype(str))
    exact = np.array([g in keys for g in genes])
    up = {k.upper() for k in keys}
    ci = np.array([g.upper() in up for g in genes])
    colsum = np.asarray(C.sum(axis=0)).ravel().astype(np.float64)
    tot = colsum.sum()
    R.update(n_cells=int(src.n_obs), n_genes=int(src.n_vars), n_protein_keys=len(keys),
             exact_genes=int(exact.sum()), exact_gene_frac=float(exact.mean()),
             exact_count_frac=float(colsum[exact].sum() / tot) if tot else None,
             case_insensitive_genes_INFO_ONLY=int(ci.sum()),
             case_insensitive_count_frac_INFO_ONLY=float(colsum[ci].sum() / tot) if tot else None,
             unmatched_top_by_counts=[str(g)
                                      for g in genes[~exact][np.argsort(-colsum[~exact])][:25]],
             obs_columns=list(map(str, src.obs.columns)))
    if R["exact_gene_frac"] < a.min_exact_gene_frac:
        R["status"] = "INSUFFICIENT_NATIVE_SUPPORT"
        R["min_exact_gene_frac"] = a.min_exact_gene_frac
        R["decision"] = ("native run REJECTED; any ortholog fallback is a separate, explicitly "
                         "labelled supplementary input (no case conversion)")
        json.dump(R, open(f"{a.out}/prepare_report.json", "w"), indent=1)
        print(json.dumps(R, indent=1))
        sys.exit(3)
    out = ad.AnnData(X=C.astype(np.float32), obs=src.obs.copy(), var=src.var.copy())
    out.write_h5ad(f"{a.out}/state_input.h5ad")
    R.update(state_input_sha256=digest(f"{a.out}/state_input.h5ad", "sha256"), status="PREPARED",
             seconds=round(time.time() - t0, 1))
    json.dump(R, open(f"{a.out}/prepare_report.json", "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
