"""Strict one-to-one mouse-to-human ortholog input for STATE, for the mouse screens Shi, Santinha.

STATE (SE-600M) matches genes by exact human symbol (only 4 of Shi's 11,727 mouse symbols match),
so the mouse screens get a cross-species input built from the MGI report
HOM_MouseHumanSequence.rpt (--mgi). A mouse feature is kept only if
  1. its exact, case-sensitive mouse symbol is in MGI (no synonyms, no case conversion);
  2. its homology class (DB Class Key) holds exactly one mouse and exactly one human gene;
  3. that mouse symbol and that human symbol each occur in exactly one MGI class;
  4. no other mouse feature maps to the same human symbol.
Every other feature is removed, with its reason; nothing is collapsed or summed. Kept features
keep their integer counts (layers['counts'] if present, else X), all cells, the cell order and
obs; var_names become the human symbols. The written file is read back and compared. CPU only.

Outputs in a new --out folder (read-only files): <out-name>, the STATE input; OUTPUT_MD5, its md5
for state_prepare.py; ortholog_mapping_table.tsv (every mouse feature; column shi_feature holds
the mouse feature name for every dataset); ortholog_build_report.json. Exit status 0: built;
3: built, but a cell has no retained counts (STATE cannot embed it); 1: failure.

Example (Santinha):
    python baselines/foundation_models/state_orthologs.py \\
        --input data/santinha_model_input.h5ad \\
        --expect-sha256 "$(sha256sum data/santinha_model_input.h5ad | cut -c1-64)" \\
        --mgi gene_maps/HOM_MouseHumanSequence.rpt --expect-mgi-sha256 <sha256 of the report> \\
        --mgi-retrieved-utc gene_maps/HOM_MouseHumanSequence.retrieved_utc \\
        --state-protein-embeddings SE-600M/protein_embeddings.pt \\
        --out runs/state_santinha/ortho --out-name santinha_human_ortholog_counts.h5ad
"""
import argparse, hashlib, json, os, stat, sys
from collections import Counter
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp


def digest(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def strict_one_to_one(mgi):
    """Return {mouse_symbol: row dict} for the strict 1:1 classes and a {mouse_symbol: reason} map
    for the rest."""
    mgi = mgi.rename(columns={"DB Class Key": "cls", "Common Organism Name": "org",
                              "Symbol": "sym"})
    mo = mgi[mgi.org == "mouse, laboratory"]
    hu = mgi[mgi.org == "human"]
    n_mo = mo.groupby("cls").size()
    n_hu = hu.groupby("cls").size()
    mo_cls_count = mo.groupby("sym").cls.nunique()
    hu_cls_count = hu.groupby("sym").cls.nunique()
    hu_first = hu.drop_duplicates("cls").set_index("cls")
    hu_syms = hu.groupby("cls").sym.apply(lambda x: sorted(set(x))).to_dict()
    partners = mo.groupby("sym").cls.apply(
        lambda cs: "|".join(sorted({h for c in cs for h in hu_syms.get(c, [])}))).to_dict()
    ok, reason = {}, {}
    for _, r in mo.iterrows():
        s, c = r.sym, r.cls
        nm, nh = int(n_mo.get(c, 0)), int(n_hu.get(c, 0))
        if mo_cls_count[s] > 1:
            reason[s] = "mouse_symbol_in_multiple_classes"
            continue
        if nh == 0:
            reason[s] = "mouse_only_class"
            continue
        if nm == 1 and nh > 1:
            reason[s] = "one_to_many"
            continue
        if nm > 1 and nh == 1:
            reason[s] = "many_to_one"
            continue
        if nm > 1 and nh > 1:
            reason[s] = "many_to_many"
            continue
        h = hu_first.loc[c]   # the class's only human row (nm == nh == 1 here)
        if hu_cls_count[h.sym] > 1:
            reason[s] = "many_to_one_across_classes"
            continue
        ok[s] = {"human_symbol": h.sym, "mgi_class_key": c, "mouse_mgi_id": r["Mouse MGI ID"],
                 "mouse_entrez": r["EntrezGene ID"], "human_hgnc_id": h["HGNC ID"],
                 "human_entrez": h["EntrezGene ID"]}
    return ok, reason, partners, {
        "mgi_mouse_rows": int(len(mo)), "mgi_human_rows": int(len(hu)),
        "mgi_classes": int(mgi.cls.nunique()), "strict_1to1_mouse_symbols": len(ok),
        "excluded_mgi_mouse_symbols_by_reason": dict(Counter(reason.values()))}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--input", required=True)
    a.add_argument("--expect-sha256", required=True)
    a.add_argument("--mgi", required=True)
    a.add_argument("--expect-mgi-sha256", required=True)
    a.add_argument("--mgi-retrieved-utc", required=True,
                   help="file holding the UTC retrieval timestamp")
    a.add_argument("--state-protein-embeddings", default=None,
                   help="optional: report STATE vocabulary coverage")
    a.add_argument("--out", required=True)
    a.add_argument("--out-name", default="human_ortholog_counts.h5ad")
    a = a.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    in_sha = digest(a.input)
    if in_sha != a.expect_sha256:
        sys.exit(f"FATAL: input sha256 {in_sha} != {a.expect_sha256}")
    mgi_sha = digest(a.mgi)
    if mgi_sha != a.expect_mgi_sha256:
        sys.exit(f"FATAL: MGI sha256 {mgi_sha} != {a.expect_mgi_sha256}")
    mgi = pd.read_csv(a.mgi, sep="\t", dtype=str, keep_default_na=False)
    ok, mgi_reason, partners, mgi_summary = strict_one_to_one(mgi)
    mgi_mouse_syms = set(mgi.loc[mgi["Common Organism Name"] == "mouse, laboratory", "Symbol"])

    src = ad.read_h5ad(a.input)
    X = src.layers["counts"] if "counts" in src.layers else src.X
    X = sp.csr_matrix(X) if not sp.issparse(X) else X.tocsr()
    v = X.data
    if not (np.isfinite(v).all() and (v >= 0).all() and np.array_equal(v, np.round(v))):
        sys.exit("FATAL: counts not finite non-negative integers")
    if src.var_names.duplicated().any():
        sys.exit("FATAL: duplicated Shi var_names")
    gene_counts = np.asarray(X.sum(0)).ravel()
    total = float(gene_counts.sum())

    rows = []
    for j, g in enumerate(src.var_names.astype(str)):
        if g in ok:
            st, why, m = "candidate", "", ok[g]
        elif g in mgi_reason:
            st, why, m = "removed", mgi_reason[g], {}
        elif g not in mgi_mouse_syms:
            st, why, m = "removed", "no_mgi_mouse_symbol", {}
        else:
            st, why, m = "removed", "unclassified", {}
        rows.append({"shi_feature": g, "status": st, "reason": why,
                     "counts_total": float(gene_counts[j]),
                     "mgi_human_partners": partners.get(g, ""), **m})
    T = pd.DataFrame(rows)
    dup = T.status.eq("candidate") & T.human_symbol.duplicated(keep=False)
    T.loc[dup, ["status", "reason"]] = ["removed", "duplicate_human_target"]
    T.loc[T.status == "candidate", "status"] = "retained"
    keep = np.flatnonzero(T.status.eq("retained").values)
    if "unclassified" in set(T.reason):
        sys.exit("FATAL: unclassified mapping state")

    Y = X[:, keep].tocsr()
    var = T.iloc[keep][["shi_feature", "mgi_class_key", "mouse_mgi_id", "mouse_entrez",
                        "human_hgnc_id", "human_entrez"]].copy()
    var = var.rename(columns={"shi_feature": "mouse_symbol"})
    var.index = pd.Index(T.iloc[keep].human_symbol.values, name=None)
    if var.index.duplicated().any():
        sys.exit("FATAL: duplicate human symbols survived")
    out = ad.AnnData(X=Y, obs=src.obs.copy(), var=var)
    out.obs_names = src.obs_names

    cell_tot = np.asarray(X.sum(1)).ravel()
    cell_keep = np.asarray(Y.sum(1)).ravel()
    frac = np.divide(cell_keep, cell_tot, out=np.zeros_like(cell_keep, dtype=float),
                     where=cell_tot > 0)
    zero_cells = int((cell_keep == 0).sum())
    by_reason = T.groupby(T.reason.replace("", "retained")).agg(
        n_genes=("shi_feature", "size"), counts=("counts_total", "sum"))
    by_reason["frac_counts"] = by_reason.counts / total
    vocab = None
    if a.state_protein_embeddings:
        import torch
        keys = set(torch.load(a.state_protein_embeddings, map_location="cpu",
                              weights_only=False).keys())
        inv = out.var_names.isin(list(keys))
        vocab = {"protein_embeddings": os.path.abspath(a.state_protein_embeddings),
                 "protein_embeddings_sha256": digest(a.state_protein_embeddings),
                 "retained_in_state_vocab": int(inv.sum()),
                 "retained_not_in_state_vocab": int((~inv).sum()),
                 "frac_retained_genes_in_vocab": float(inv.mean()),
                 "frac_all_counts_in_vocab_genes": float(np.asarray(Y[:, np.flatnonzero(inv)].sum())
                                                         / total),
                 "note": "STATE drops non-vocabulary genes itself; they are kept here so the "
                         "mapping stays model-agnostic"}
        out.var["in_state_vocab"] = inv

    os.makedirs(a.out)
    out.uns["ortholog_provenance"] = {
        "mapping": "MGI HOM_MouseHumanSequence.rpt strict 1:1 (exact mouse symbol)",
        "mgi_sha256": mgi_sha, "input_sha256": in_sha, "supplementary_cross_species": True}
    h5 = os.path.join(a.out, a.out_name)
    out.write_h5ad(h5, compression="gzip", compression_opts=1)
    # Verify every retained count after writing, in bounded blocks.
    reread = ad.read_h5ad(h5, backed="r")
    assert reread.obs_names.equals(src.obs_names) and reread.var_names.equals(out.var_names)
    for col in src.obs:
        assert np.array_equal(reread.obs[col].astype(str), src.obs[col].astype(str)), col
    for start in range(0, src.n_obs, 4096):
        block = reread.X[start:start+4096].tocsr()
        assert (block != X[start:start+4096, :][:, keep]).nnz == 0, start
    reread.file.close()
    md5 = digest(h5, "md5")
    T.to_csv(os.path.join(a.out, "ortholog_mapping_table.tsv"), sep="\t", index=False)
    R = {"status": "BUILT" if zero_cells == 0 else "BUILT_ZERO_COUNT_CELLS",
         "input": os.path.abspath(a.input), "input_sha256": in_sha,
         "mgi": {"path": os.path.abspath(a.mgi), "sha256": mgi_sha,
                 "retrieved_utc": open(a.mgi_retrieved_utc).read().strip(),
                 "url": "https://www.informatics.jax.org/downloads/reports/"
                        "HOM_MouseHumanSequence.rpt",
                 **mgi_summary},
         "rules": ["exact case-sensitive current MGI mouse symbol",
                   "class has exactly 1 mouse + 1 human gene",
                   "mouse and human symbols each in exactly one class",
                   "human symbol targeted by exactly one Shi feature",
                   "no collapsing, summing, synonyms or case conversion"],
         "n_cells": int(out.n_obs), "n_shi_features": int(src.n_vars), "n_retained": int(len(keep)),
         "frac_genes_retained": len(keep) / src.n_vars, "total_counts": total,
         "frac_counts_retained": float(Y.sum()) / total,
         "removed_by_reason": {k: {"n_genes": int(r.n_genes), "counts": float(r.counts),
                                   "frac_counts": float(r.frac_counts)}
                               for k, r in by_reason.iterrows()},
         "per_cell_retained_count_frac": {"min": float(frac.min()),
                                          "p01": float(np.quantile(frac, 0.01)),
                                          "median": float(np.median(frac)),
                                          "max": float(frac.max())},
         "cells_with_zero_retained_counts": zero_cells, "state_vocab": vocab,
         "output": os.path.join(a.out, os.path.basename(h5)), "temporary_output": h5,
         "full_count_readback_exact": True, "all_obs_columns_exact": True, "output_md5": md5,
         "output_sha256": digest(h5)}
    open(os.path.join(a.out, "OUTPUT_MD5"), "w").write(md5 + "\n")
    json.dump(R, open(os.path.join(a.out, "ortholog_build_report.json"), "w"), indent=1)
    for f in os.listdir(a.out):
        p = os.path.join(a.out, f)
        os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    print(json.dumps(R, indent=1))
    sys.exit(0 if zero_cells == 0 else 3)


if __name__ == "__main__":
    main()
