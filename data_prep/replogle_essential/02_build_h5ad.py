"""Build the Replogle essential h5ad (Replogle et al. 2022, K562 essential-scale CRISPRi, day 6).

Input: K562_essential_raw_singlecell_01.h5ad from figshare plus 20029387 (00_download.sh). It holds
the authors' final cells (single-perturbation cells, the 97 core non-targeting control elements
only, depth and mitochondrial filters applied) as dense float32 raw UMI counts over their 8,563
genes. Nothing about cells or labels is re-decided here.

Labels: perturbation = the authors' target gene symbol (obs `gene`; "non-targeting" -> "control").
The library element `gene_transcript` (gene x promoter; 118 of 2,057 genes have more than one) is
kept in obs, and `guide_id` = `sgID_AB` (the dual-sgRNA pair). The partition is the cell line
(`cell_type` = "K562").

Genes and normalisation as for Shi and Frangieh: var_names = gene symbols (Ensembl IDs in
`gene_ids`). Two symbols occur twice (HSPA14, TBCE; both targets): the Ensembl ID the authors list
as the target (obs `gene_id`) keeps the plain symbol, so target matching works, and the other
becomes SYMBOL_ENSG...; then drop MT- genes and keep a gene expressed in >= 5% of cells or with a
mean count >= 1.5 in some (cell_type, perturbation) group of >= 30 cells. layers['counts'] = int32
counts, X = log1p(CP10K) over the kept genes (float64, stored as float32), ncounts = the kept-gene
total, umi_rank_z = 0 (no guide UMI counts were deposited). The dense matrix is streamed in row
chunks and converted to CSR.

Output: replogle_essential_all_cells.h5ad, 310,385 cells x 8,550 genes.

Usage: python data_prep/replogle_essential/02_build_h5ad.py \\
           --src <K562_essential_raw_singlecell_01.h5ad> \\
           --out <dir>/replogle_essential_all_cells.h5ad
"""
import argparse

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

MIN_FRAC_CELLS = 0.05
MAX_GROUP_MEAN = 1.5
MIN_GROUP_CELLS = 30
CHUNK = 20000
CELL_TYPE = "K562"
CONTROL = "control"


def chunks(n):
    for a in range(0, n, CHUNK):
        yield a, min(a + CHUNK, n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    meta = ad.read_h5ad(args.src, backed="r")
    obs_src, var_src = meta.obs.copy(), meta.var.copy()
    n_obs, n_var = meta.shape
    meta.file.close()
    assert obs_src.index.is_unique

    gene = obs_src["gene"].astype(str)
    pert = gene.where(gene != "non-targeting", CONTROL).to_numpy()
    group_id, group_names = pd.factorize(pert)
    group_n = np.bincount(group_id)
    big = group_n >= MIN_GROUP_CELLS
    print(f"source: {n_obs} cells x {n_var} genes; {len(group_names)} labels "
          f"({int((pert == CONTROL).sum())} control cells); {big.sum()} labels with >= "
          f"{MIN_GROUP_CELLS} cells",
          flush=True)

    sym = var_src["gene_name"].astype(str).copy()
    dup = sym.duplicated(keep=False)
    target_ids = set(obs_src["gene_id"].astype(str))
    for s_ in sorted(set(sym[dup])):
        ids = sym.index[sym == s_]
        owner = [i for i in ids if i in target_ids]
        assert len(owner) <= 1, f"{s_}: several Ensembl IDs are targets"
        for i in ids:
            if i not in owner:
                sym[i] = f"{s_}_{i}"
        print(f"duplicate symbol {s_}: {list(ids)} -> {[sym[i] for i in ids]}", flush=True)
    assert sym.is_unique, "gene symbols not unique after de-duplication"
    is_mt = sym.str.upper().str.startswith("MT-").to_numpy()

    # pass 1: per-gene detection and per-label sums
    n_expr = np.zeros(n_var, dtype=np.int64)
    sums = np.zeros((len(group_names), n_var), dtype=np.float64)
    with h5py.File(args.src, "r") as f:
        X = f["X"]
        assert X.shape == (n_obs, n_var)
        for a, b in chunks(n_obs):
            d = X[a:b, :]
            assert np.all(d == np.round(d)), "expected integer counts"
            n_expr += (d > 0).sum(axis=0)
            onehot = sp.csr_matrix((np.ones(b - a), (group_id[a:b], np.arange(b - a))),
                                   shape=(len(group_names), b - a))
            sums += onehot @ d.astype(np.float64)
    max_group_mean = (sums[big] / group_n[big][:, None]).max(axis=0)
    frac = n_expr / n_obs
    keep = ~is_mt & ((frac >= MIN_FRAC_CELLS) | (max_group_mean >= MAX_GROUP_MEAN))
    print(f"gene filter: {n_var} -> drop {is_mt.sum()} MT- -> keep {keep.sum()} (detection only "
          f"{int((~is_mt & (frac >= MIN_FRAC_CELLS) & (max_group_mean < MAX_GROUP_MEAN)).sum())}, "
          f"group mean only "
          f"{int((~is_mt & (frac < MIN_FRAC_CELLS) & (max_group_mean >= MAX_GROUP_MEAN)).sum())})",
          flush=True)

    # pass 2: kept genes as CSR int32
    parts = []
    with h5py.File(args.src, "r") as f:
        X = f["X"]
        for a, b in chunks(n_obs):
            d = X[a:b, :][:, keep]
            parts.append(sp.csr_matrix(d.astype(np.int32)))
    counts = sp.vstack(parts, format="csr")
    del parts
    counts.sort_indices()
    lib = np.asarray(counts.sum(axis=1)).ravel()
    assert (lib > 0).all()
    xdata = np.empty(counts.nnz, dtype=np.float32)
    # log1p(CP10K) row block by row block, no nnz-sized float64 temporary
    for a, b in chunks(n_obs):
        lo, hi = counts.indptr[a], counts.indptr[b]
        scale = np.repeat(1e4 / lib[a:b], np.diff(counts.indptr[a:b + 1]))
        xdata[lo:hi] = np.log1p(counts.data[lo:hi] * scale)
    X = sp.csr_matrix((xdata, counts.indices, counts.indptr), shape=counts.shape)
    print(f"matrix: {counts.shape}, nnz {counts.nnz:,}, median kept counts per cell "
          f"{np.median(lib):.0f}",
          flush=True)

    o = pd.DataFrame(index=obs_src.index)
    o["cell_type"] = pd.Categorical([CELL_TYPE] * n_obs)
    o["perturbation"] = pd.Categorical(pert)
    o["gene_transcript"] = obs_src["gene_transcript"].astype(str).astype("category")
    o["guide_id"] = obs_src["sgID_AB"].astype(str).astype("category")
    o["guide_type"] = pd.Categorical(np.where(pert == CONTROL, "non-targeting", "targeting"))
    o["gem_group"] = obs_src["gem_group"].astype(int).astype(str).astype("category")
    o["UMI_count_authors"] = obs_src["UMI_count"].astype(np.float64).to_numpy()
    o["core_adjusted_UMI_count"] = obs_src["core_adjusted_UMI_count"].astype(np.float64).to_numpy()
    o["mitopercent"] = obs_src["mitopercent"].astype(np.float64).to_numpy()
    o["ncounts"] = lib.astype(np.float64)
    o["umi_rank_z"] = np.float32(0.0)
    o["train_split"] = pd.Categorical(["train"] * n_obs)

    v = pd.DataFrame(index=pd.Index(sym[keep].to_numpy(), name=None))
    v["gene_ids"] = var_src.index[keep].astype(str).to_numpy()
    v["gene_symbol_authors"] = var_src["gene_name"].astype(str).to_numpy()[keep]
    for c in ["chr", "class"]:
        if c in var_src:
            v[c] = var_src[c].astype(str).to_numpy()[keep]

    out = ad.AnnData(X=X, obs=o, var=v, layers={"counts": counts})
    out.uns["source"] = ("Replogle et al. 2022 Cell, K562 essential-scale CRISPRi Perturb-seq, day "
                         "6; figshare plus 20029387 K562_essential_raw_singlecell_01.h5ad (md5 "
                         "4f1122ce1c7f13299a68df6459a266d3); authors' cells and labels; gpAE gene "
                         "filter + log1p CP10K")
    out.write_h5ad(args.out, compression="gzip")
    print(f"wrote {args.out}: {out.shape}", flush=True)

    # verification against the source dense matrix
    rng = np.random.default_rng(1)
    cells = np.sort(rng.choice(n_obs, 500, replace=False))
    kept_idx = np.flatnonzero(keep)
    back = ad.read_h5ad(args.out, backed="r")
    with h5py.File(args.src, "r") as f:
        src_rows = f["X"][cells, :][:, kept_idx]
    c = back.layers["counts"][cells]
    c = c.toarray() if sp.issparse(c) else np.asarray(c)
    x = back.X[cells]
    x = x.toarray() if sp.issparse(x) else np.asarray(x)
    assert np.array_equal(c, src_rows.astype(np.int32)), "counts differ from source"
    assert np.allclose(x, np.log1p(c / c.sum(1, keepdims=True) * 1e4),
                       atol=1e-5), "X != log1p CP10K"
    assert np.allclose(back.obs["ncounts"].to_numpy()[cells], c.sum(1))
    assert (back.obs_names == obs_src.index).all()
    assert (back.obs["perturbation"].astype(str).to_numpy() == pert).all()
    print("verified: 500 random cells x all kept genes identical to source; X == log1p CP10K; "
          "ncounts; labels",
          flush=True)


if __name__ == "__main__":
    main()
