"""Build the Frangieh h5ad from scPerturb's copy of Frangieh et al. 2021 (Perturb-CITE-seq).

Input: scPerturb's copy of the authors' SCP1064 deposit (Zenodo 13350497; 00_download.sh), an RNA
and a protein file. The RNA file holds the authors' post-QC cells (218,331 cells x 23,712 genes of
raw UMI counts) and their per-cell annotations `perturbation_2` (condition), `MOI`, `sgRNA` and
`UMI_count`.

scPerturb's own `perturbation` and `nperts` columns are not used: they label the 23,028 cells with
no guide and 18,618 multi-gene cells with one control guide as "control", and give 49,273
multi-gene cells only their first gene. Only MOI == 1 cells are kept, whose single guide is the
authors' `sgRNA` call. Non-targeting guides (NO_SITE_*) form one control; each intergenic guide
(ONE_NON-GENE_SITE_*) stays its own label. The three culture conditions of this one melanoma line
are the partition (`cell_type`).

Gene filter and normalisation are those of the other datasets: drop MT- genes; keep a gene
expressed in >= 5% of kept cells or with a mean count >= 1.5 in some (condition, perturbation)
group of >= 30 cells; X = log1p(CP10K) over the kept genes (float64, stored as float32);
layers['counts'] = int32 counts; ncounts = the kept-gene total. umi_rank_z is 0 for every cell, as
no guide UMI counts were deposited. The protein counts and the authors' UMAP go to obsm. The matrix
is streamed in gene chunks, so only the kept cells x kept genes are held in memory.

Output: frangieh_all_cells.h5ad, 126,966 MOI-1 cells x 9,562 genes.

Usage: python data_prep/frangieh/01_build_h5ad.py --rna <RNA.h5ad> --protein <protein.h5ad> \\
           --out <dir>/frangieh_all_cells.h5ad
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
CHUNK = 1000
CONDITION_TO_CT = {"Control": "untreated", "IFNγ": "IFNg", "Co-culture": "coculture"}


def guide_labels(sg):
    sg = sg.astype(str)
    gtype = np.where(sg.str.startswith("NO_SITE"), "non-targeting",
                     np.where(sg.str.startswith("ONE_NON-GENE_SITE"), "intergenic", "targeting"))
    pert = np.where(gtype == "targeting", sg.str.rsplit("_", n=1).str[0],
                    np.where(gtype == "non-targeting", "control", sg))
    return gtype, pert


def stream_columns(f, keep_rows, new_row, genes):
    """Yield (gene indices, data, row indices) of kept cells for chunks of CSC columns."""
    X = f["X"]
    indptr = X["indptr"][:]
    for g0 in range(0, len(genes), CHUNK):
        g1 = min(g0 + CHUNK, len(genes))
        lo, hi = indptr[g0], indptr[g1]
        data = X["data"][lo:hi]
        rows = X["indices"][lo:hi]
        assert np.all(data == np.round(data)), "expected integer UMI counts"
        col = np.repeat(np.arange(g0, g1), np.diff(indptr[g0:g1 + 1]))
        m = keep_rows[rows]
        yield col[m], data[m].astype(np.int32), new_row[rows[m]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rna", required=True)
    p.add_argument("--protein", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    obs_all = ad.read_h5ad(args.rna, backed="r").obs.copy()
    var_all = ad.read_h5ad(args.rna, backed="r").var.copy()
    keep_rows = (obs_all["MOI"].astype(str) == "1").to_numpy()
    n = int(keep_rows.sum())
    new_row = np.full(len(obs_all), -1, dtype=np.int64)
    new_row[keep_rows] = np.arange(n)
    obs = obs_all[keep_rows].copy()
    gtype, pert = guide_labels(obs["sgRNA"])
    group_key = obs["perturbation_2"].astype(str) + "|" + pd.Series(pert, index=obs.index)
    group_id, group_names = pd.factorize(group_key)
    group_n = np.bincount(group_id)
    big = group_n >= MIN_GROUP_CELLS
    print(f"kept MOI==1 cells: {n} of {len(obs_all)}; groups {len(group_names)} ({big.sum()} with "
          f">= {MIN_GROUP_CELLS} cells)")

    genes = var_all.index.to_numpy()
    n_genes = len(genes)
    # pass 1: gene statistics on kept cells
    n_expr = np.zeros(n_genes, dtype=np.int64)
    max_group_mean = np.zeros(n_genes)
    with h5py.File(args.rna, "r") as f:
        for col, data, rows in stream_columns(f, keep_rows, new_row, genes):
            n_expr += np.bincount(col, minlength=n_genes)
            g0 = col.min() if len(col) else 0
            width = (col.max() - g0 + 1) if len(col) else 0
            sums = np.bincount(group_id[rows] * width + (col - g0), weights=data,
                               minlength=len(group_names) * width).reshape(len(group_names), width)
            means = sums[big] / group_n[big][:, None]
            max_group_mean[g0:g0 + width] = np.maximum(max_group_mean[g0:g0 + width],
                                                       means.max(axis=0))
    frac = n_expr / n
    is_mt = pd.Index(genes).str.startswith("MT-")
    keep_gene = ~is_mt & ((frac >= MIN_FRAC_CELLS) | (max_group_mean >= MAX_GROUP_MEAN))
    print(f"gene filter: {n_genes} -> drop {is_mt.sum()} MT- -> keep {keep_gene.sum()} (frac only "
          f"{(~is_mt & (frac >= MIN_FRAC_CELLS) & (max_group_mean < MAX_GROUP_MEAN)).sum()}, "
          f"group-mean only "
          f"{(~is_mt & (frac < MIN_FRAC_CELLS) & (max_group_mean >= MAX_GROUP_MEAN)).sum()})")

    # pass 2: fill preallocated CSC arrays (entries arrive in column order), then convert to CSR
    col_ptr = np.concatenate([[0], np.cumsum(n_expr[keep_gene])]).astype(np.int64)
    csc_data = np.empty(col_ptr[-1], dtype=np.int32)
    csc_rows = np.empty(col_ptr[-1], dtype=np.int32)
    pos = 0
    with h5py.File(args.rna, "r") as f:
        for col, data, rows in stream_columns(f, keep_rows, new_row, genes):
            m = keep_gene[col]
            k = int(m.sum())
            csc_data[pos:pos + k] = data[m]
            csc_rows[pos:pos + k] = rows[m]
            pos += k
    assert pos == col_ptr[-1]
    counts = sp.csc_matrix((csc_data, csc_rows, col_ptr), shape=(n, int(keep_gene.sum()))).tocsr()
    del csc_data, csc_rows
    counts.sort_indices()
    lib = np.asarray(counts.sum(axis=1)).ravel()
    scale = (1e4 / lib).astype(np.float64)
    X = sp.csr_matrix((np.log1p(counts.data * np.repeat(scale,
                                                        np.diff(counts.indptr))).astype(np.float32),
                       counts.indices, counts.indptr), shape=counts.shape)
    print(f"matrix: {counts.shape}, nnz {counts.nnz:,}, median kept counts per cell "
          f"{np.median(lib):.0f}")

    out_obs = pd.DataFrame(index=obs.index)
    out_obs["cell_type"] = pd.Categorical(obs["perturbation_2"].astype(str).map(CONDITION_TO_CT))
    out_obs["condition"] = obs["perturbation_2"].astype(str).values
    out_obs["perturbation"] = pd.Categorical(pert)
    out_obs["guide_id"] = pd.Categorical(obs["sgRNA"].astype(str).values)
    out_obs["guide_type"] = pd.Categorical(gtype)
    out_obs["MOI"] = obs["MOI"].astype(int).values
    out_obs["UMI_count_authors"] = obs["UMI_count"].astype(float).values
    out_obs["ncounts"] = lib.astype(np.float64)
    out_obs["umi_rank_z"] = np.float32(0.0)  # no guide UMI counts deposited: uniform weights
    out_obs["train_split"] = "train"
    var = var_all.loc[keep_gene, ["ensembl_id"]].copy()

    prot = ad.read_h5ad(args.protein)
    assert (prot.obs_names == obs_all.index).all()
    pm = prot.X[keep_rows]
    pm = pm.toarray() if sp.issparse(pm) else np.asarray(pm)
    protein = pd.DataFrame(pm.astype(np.float32), index=obs.index,
                           columns=prot.var_names.astype(str))

    out = ad.AnnData(X=X, obs=out_obs, var=var, layers={"counts": counts},
                     obsm={"X_umap_authors": obs[["umap_x",
                                                  "umap_y"]].astype(np.float32).to_numpy(),
                           "protein_counts": protein})
    out.uns["source"] = ("Frangieh, Izar et al. Nat Genet 2021 (SCP1064) via scPerturb Zenodo "
                         "13350497; "
                         "MOI==1 cells, authors' sgRNA calls; gpAE gene filter + log1p CP10K")
    out.uns["condition_to_cell_type"] = CONDITION_TO_CT
    out.write_h5ad(args.out, compression="gzip")
    print(f"wrote {args.out}: {out.shape}")
    print(out.obs.groupby(["cell_type", "guide_type"], observed=True).size().unstack().to_string())


if __name__ == "__main__":
    main()
