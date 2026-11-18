"""Make the Santinha label input, santinha_label_input.h5ad, from scPerturb's copy.

The steps, in order:
  1. keep the cells with an assigned perturbation;
  2. `processing`: raw counts kept in layers['counts']; cells with >= 6,000 UMIs and >= 2,700
     detected genes; genes detected in >= 3 cells whose largest mean count over perturbations is
     >= 0.4 (and whose name does not start with "MT-"); .X = log1p of counts normalised to 10,000
     per cell (scanpy normalize_total + log1p); 2,000 highly variable genes flagged (Seurat v3 on
     the counts, not subset), a PCA on them and a neighbour graph, which no model uses;
  3. `create_train_val_split`: a 60 / 40 train / validation label per cell type x perturbation
     (seed 42);
  4. `umi_rank_z`: each cell's guide UMI count (gRNA_umi_count) as a normal score of its rank within
     its cell type and guide, Phi^-1((rank - 0.5) / n);
  5. `reshuffle_train_val_within_category`: the train / validation labels permuted within each cell
     type x perturbation (seed 42).

`processing`, `create_train_val_split`, `reshuffle_train_val_within_category` and `rank_to_z` are
copied unchanged from the code that made the file. The train_split labels depend on the order in
which the steps ran and may differ from the file's; no model of the paper uses them
(`use_all_as_train: true`).

Input:  scPerturb (Zenodo record 13350497) SantinhaPlatt2023.h5ad (100,134 cells x 30,556 genes;
        00_download.sh checks it against data_prep/inputs.tsv).
Output: 39,978 cells x 6,968 genes. Needs scanpy with scikit-misc (the Seurat v3 gene selection).

    python data_prep/santinha/01_make_strict.py SantinhaPlatt2023.h5ad santinha_label_input.h5ad
"""
import argparse

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import norm
from sklearn.model_selection import train_test_split


# ---- the processing functions that made the file, verbatim
# ------------------------------------------------------

def processing(adata_in, 
               min_counts=1000, 
               min_genes=100,
               normalization_method='library_size', 
               target_sum=1e4, 
               min_cells=3, 
               max_mean_expression = 0.2, 
               zscore=False, 
               subsample=False, 
               subsample_key='perturbation', 
               N_min=200, 
               n_var_max=2000,
               hvg=True, 
               hvg_method='seurat_v3', 
               hvg_flavor='seurat_v3', 
               layer_to_choose_hvg='counts',
               pca_on_hvg=True):

    adata = adata_in.copy()
    
    adata.layers['counts'] = adata.X.copy()
    
    sc.pp.filter_cells(adata, min_counts=min_counts)
    sc.pp.filter_cells(adata, min_genes=min_genes)
    
    print("Number of features before gene filtering:", adata.n_vars)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    
    print("Number of features after stage 1 filtering:", adata.n_vars)

    X_array = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    X_df = pd.DataFrame(X_array, index=adata.obs.index, columns=adata.var.index)
    mean_counts_per_gene = X_df.groupby(adata.obs["perturbation"]).mean()
    max_mean_per_gene = mean_counts_per_gene.max()
    genes_to_remove = max_mean_per_gene.index[
        (max_mean_per_gene < max_mean_expression) |
        (max_mean_per_gene.index.astype(str).str.startswith("MT-"))
    ]
    print(f"Removing {len(genes_to_remove)} genes due to low max expression (<1) or MT prefix.")
    adata = adata[:, ~adata.var.index.isin(genes_to_remove)].copy()
    
    print("Number of features after stage 2 filtering:", adata.n_vars)
    
    # Normalization
    if normalization_method == 'library_size':
        print("Normalizing by library size")
        sc.pp.normalize_total(adata, target_sum=target_sum)
    elif normalization_method == 'CLR_features':
        print("Normalizing by CLR features")
        if sparse.issparse(adata.X):
            adata.X = adata.X.toarray()
        adata.X = np.where(adata.X > 0, adata.X, 1e-9)
        geometric_mean = np.exp(np.mean(np.log(adata.X), axis=0))
        adata.X = np.log1p(adata.X / geometric_mean)
    elif normalization_method == 'CLR_cells':
        print("Normalizing by CLR cells")
        if sparse.issparse(adata.X):
            adata.X = adata.X.toarray()
        adata.X = np.where(adata.X > 0, adata.X, 1e-9)
        geometric_mean = np.exp(np.mean(np.log(adata.X), axis=1, keepdims=True))
        adata.X = np.log1p(adata.X / geometric_mean)
    elif normalization_method == 'none':
        print("No normalization")
        pass
    else:
        raise ValueError("Unsupported normalization method.")
    
    if normalization_method not in ['CLR_features', 'CLR_cells','none']:
        print("log transformation")
        sc.pp.log1p(adata)
    
    # Optional z-score scaling
    if zscore:
        print("Z-score scaling")
        sc.pp.scale(adata)

    # HVG detection and optional PCA/neighboring on HVGs
    if hvg:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_var_max, subset=False, flavor=hvg_flavor,
                                    layer=layer_to_choose_hvg)
        if pca_on_hvg:
            sc.pp.pca(adata, mask_var="highly_variable")
            sc.pp.neighbors(adata, use_rep="X_pca")
    
    adata.uns['processed'] = True
    return adata


def create_train_val_split(
    adata,
    split_columns,
    train_size=0.8,
    random_state=None
):

    if isinstance(split_columns, str):
        split_columns = [split_columns]

    adata.obs["train_split"] = None

    unique_combinations = adata.obs.groupby(split_columns).indices

    for group, indices in unique_combinations.items():
        if len(indices) < 2:
            continue

        indices = adata.obs.index[indices]

        train_indices, val_indices = train_test_split(
            indices,
            train_size=train_size,
            random_state=random_state
        )

        adata.obs.loc[train_indices, "train_split"] = "train"
        adata.obs.loc[val_indices, "train_split"] = "val"

    return adata


# ---- the functions of the step that made the file, verbatim
# -----------------------------------------------------

def reshuffle_train_val_within_category(
    adata,
    group_cols=("cell_types_broad", "perturbation"),
    status_col="train_split",
    random_state: int | None = 0,
    inplace: bool = False,
):
    """
    Make a copy of `adata` (unless `inplace=True`) and randomly reshuffle the values
    of `obs[status_col]` *within each group* defined by `group_cols`. This preserves
    the train/val counts per group exactly.

    Returns:
      - if inplace=False: (adata_shuffled, before_counts, after_counts)
      - if inplace=True : (before_counts, after_counts)
    """
    import numpy as np
    import pandas as pd

    # choose target
    ad = adata if inplace else adata.copy()

    # guards
    for c in group_cols:
        if c not in ad.obs.columns:
            raise KeyError(f"`{c}` not found in adata.obs.")
    if status_col not in ad.obs.columns:
        raise KeyError(f"`{status_col}` not found in adata.obs.")

    # keep dtype info if categorical
    status = ad.obs[status_col]
    cat_dtype = status.dtype if pd.api.types.is_categorical_dtype(status) else None

    # summary before (for sanity)
    before = (
        ad.obs.groupby(list(group_cols))[status_col]
        .value_counts()
        .unstack(fill_value=0)
        .sort_index()
    )

    rng = np.random.default_rng(random_state)

    # permute labels inside each group
    obs = ad.obs  # alias
    for _, sub in obs.groupby(list(group_cols), sort=False):
        idx = sub.index  # index labels for this group
        labels = sub[status_col].to_numpy()
        if labels.size <= 1:
            continue  # nothing to shuffle
        permuted = rng.permutation(labels)
        obs.loc[idx, status_col] = permuted

    # restore categorical dtype (same categories/order) if needed
    if cat_dtype is not None:
        obs[status_col] = pd.Categorical(
            obs[status_col],
            categories=cat_dtype.categories,
            ordered=cat_dtype.ordered,
        )

    # summary after
    after = (
        ad.obs.groupby(list(group_cols))[status_col]
        .value_counts()
        .unstack(fill_value=0)
        .sort_index()
    )

    return (ad, before, after) if not inplace else (before, after)


def rank_to_z(x: pd.Series) -> pd.Series:
    r = x.rank(method="average")
    p = (r - 0.5) / len(r)
    return pd.Series(norm.ppf(p), index=x.index)


# ---- the steps, in order
# ------------------------------------------------------------------------------------------

def main():
    ap = (argparse.ArgumentParser(description="The Santinha label input from scPerturb's "
                                              "SantinhaPlatt2023.h5ad"))
    ap.add_argument("input", help="scPerturb's SantinhaPlatt2023.h5ad")
    ap.add_argument("output", help="where to write the label input (santinha_label_input.h5ad)")
    a = ap.parse_args()

    adata = sc.read_h5ad(a.input)
    adata_filtered = adata[adata.obs["perturbation"] != 'nan'].copy()
    strict = processing(adata_filtered,
                        min_counts=6000,
                        min_genes=2700,
                        normalization_method='library_size',
                        target_sum=1e4,
                        min_cells=3,
                        max_mean_expression=0.4,
                        zscore=False,
                        subsample=False,
                        subsample_key='perturbation',
                        N_min=200,
                        n_var_max=2000,
                        hvg=True,
                        hvg_method='seurat_v3',
                        hvg_flavor='seurat_v3',
                        layer_to_choose_hvg='counts',
                        pca_on_hvg=True)
    strict = create_train_val_split(strict, split_columns=["cell_types_broad", "perturbation"],
                                    train_size=0.6,
                                    random_state=42)
    strict.obs["umi_rank_z"] = (strict.obs.groupby(["cell_types_broad", "guide_id"])
                                ["gRNA_umi_count"].transform(rank_to_z))
    strict, before, after = reshuffle_train_val_within_category(strict,
                                                                group_cols=("cell_types_broad",
                                                                        "perturbation"),
                                                                status_col="train_split",
                                                                random_state=42, inplace=False)
    assert before.equals(after)
    print(f"{strict.n_obs} cells x {strict.n_vars} genes (the paper's file: 39,978 x 6,968)")
    strict.write(a.output)


if __name__ == "__main__":
    main()
