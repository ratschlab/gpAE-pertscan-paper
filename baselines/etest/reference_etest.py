"""scPerturb E-test of every perturbation of one partition against its controls.

Runs the reference implementation, `scperturb.etest` (scperturb 0.1.0; squared Euclidean
distances in PCA space, sample_correct=True, p = max(1, #(null >= observed)) / runs) on one cell
type, one condition or one semi-synthetic screen. It keeps the cells of --cell-type, drops invalid
and composite ('+') labels, keeps the perturbations with at least --min-cells-per-pert cells plus
the controls, normalises unless --already-normalized (normalize_total to 1e4, then log1p), fits a
PCA with --n-pcs components on all kept cells and tests; numpy is seeded with --seed first.

Caveats. --pca-mask-var default (scanpy's defaults) restricts the PCA to var['highly_variable']
when the input has that column, as Santinha's label input does; --pca-mask-var none uses all
genes. The p-value cannot fall below 1/runs, so a Holm-Sidak call needs runs > n / alpha (the
script warns). scperturb permutes with numpy's global random state inside joblib threads, so a
re-run gives the same E-distances but p-values that differ by Monte Carlo error. With
--pert-chunk I/K only perturbations I, I+K, I+2K, ... (sorted) are tested, after the PCA on all
kept cells; correct the chunks together with reference_combine.py.

Outputs in --out: etest_results.tsv (one row per perturbation plus the control row: edist,
pvalue, pvalue_adj, ...), cell_counts.tsv and meta.json.

Example (Santinha, one cell type):
    python baselines/etest/reference_etest.py --h5ad santinha_label_input.h5ad \\
        --cell-type-column cell_types_broad --cell-type Interneurons \\
        --perturbation-column perturbation --control control --min-cells-per-pert 75 \\
        --n-pcs 50 --pca-mask-var none --runs 10000 --n-jobs 8 --already-normalized \\
        --out etest/santinha_Interneurons_allgenes_50pc
"""
import argparse, json, os, time
import numpy as np, pandas as pd, scanpy as sc, anndata as ad

INVALID = {"", "nan", "NaN", "None", "unassigned", "Unassigned", "multiple", "Multiple", "NA"}


def log(m): print(f"[etest] {m}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--h5ad", required=True)
    p.add_argument("--cell-type-column", required=True)
    p.add_argument("--cell-type", required=True)
    p.add_argument("--perturbation-column", required=True)
    p.add_argument("--control", required=True)
    p.add_argument("--min-cells-per-pert", type=int, required=True)
    p.add_argument("--n-pcs", type=int, default=50)
    p.add_argument("--hvg", type=int, default=0,
                   help="keep only this many highly variable genes first; 0 = all genes")
    p.add_argument("--no-pca", action="store_true",
                   help="test on the (highly variable) gene matrix itself instead of the PCA; "
                        "it is densified into obsm['X_genes'] as float64. A variant of the "
                        "reference, whose own fallback is sc.pp.pca")
    p.add_argument("--runs", type=int, default=1000)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--backend", default="threading", choices=["threading", "loky"],
                   help="joblib backend of the permutation loop. scperturb precomputes one "
                        "distance matrix per perturbation; 'threading' shares them between "
                        "workers, 'loky' copies them into every worker. Same arithmetic.")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--correction", default="holm-sidak")
    p.add_argument("--seed", type=int, default=57)
    p.add_argument("--already-normalized", action="store_true")
    p.add_argument("--pert-chunk", default=None, metavar="I/K",
                   help="test only perturbation subset I of K (0-indexed, sorted order) plus "
                        "the controls, after the PCA on all cells. Combine the chunks with "
                        "reference_combine.py; chunk q-values are local and are not used.")
    p.add_argument("--pca-mask-var", default="default", choices=["default", "none"],
                   help="'default': sc.pp.pca with scanpy's defaults, which restrict the PCA to "
                        "var['highly_variable'] when the input has that column; 'none': all "
                        "genes (mask_var=None)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    np.random.seed(a.seed)
    t_all = time.time()

    log(f"loading {a.h5ad}")
    adata = ad.read_h5ad(a.h5ad)
    log(f"  {adata.shape}")
    for c in (a.cell_type_column, a.perturbation_column):
        if c not in adata.obs.columns:
            raise SystemExit(f"column {c!r} not in obs; have {list(adata.obs.columns)}")

    ct = adata.obs[a.cell_type_column].astype(str)
    adata = adata[(ct == a.cell_type).values].copy()
    log(f"cell type {a.cell_type!r}: {adata.n_obs} cells")
    if adata.n_obs == 0:
        raise SystemExit("no cells for that cell type")

    ps = adata.obs[a.perturbation_column].astype(str)
    keep = ~ps.isin(INVALID).values & ~ps.str.contains(r"\+", na=False).values
    adata = adata[keep].copy()
    log(f"after dropping invalid/composite labels: {adata.n_obs} cells")

    vc = adata.obs[a.perturbation_column].astype(str).value_counts()
    keep_p = set(vc[vc >= a.min_cells_per_pert].index) | {a.control}
    adata = adata[adata.obs[a.perturbation_column].astype(str).isin(keep_p).values].copy()
    n_ctrl = int((adata.obs[a.perturbation_column].astype(str) == a.control).sum())
    n_pert = adata.obs[a.perturbation_column].astype(str).nunique() - 1
    log(f"after min-cells>={a.min_cells_per_pert}: {adata.n_obs} cells, "
        f"{n_pert} perturbations + control ({n_ctrl} cells)")
    if n_ctrl == 0:
        raise SystemExit(f"control {a.control!r} absent after filtering")

    # Holm-Sidak needs the smallest attainable p (1/runs) to beat alpha/n.
    need = int(np.ceil(n_pert / a.alpha))
    if a.correction.startswith("holm") and a.runs < need:
        log(f"  ** WARNING: runs={a.runs} < n/alpha={need}; with {n_pert} perturbations no "
            f"{a.correction} call is attainable (p is floored at 1/runs) **")

    if not a.already_normalized:
        log("normalize_total(1e4) + log1p")
        sc.pp.normalize_total(adata, target_sum=1e4); sc.pp.log1p(adata)

    if a.hvg:
        log(f"highly_variable_genes(n_top_genes={a.hvg})")
        sc.pp.highly_variable_genes(adata, n_top_genes=a.hvg)
        adata = adata[:, adata.var.highly_variable].copy()
        log(f"  kept {adata.n_vars} genes")

    if a.no_pca:
        import scipy.sparse as _sp
        X = adata.X
        # float64: squared Euclidean distances through the dot-product identity lose precision
        # in float32 at 2,000 dimensions
        adata.obsm["X_genes"] = np.asarray(X.todense() if _sp.issparse(X) else X, dtype=np.float64)
        obsm_key = "X_genes"
        log(f"NO PCA -- E-test runs directly on {adata.n_vars} genes "
            f"(obsm['X_genes'], {adata.obsm['X_genes'].nbytes/1e9:.2f} GB float64)")
    else:
        obsm_key = "X_pca"
        hv_present = "highly_variable" in adata.var.columns
        n_hv = int(adata.var["highly_variable"].astype(bool).sum()) if hv_present else None
        log(f"PCA n_comps={a.n_pcs} on {adata.n_vars} genes (all {adata.n_obs} cells); "
            f"var['highly_variable'] "
            f"{'present (' + str(n_hv) + ' genes)' if hv_present else 'absent'}; "
            f"pca_mask_var={a.pca_mask_var}")
        t0 = time.time()
        if a.pca_mask_var == "none":
            sc.pp.pca(adata, n_comps=a.n_pcs, mask_var=None)      # all genes
        else:
            sc.pp.pca(adata, n_comps=a.n_pcs)                      # scanpy's defaults
        log(f"  {time.time()-t0:.1f}s")
        load = np.asarray(adata.varm["PCs"])
        n_genes_pca = int((np.abs(load).sum(axis=1) > 0).sum())
        log(f"  genes with non-zero loadings: {n_genes_pca} of {adata.n_vars}")

    # Subset after the PCA, so every chunk shares one embedding, as in a single run.
    chunk = None
    if a.pert_chunk:
        i, k = (int(x) for x in a.pert_chunk.split("/"))
        chunk = (i, k)
        perts = sorted(set(adata.obs[a.perturbation_column].astype(str)) - {a.control})
        mine = set(perts[i::k])
        adata = adata[adata.obs[a.perturbation_column].astype(str)
                      .isin(mine | {a.control}).values].copy()
        n_pert = len(mine)
        log(f"chunk {i}/{k}: {n_pert} perturbations + control, {adata.n_obs} cells")

    from scperturb import etest
    log(f"scperturb.etest(dist='sqeuclidean', runs={a.runs}, correction={a.correction!r}, "
        f"sample_correct=True, n_jobs={a.n_jobs}, backend={a.backend!r})")
    from joblib import parallel_backend
    t0 = time.time()
    with parallel_backend(a.backend, n_jobs=a.n_jobs):
        df = etest(adata, obs_key=a.perturbation_column, obsm_key=obsm_key, dist="sqeuclidean",
                   control=a.control, alpha=a.alpha, runs=a.runs, sample_correct=True,
                   n_jobs=a.n_jobs, correction_method=a.correction, verbose=True)
    dt = time.time() - t0
    log(f"  etest done in {dt/60:.1f} min")

    df = df.rename_axis("perturbation").reset_index()
    df.insert(0, "cell_type", a.cell_type)
    df.to_csv(f"{a.out}/etest_results.tsv", sep="\t", index=False)

    counts = (adata.obs[a.perturbation_column].astype(str).value_counts()
              .rename_axis("perturbation").reset_index(name="n_cells"))
    counts.insert(0, "cell_type", a.cell_type)
    counts.to_csv(f"{a.out}/cell_counts.tsv", sep="\t", index=False)

    sig = int(df.get("significant_adj", pd.Series(dtype=bool)).astype(str).str.lower()
              .eq("true").sum())
    json.dump({
        "implementation": "scperturb.etest (reference)", "cell_type": a.cell_type,
        "n_cells_total": int(adata.n_obs), "n_cells_control": n_ctrl,
        "n_genes_used": int(adata.n_vars), "hvg_n_top_genes": a.hvg or None,
        "n_perts_tested": n_pert, "runs": a.runs, "alpha": a.alpha,
        "correction": a.correction, "dist": "sqeuclidean", "sample_correct": True,
        "obsm_key": obsm_key, "no_pca": bool(a.no_pca),
        "n_pcs": None if a.no_pca else a.n_pcs, "control_condition": a.control,
        "joblib_backend": a.backend,
        "pca_mask_var": None if a.no_pca else a.pca_mask_var,
        "hv_column_present": None if a.no_pca else hv_present,
        "n_hv": None if a.no_pca else n_hv,
        "n_genes_pca": None if a.no_pca else n_genes_pca, "scanpy": sc.__version__,
        "min_cells_per_perturbation": a.min_cells_per_pert, "seed": a.seed,
        "runs_needed_for_holm_sidak": need, "n_significant_adj": sig,
        "pert_chunk": a.pert_chunk, "chunk_qvalues_are_local": bool(a.pert_chunk),
        "etest_minutes": round(dt / 60, 2), "total_minutes": round((time.time()-t_all)/60, 2),
        "source_h5ad": a.h5ad,
    }, open(f"{a.out}/meta.json", "w"), indent=2)
    log(f"{sig} significant at adj alpha={a.alpha}  ->  {a.out}")


if __name__ == "__main__":
    main()
