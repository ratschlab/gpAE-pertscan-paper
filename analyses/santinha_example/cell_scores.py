"""Per-cell tables of the Santinha example (Fig. 3d-f, Extended Data Fig. 3a): perturbation scores,
Wilcoxon genes and the pseudo-posteriors stored with the gpAE latents.

Uses the Santinha model input (38,941 cells: the 84 perturbation-cell type pairs with at least 76
cells and 2,155 controls) and the four seed-42 latents (CRPS, gpAE-CRPS, NB-VAE, gpAE-NB) to write:
  - the cells and their pair, and the pseudo-posterior stored with each gpAE latent (obs
    `posterior`, the out-of-fold output of gpAE's nnNU classifiers during training);
  - per pair, the Wilcoxon test of its cells against its cell type's controls (scanpy, no tie
    correction; own target and renamed symbols removed): top 200 genes, DEG count at BH q < 0.05;
  - per pair with arrayed data, its top 25 arrayed DEGs (FDR < 0.05, ranked by FDR, then |logFC|);
  - per guide-labelled cell, the mean absolute control-standardised expression (mean and population
    s.d. of the cell type's controls) over the pair's top 25 Wilcoxon genes (`score_wilcox25`) or
    top 25 arrayed genes (`score_arrayed25`).

Inputs: --model-input santinha_model_input.h5ad (data_prep/santinha; .X is log1p of counts per
10,000); --latent <model>=<.h5ad> for crps_unw, crps_gpae, nb_unw and nb_gpae (the model input's
cells, in any order); --arrayed arrayed_truth.csv (labels/tables/santinha of the data deposit:
the arrayed pseudobulk results of Santinha et al.). Outputs (in a new folder): cells.tsv.gz,
posteriors_stored.tsv.gz, wilcoxon_top_genes.tsv, wilcoxon_pair_summary.tsv,
arrayed_top_genes.tsv, pert_scores.tsv.gz, RUN_INFO.json and MD5_inputs.tsv.

Example:
    python -m analyses.santinha_example.cell_scores --model-input santinha_model_input.h5ad \\
        --latent crps_unw=crps_unw.h5ad --latent crps_gpae=crps_gpae.h5ad \\
        --latent nb_unw=nb_unw.h5ad --latent nb_gpae=nb_gpae.h5ad \\
        --arrayed arrayed_truth.csv --out santinha_cell_scores
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

T0 = time.time()

CT_COL, PERT_COL, CTRL = "cell_types_broad", "perturbation", "control"
CTS = ["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"]
VALIDATED = {"Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l"}
N_TOP = 25
# Own-target exclusion: the perturbation symbol plus its current MGI symbol where the gene was
# renamed. Only symbols in var_names can be removed; which ones were removed is written per pair
# (wilcoxon_pair_summary.tsv).
ALIASES = {"Ufd1l": ["Ufd1"], "Dgcr14": ["Ess2"], "Sept5": ["Septin5"], "Tango2": ["Tmem55"],
           "Dgcr2": ["Idd"]}
EXPECT = dict(n_cells=38941, n_pairs=84, n_controls=2155)
MODELS = ("crps_unw", "crps_gpae", "nb_unw", "nb_gpae")


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def parse_latents(items):
    """['model=path', ...] -> {model: path} in the order of MODELS."""
    out = {}
    for it in items:
        model, sep, path = it.partition("=")
        if not sep or model not in MODELS:
            raise SystemExit(f"--latent expects <model>=<path>, model in {MODELS}; got {it!r}")
        out[model] = path
    missing = [m for m in MODELS if m not in out]
    if missing:
        raise SystemExit(f"--latent missing for {missing}")
    return {m: out[m] for m in MODELS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-input", required=True, help="santinha_model_input.h5ad")
    ap.add_argument("--latent", action="append", required=True, metavar="MODEL=PATH")
    ap.add_argument("--arrayed", required=True, help="arrayed_truth.csv")
    ap.add_argument("--expect-md5", default=None, help="refuse a model input with another md5")
    ap.add_argument("--out", required=True, help="new output folder")
    a = ap.parse_args()
    latents = parse_latents(a.latent)
    if os.path.exists(a.out):
        sys.exit(f"REFUSE: {a.out} exists")
    os.makedirs(a.out)
    import anndata as ad
    import scanpy as sc
    import sklearn
    import scipy

    info = dict(host=platform.node(), python=sys.version.split()[0], numpy=np.__version__,
                pandas=pd.__version__, scanpy=sc.__version__, anndata=ad.__version__,
                sklearn=sklearn.__version__, scipy=scipy.__version__,
                threads=os.environ.get("OMP_NUM_THREADS"), n_top=N_TOP, aliases=ALIASES)
    md5s = []

    # ------------------------------------------------------------------ model input
    log(f"md5 {a.model_input}")
    m = md5(a.model_input)
    md5s.append(("model_input_h5ad", a.model_input, m))
    if a.expect_md5 and m != a.expect_md5:
        sys.exit(f"model input md5 mismatch {m} != {a.expect_md5}")
    A = ad.read_h5ad(a.model_input)
    log(f"model input: {A.n_obs} cells x {A.n_vars} genes; layers {list(A.layers.keys())}")
    assert A.n_obs == EXPECT["n_cells"], A.n_obs
    obs = A.obs[[CT_COL, PERT_COL]].astype(str).copy()
    obs["is_control"] = obs[PERT_COL] == CTRL
    obs["pair_id"] = np.where(obs.is_control, "", obs[CT_COL] + "|" + obs[PERT_COL])
    pairs = sorted(set(obs.loc[~obs.is_control, "pair_id"]))
    assert len(pairs) == EXPECT["n_pairs"], len(pairs)
    assert int(obs.is_control.sum()) == EXPECT["n_controls"], int(obs.is_control.sum())
    assert set(obs[CT_COL]) == set(CTS)
    cells = obs.rename(columns={CT_COL: "cell_type", PERT_COL: "perturbation"})
    cells.index.name = "cell_id"
    cells.to_csv(f"{a.out}/cells.tsv.gz", sep="\t")
    # what X is (documented, not assumed)
    X = A.X
    xs = X[:2000].toarray() if sp.issparse(X) else np.asarray(X[:2000])
    rs = np.asarray(X[:2000].sum(axis=1)).ravel()
    cnt = A.layers["counts"]
    cs = np.asarray(cnt[:2000].sum(axis=1)).ravel()
    info["X_summary"] = dict(sparse=bool(sp.issparse(X)), dtype=str(X.dtype),
                             max_first2000=float(xs.max()),
                             integer_valued_first2000=bool(np.allclose(xs, np.round(xs))),
                             rowsum_first2000_median=float(np.median(rs)),
                             expm1_rowsum_first2000_median=float(
                                 np.median(np.expm1(xs).sum(axis=1))),
                             counts_rowsum_first2000_median=float(np.median(cs)))
    log(f"X summary: {info['X_summary']}")

    # ---------------------------------------------------------- latents: cells, stored posteriors
    post_rows, lat_info = [], {}
    for name, path in latents.items():
        m = md5(path)
        md5s.append((f"latent_{name}", path, m))
        L = ad.read_h5ad(path)
        same_order = bool((L.obs_names == A.obs_names).all()) if L.n_obs == A.n_obs else False
        same_set = set(L.obs_names) == set(A.obs_names)
        lat_info[name] = dict(n_obs=int(L.n_obs), n_dims=int(L.n_vars),
                              same_order_as_model_input=same_order, same_cell_set=same_set,
                              obs_columns=list(map(str, L.obs.columns)))
        log(f"{name}: {L.n_obs} x {L.n_vars}, same cells {same_set}, same order {same_order}")
        if not same_set:
            sys.exit(f"{name}: cell set differs from the model input")
        L = L[A.obs_names].copy()          # align to the model input's order (no-op if identical)
        # labels must agree
        assert (L.obs[CT_COL].astype(str).values == obs[CT_COL].values).all()
        assert (L.obs[PERT_COL].astype(str).values == obs[PERT_COL].values).all()
        if "posterior" in L.obs.columns:
            p = L.obs["posterior"].astype(float).values
            lat_info[name]["posterior_nonzero"] = int((p != 0).sum())
            if (p != 0).any():
                post_rows.append(pd.DataFrame({"cell_id": A.obs_names, "model": name,
                                               "posterior": p}))
        del L
    if post_rows:
        pd.concat(post_rows).to_csv(f"{a.out}/posteriors_stored.tsv.gz", sep="\t", index=False,
                                    float_format="%.8g")
    info["latents"] = lat_info

    # ------------------------------------------------------------------ Wilcoxon per cell type
    genes = np.asarray(A.var_names)
    gset = set(genes)
    top_rows, summ_rows, gene_lists = [], [], {}
    for ct in CTS:
        mask = (obs[CT_COL] == ct).values
        sub = A[mask].copy()
        t1 = time.time()
        sc.tl.rank_genes_groups(sub, groupby=PERT_COL, reference=CTRL, method="wilcoxon",
                                use_raw=False, n_genes=sub.n_vars, tie_correct=False)
        log(f"Wilcoxon {ct}: {time.time() - t1:.0f}s")
        perts = sorted(set(sub.obs[PERT_COL].astype(str)) - {CTRL})
        for p in perts:
            d = sc.get.rank_genes_groups_df(sub, group=p)
            d = d.rename(columns={"names": "gene", "scores": "wilcox_score",
                                  "logfoldchanges": "logfc", "pvals": "pval", "pvals_adj": "qval"})
            excl_candidates = [p] + ALIASES.get(p, [])
            excluded = [g for g in excl_candidates if g in gset]
            target_rank = None
            d = d.assign(abs_score=d.wilcox_score.abs()).sort_values(
                ["qval", "pval", "abs_score", "gene"],
                ascending=[True, True, False, True]).reset_index(drop=True)
            for g in excluded:
                hit = np.where(d.gene.values == g)[0]
                if len(hit):
                    target_rank = int(hit[0]) + 1
            kept = d[~d.gene.isin(excluded)].reset_index(drop=True)
            kept["rank"] = np.arange(1, len(kept) + 1)
            pid = f"{ct}|{p}"
            gene_lists[pid] = kept.gene.values[:N_TOP].tolist()
            top = kept.head(200).copy()
            top.insert(0, "pair_id", pid)
            top.insert(1, "cell_type", ct)
            top.insert(2, "perturbation", p)
            top_rows.append(top[["pair_id", "cell_type", "perturbation", "rank", "gene",
                                 "wilcox_score", "logfc", "pval", "qval"]])
            summ_rows.append(dict(pair_id=pid, cell_type=ct, perturbation=p,
                                  n_cells=int(((obs[CT_COL] == ct) & (obs[PERT_COL] == p)).sum()),
                                  n_ctrl=int(((obs[CT_COL] == ct) & obs.is_control).sum()),
                                  target_symbols_checked=";".join(excl_candidates),
                                  target_symbols_removed=";".join(excluded),
                                  target_rank_before_removal=target_rank,
                                  n_deg_q05_target_removed=int((kept.qval < 0.05).sum()),
                                  qval_of_25th_gene=float(kept.qval.iloc[N_TOP - 1]),
                                  n_top_genes_used=len(gene_lists[pid])))
        del sub
    pd.concat(top_rows).to_csv(f"{a.out}/wilcoxon_top_genes.tsv", sep="\t", index=False,
                               float_format="%.6g")
    S = pd.DataFrame(summ_rows)
    assert len(S) == EXPECT["n_pairs"] and set(S.pair_id) == set(pairs)

    # ------------------------------------------------------------------ arrayed top genes (9 pairs)
    arr = pd.read_csv(a.arrayed)
    md5s.append(("arrayed_truth_csv", os.path.abspath(a.arrayed), md5(a.arrayed)))
    arr_lists, arr_rows = {}, []
    for (p, ct), g in arr.groupby(["pert", "ct"]):
        pid = f"{ct}|{p}"
        if pid not in set(pairs):
            continue
        excl = [p] + ALIASES.get(p, [])
        g = g[(g.FDR < 0.05) & g.gene.isin(gset) & ~g.gene.isin(excl)].copy()
        g["abs_logfc"] = g.logFC.abs()
        g = g.sort_values(["FDR", "abs_logfc", "gene"],
                          ascending=[True, False, True]).reset_index(drop=True)
        n_avail = len(g)
        g = g.head(N_TOP)
        arr_lists[pid] = g.gene.tolist()
        for i, r in g.iterrows():
            arr_rows.append(dict(pair_id=pid, cell_type=ct, perturbation=p, rank=i + 1,
                                 gene=r.gene, arrayed_logFC=r.logFC, arrayed_FDR=r.FDR,
                                 n_arrayed_deg_fdr05_in_screen_genes=n_avail))
    pd.DataFrame(arr_rows).to_csv(f"{a.out}/arrayed_top_genes.tsv", sep="\t", index=False,
                                  float_format="%.6g")
    S["has_arrayed"] = S.pair_id.isin(arr_lists)
    S["validated"] = S.perturbation.isin(VALIDATED)
    S["overlap_wilcox25_arrayed25"] = [
        len(set(gene_lists[p]) & set(arr_lists.get(p, []))) if p in arr_lists else np.nan
        for p in S.pair_id]
    S.to_csv(f"{a.out}/wilcoxon_pair_summary.tsv", sep="\t", index=False, float_format="%.6g")
    log(f"arrayed pairs: {sorted(arr_lists)}")

    # ---------------------------------------------------------- per-cell perturbation scores
    gidx = {g: i for i, g in enumerate(genes)}
    sc_rows = []
    for ct in CTS:
        ctrl_mask = ((obs[CT_COL] == ct) & obs.is_control).values
        Xc = A.X[ctrl_mask]
        mu = np.asarray(Xc.mean(axis=0)).ravel()
        if sp.issparse(Xc):
            X2 = Xc.copy()
            X2.data **= 2
            msq = np.asarray(X2.mean(axis=0)).ravel()
        else:
            msq = np.mean(np.asarray(Xc) ** 2, axis=0).ravel()
        sd = np.sqrt(np.maximum(msq - mu ** 2, 0.0))       # population sd (ddof 0)
        sd[sd == 0] = 1.0
        for pid in [p for p in pairs if p.startswith(ct + "|")]:
            pmask = (obs.pair_id == pid).values
            out = {"cell_id": A.obs_names[pmask], "pair_id": pid}
            for label, lists in (("score_wilcox25", gene_lists), ("score_arrayed25", arr_lists)):
                if pid not in lists:
                    out[label] = np.full(int(pmask.sum()), np.nan)
                    continue
                ii = np.array([gidx[g] for g in lists[pid]])
                Xp = A.X[pmask][:, ii]
                Xp = Xp.toarray() if sp.issparse(Xp) else np.asarray(Xp)
                out[label] = np.mean(np.abs((Xp - mu[ii][None, :]) / sd[ii][None, :]), axis=1)
            sc_rows.append(pd.DataFrame(out))
    P = pd.concat(sc_rows)
    assert len(P) == EXPECT["n_cells"] - EXPECT["n_controls"], len(P)
    P.to_csv(f"{a.out}/pert_scores.tsv.gz", sep="\t", index=False, float_format="%.8g")

    info["checks"] = dict(n_cells=int(A.n_obs), n_pairs=len(pairs),
                          n_controls=int(obs.is_control.sum()),
                          n_perturbed_cells_scored=int(len(P)), arrayed_pairs=sorted(arr_lists))
    info["wall_s"] = round(time.time() - T0, 1)
    json.dump(info, open(f"{a.out}/RUN_INFO.json", "w"), indent=1, default=str)
    pd.DataFrame(md5s, columns=["role", "path", "md5"]).to_csv(f"{a.out}/MD5_inputs.tsv",
                                                               sep="\t", index=False)
    log("DONE")


if __name__ == "__main__":
    main()
