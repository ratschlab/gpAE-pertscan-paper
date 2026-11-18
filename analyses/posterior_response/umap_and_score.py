"""Inputs of the Replogle essential block of Extended Data Fig. 3a: UMAPs and the perturbation
score.

--mode umap   one joint UMAP of one seed-42 latent with the settings of the Santinha UMAPs of
              Fig. 3d (UMAP_KW), on the 50-d latent `.X` of every cell (controls included), in
              the cell order of the dataset's gpAE-NB latent (--ref). Output: --out, a .tsv.gz
              with cell_id, umap1, umap2 (5 decimals), and a .json beside it.
--mode score  the per-cell perturbation score of the figure's top row, for the cells of the
              detected (ED) pairs. Per pair, a scanpy Wilcoxon test against the cell type's
              controls (all genes, no tie correction) ranks the genes by BH q, then p, then
              |score|, then name; the own target (its symbol and the gene in --targets) is
              removed and the top 25 genes are kept. A cell's score is the mean over those genes
              of |x - mu_ctrl| / sd_ctrl on the log-normalised expression the models trained on
              (population sd over the cell type's controls; sd 0 -> 1). Outputs in the new
              folder --out: pert_scores.tsv.gz, wilcoxon_pair_summary.tsv,
              wilcoxon_top_genes.tsv.gz and RUN_INFO.json.
--targets is a TSV with columns ct, pert, target (the own-target symbol of each pair; empty when the
perturbation's name is its target).

Examples:
  python -m analyses.posterior_response.umap_and_score --mode umap --dataset replogle_essential \\
      --model gpae_nb --ref <gpAE-NB latent> --latent <gpAE-NB latent> \\
      --out umap_gpae_nb_joint.tsv.gz
  python -m analyses.posterior_response.umap_and_score --mode score --dataset replogle_essential \\
      --ref <gpAE-NB latent> --config <gpAE-NB config> \\
      --data <data>/replogle_essential_model_input.h5ad \\
      --tiers labels/tables/replogle_essential/tiers.csv --targets <targets.tsv> --out score
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

T0 = time.time()
UMAP_KW = dict(n_neighbors=15, metric="cosine", spread=1.5, min_dist=0.3, random_state=42)
N_TOP = 25


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def decode(arr):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr])


def read_h5_index(grp):
    return decode(grp[grp.attrs.get("_index", "_index")][:])


def read_obs_column(grp, key):
    g = grp[key]
    if isinstance(g, h5py.Group):                                  # categorical
        cats = decode(g["categories"][:])
        codes = g["codes"][:]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], "nan")
    v = g[:]
    return decode(v) if v.dtype.kind in "OSU" else v


def read_csr_rows(grp, rows, n_cols, block=20000, max_gap=64):
    """rows: strictly increasing file rows -> CSR float32 (as response_score.py)."""
    rows = np.asarray(rows, np.int64)
    assert np.all(np.diff(rows) > 0)
    indptr = grp["indptr"][:].astype(np.int64)
    parts = []
    for run in np.split(rows, np.where(np.diff(rows) > max_gap)[0] + 1):
        for b0 in range(0, len(run), block):
            rb = run[b0:b0 + block]
            r0, r1 = int(rb[0]), int(rb[-1]) + 1
            lo, hi = indptr[r0], indptr[r1]
            M = sp.csr_matrix((grp["data"][lo:hi].astype(np.float32, copy=False),
                               grp["indices"][lo:hi].astype(np.int32, copy=False),
                               indptr[r0:r1 + 1] - lo),
                              shape=(r1 - r0, n_cols))
            parts.append(M[rb - r0])
    return sp.vstack(parts, format="csr")


def mode_umap(a):
    import anndata as ad
    import umap
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    got = md5(a.latent)
    if a.latent_md5 and got != a.latent_md5:
        sys.exit(f"latent md5 {got} != {a.latent_md5}")
    with h5py.File(a.ref, "r") as f:
        ref_names = read_h5_index(f["obs"])
    L = ad.read_h5ad(a.latent)
    names = np.asarray(L.obs_names.astype(str))
    assert len(names) == len(ref_names) and set(names) == set(ref_names), \
        "latent cells != reference cells"
    if not np.array_equal(names, ref_names):
        L = L[ref_names].copy()
    Z = np.asarray(L.X.toarray() if hasattr(L.X, "toarray") else L.X, dtype=np.float32)
    log(f"{a.dataset} {a.model}: latent {Z.shape}, md5 {got}; umap-learn {umap.__version__}; "
        f"{UMAP_KW}")
    t1 = time.time()
    emb = umap.UMAP(**UMAP_KW).fit_transform(Z)
    dt = time.time() - t1
    pd.DataFrame({"cell_id": ref_names, "umap1": emb[:, 0], "umap2": emb[:, 1]}).to_csv(
        a.out, sep="\t", index=False, float_format="%.5f")
    info = dict(mode="umap", dataset=a.dataset, model=a.model, latent=a.latent, latent_md5=got,
                ref=a.ref,
                n_cells=int(len(Z)), settings=str(UMAP_KW), umap_learn=umap.__version__,
                seconds=round(dt, 1),
                machine=platform.machine())
    json.dump(info, open(a.out.replace(".tsv.gz", ".json"), "w"), indent=1)
    log(f"UMAP done in {dt:.0f} s -> {a.out}")


def mode_score(a):
    import anndata as ad
    import scanpy as sc
    import yaml
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    if a.data_md5 and a.data_md5 != "skip":
        got = md5(a.data)
        if got != a.data_md5:
            sys.exit(f"data md5 {got} != {a.data_md5}")
    else:
        got = ("skipped (" + str(os.path.getsize(a.data)) + " B, mtime "
               + str(int(os.path.getmtime(a.data))) + ")")
    os.makedirs(a.out)
    cfg = yaml.safe_load(open(a.config))
    ct_col, pert_col, ctrl = (cfg["cell_type_column"], cfg["data"]["perturbation_column"],
                              cfg["control_condition"])
    with h5py.File(a.ref, "r") as f:
        names = read_h5_index(f["obs"])
        ct = read_obs_column(f["obs"], ct_col).astype(str)
        pert = read_obs_column(f["obs"], pert_col).astype(str)
    tiers = pd.read_csv(a.tiers)[["ct", "pert", "tier"]]
    ed = tiers[tiers.tier != "ND"]
    tg = pd.read_csv(a.targets, sep="\t")
    tgt = {(r.ct, r.pert): (r.target if isinstance(r.target,
                                                   str) else None) for r in tg.itertuples()}
    log(f"{a.dataset}: {len(names)} cells; {len(tiers)} pairs, "
        f"ED {len(ed)} ({ed.tier.value_counts().to_dict()})")
    F = h5py.File(a.data, "r")
    data_names = read_h5_index(F["obs"])
    pos = pd.Series(np.arange(len(data_names)), index=data_names)
    assert pos.index.is_unique
    genes = decode(F["var"][F["var"].attrs.get("_index", "_index")][:])
    gset, gidx = set(genes), {g: i for i, g in enumerate(genes)}
    top_rows, summ, sc_rows = [], [], []
    for c in sorted(ed.ct.unique()):
        ed_c = ed[ed.ct == c]
        cell_mask = (ct == c) & ((pert == ctrl) | np.isin(pert, ed_c.pert.values))
        cells = names[cell_mask]
        rows = pos.loc[cells].values.astype(np.int64)
        order = np.argsort(rows, kind="stable")
        X = read_csr_rows(F["X"], rows[order], len(genes))
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        X = X[inv]
        X.sort_indices()
        assert np.array_equal(read_obs_column(F["obs"], pert_col).astype(str)[rows],
                              pert[cell_mask])
        A = ad.AnnData(X=X, obs=pd.DataFrame({pert_col: pd.Categorical(pert[cell_mask])},
                                             index=cells),
                       var=pd.DataFrame(index=genes))
        n_ctrl = int((A.obs[pert_col] == ctrl).sum())
        t1 = time.time()
        sc.tl.rank_genes_groups(A, groupby=pert_col, reference=ctrl, method="wilcoxon",
                                use_raw=False,
                                n_genes=A.n_vars, tie_correct=False)
        log(f"Wilcoxon {c}: {len(ed_c)} ED pairs, {A.n_obs} cells ({n_ctrl} controls), "
            f"{time.time() - t1:.0f} s")
        Xc = A.X[(A.obs[pert_col] == ctrl).values]
        mu = np.asarray(Xc.mean(axis=0)).ravel()
        X2 = Xc.copy()
        X2.data **= 2
        # population sd (ddof 0)
        sd_ = np.sqrt(np.maximum(np.asarray(X2.mean(axis=0)).ravel() - mu ** 2, 0.0))
        sd_[sd_ == 0] = 1.0
        for p in ed_c.pert:
            d = sc.get.rank_genes_groups_df(A, group=p).rename(columns={
                "names": "gene", "scores": "wilcox_score", "logfoldchanges": "logfc",
                "pvals": "pval",
                "pvals_adj": "qval"})
            d = d.assign(abs_score=d.wilcox_score.abs()).sort_values(
                ["qval", "pval", "abs_score", "gene"], ascending=[True, True, False,
                                                                  True]).reset_index(drop=True)
            cand = [p] + ([tgt[(c, p)]] if tgt.get((c, p)) and tgt[(c, p)] != p else [])
            excluded = [g for g in cand if g in gset]
            kept = d[~d.gene.isin(excluded)].reset_index(drop=True)
            kept["rank"] = np.arange(1, len(kept) + 1)
            gl = kept.gene.values[:N_TOP].tolist()
            pid = f"{c}|{p}"
            t = kept.head(50).copy()
            t.insert(0, "pair_id", pid)
            top_rows.append(t[["pair_id", "rank", "gene", "wilcox_score", "logfc", "pval", "qval"]])
            pm = (A.obs[pert_col] == p).values
            ii = np.array([gidx[g] for g in gl])
            Xp = A.X[pm][:, ii].toarray()
            s = np.mean(np.abs((Xp - mu[ii][None, :]) / sd_[ii][None, :]), axis=1)
            sc_rows.append(pd.DataFrame({"cell_id": A.obs_names[pm], "pair_id": pid,
                                         "score_wilcox25": s}))
            summ.append(dict(pair_id=pid, cell_type=c, perturbation=p,
                             tier=ed_c.loc[ed_c.pert == p, "tier"].iloc[0],
                             n_cells=int(pm.sum()), n_ctrl=n_ctrl,
                             target_symbols_checked=";".join(cand),
                             target_symbols_removed=";".join(excluded),
                             n_deg_q05_target_removed=int((kept.qval < 0.05).sum()),
                             qval_of_25th_gene=float(kept.qval.iloc[N_TOP - 1]),
                             score_median=float(np.median(s))))
        del A, X, Xc, X2
    F.close()
    P = pd.concat(sc_rows)
    S = pd.DataFrame(summ)
    assert len(S) == len(ed) and P.pair_id.nunique() == len(ed)
    P.to_csv(f"{a.out}/pert_scores.tsv.gz", sep="\t", index=False, float_format="%.6g")
    S.to_csv(f"{a.out}/wilcoxon_pair_summary.tsv", sep="\t", index=False, float_format="%.6g")
    pd.concat(top_rows).to_csv(f"{a.out}/wilcoxon_top_genes.tsv.gz", sep="\t", index=False,
                               float_format="%.6g")
    info = dict(mode="score", dataset=a.dataset, data=a.data, data_md5=got, ref=a.ref,
                ref_md5=md5(a.ref),
                config=a.config, tiers=a.tiers, tiers_md5=md5(a.tiers), targets=a.targets,
                targets_md5=md5(a.targets),
                n_ed_pairs=len(S), n_cells_scored=len(P), scanpy=sc.__version__,
                wall_s=round(time.time() - T0, 1))
    json.dump(info, open(f"{a.out}/RUN_INFO.json", "w"), indent=1)
    log(f"done: {len(S)} ED pairs, {len(P)} cells scored; "
        f"median score {P.score_wilcox25.median():.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", required=True, choices=("umap", "score"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ref", required=True,
                    help="the dataset's gpAE-NB latent (cell order, labels)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", help="umap: the model key written into the .json")
    ap.add_argument("--latent", help="umap: the latent to embed")
    ap.add_argument("--latent-md5", help="umap: refuse if the latent's md5 differs")
    ap.add_argument("--config", help="score: resolved config of the gpAE-NB run")
    ap.add_argument("--data", help="score: the expression object the runs trained on")
    ap.add_argument("--data-md5",
                    help="score: refuse if the data object's md5 differs ('skip' to skip)")
    ap.add_argument("--tiers", help="score: tier table (ct, pert, tier)")
    ap.add_argument("--targets", help="score: own-target symbol per pair (ct, pert, target)")
    a = ap.parse_args(argv)
    mode_umap(a) if a.mode == "umap" else mode_score(a)


if __name__ == "__main__":
    main()
