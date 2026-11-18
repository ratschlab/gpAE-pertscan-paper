#!/usr/bin/env python
"""Four gene-level tests per (partition, perturbation) pair, two of them built on Mixscape.

For every pair of one data object, each test compares the perturbation's cells with the
partition's controls, gene by gene, and is summarised as the mean top-K -log10 p over genes
(K = 10, 50, 100; the rank-ratio statistic of Extended Data Fig. 5d):

  Welch          gpAE's WelchTEngine (min_pos_eff 1, min_ctrl_cells 5, min_var 1e-6, gamma 1,
                 unweighted controls, --moderation), every cell with weight 1
  Wilcoxon       scanpy rank_genes_groups(method="wilcoxon", reference = the controls)
  MS_wtWelch     Mixscape-weighted Welch: the perturbed cells weighted by Mixscape's p_ko
                 (uniform when max p_ko <= 1e-8, i.e. when Mixscape abstained)
  MS_filtWilcox  Mixscape + Wilcoxon: Wilcoxon of the KO-classified cells (all if fewer than 2)

Mixscape is not run here: --classes-dir holds the per-cell classes that mixscape_penetrance.py
wrote for the same data object (cells_<partition>.csv.gz; cell names and labels must match).
Perturbations with fewer than 5 cells in a partition are left out. Per pair the table also gives
the KO count and fraction, the genes with q < 0.05 per test (BH) and the cells MS_filtWilcox used.

Inputs: --h5ad (X read as stored, log1p CP10K), --ct-col, --pert-col, --ctrl, --classes-dir,
--moderation (s0 for Shi, Frangieh and Replogle essential; none for Santinha) and --q (0.05).
Outputs in --out (which must not exist): per_pair.csv and run_info.json.

Example (Santinha):
    python baselines/mixscape/mixscape_gene_tests.py --dataset santinha \\
        --h5ad santinha_model_input.h5ad --ct-col cell_types_broad --pert-col perturbation \\
        --ctrl control --classes-dir mixscape/santinha --moderation none \\
        --out mixscape/gene_tests_santinha
"""
import argparse
import json
import os
import sys
import time
import warnings

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

warnings.filterwarnings("ignore")

try:
    from anndata.io import read_elem
except Exception:  # anndata < 0.11
    from anndata.experimental import read_elem

TOPKS = (10, 50, 100)
CTRL_LABEL = "__ctrl__"
TESTS = ("Welch", "Wilcoxon", "MS_wtWelch", "MS_filtWilcox")


def _safe(s):
    return str(s).replace("/", "-").replace(" ", "_")


def topk_final(p, k):
    """Mean -log10 p of the k smallest p-values; NaN counts as p = 1, p is floored at 1e-300."""
    p = np.sort(np.where(np.isfinite(p), p, 1.0))[:k]
    return float(np.mean(-np.log10(np.maximum(p, 1e-300))))


def load(path, ct_col, pert_col):
    f = h5py.File(path, "r")
    obs = read_elem(f["obs"])
    var = read_elem(f["var"])
    t0 = time.time()
    X = read_elem(f["X"])
    f.close()
    X = sp.csr_matrix(X)
    print(f"[load] X {X.shape} nnz {X.nnz:,} dtype {X.dtype} in {time.time() - t0:.0f}s",
          flush=True)
    return obs[[ct_col, pert_col]].astype(str), var.index.astype(str).values, X


def read_classes(cdir, ct, names, perts):
    """-> (global Mixscape class, p_ko) aligned to the partition's cells"""
    c = pd.read_csv(os.path.join(cdir, f"cells_{_safe(ct)}.csv.gz"))
    assert np.array_equal(c.obs_name.astype(str).values, names), \
        f"{ct}: Mixscape cells != data cells"
    assert np.array_equal(c.pert.astype(str).values, perts), f"{ct}: Mixscape labels != data labels"
    return c.ms_class_global.astype(str).values, c.p_ko.astype(float).values


def wilcoxon_p(ad, sc, X, grp, groups, ref):
    """scanpy rank_genes_groups(wilcoxon) on the rows with a group label -> {group: (p, q)} in
    gene order"""
    keep = grp != "__drop__"
    A = ad.AnnData(X=X[np.where(keep)[0]], obs=pd.DataFrame({"_g": pd.Categorical(grp[keep])}),
                   var=pd.DataFrame(index=np.arange(X.shape[1]).astype(str)))
    sc.tl.rank_genes_groups(A, groupby="_g", groups=list(groups), reference=ref, method="wilcoxon",
                            use_raw=False)
    # each group's field of the result arrays is read directly (sc.get.rank_genes_groups_df would
    # rebuild a table of all groups on every call, quadratic in the number of groups)
    rg = A.uns["rank_genes_groups"]
    out = {}
    for g in groups:
        pos = pd.Index(np.asarray(rg["names"][g]).astype(str)).get_indexer(A.var_names)
        assert (pos >= 0).all()
        out[g] = (np.asarray(rg["pvals"][g], float)[pos],
                  np.asarray(rg["pvals_adj"][g], float)[pos])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="label written into every row")
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--ct-col", required=True)
    ap.add_argument("--pert-col", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--classes-dir", required=True,
                    help="output folder of mixscape_penetrance.py for the same data object")
    ap.add_argument("--moderation", choices=["s0", "none"], required=True)
    ap.add_argument("--q", type=float, default=0.05,
                    help="quantile of the s0 variance moderation")
    ap.add_argument("--cts", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    t_all = time.time()
    import anndata as ad
    import scanpy as sc
    from gpae.utils.utils import WelchTEngine
    sc.settings.verbosity = 0

    q = a.q
    eng = WelchTEngine(min_pos_eff=1.0, min_ctrl_cells=5, min_var=1e-6, weight_gamma=1.0,
                       ctrl_weight_mode="unweighted", variance_moderation=a.moderation,
                       se_moderation_quantile=q)
    topk = topk_final

    obs, genes, X = load(a.h5ad, a.ct_col, a.pert_col)
    ct_all = obs[a.ct_col].values
    pt_all = obs[a.pert_col].values
    cts = a.cts if a.cts else sorted(pd.unique(ct_all))
    info = dict(dataset=a.dataset, h5ad=a.h5ad, classes_dir=a.classes_dir,
                moderation=a.moderation, q=q, n_obs=int(obs.shape[0]), n_var=int(len(genes)),
                cts=list(cts), scanpy=sc.__version__, anndata=ad.__version__,
                numpy=np.__version__, pandas=pd.__version__, per_ct={})
    rows = []
    for ct in cts:
        t0 = time.time()
        idx = np.where(ct_all == ct)[0]
        names = obs.index.values[idx].astype(str)
        perts = pt_all[idx]
        gclass, p_ko = read_classes(a.classes_dir, ct, names, perts)
        # the controls plus the perturbations with at least 5 cells
        counts = pd.Series(perts).value_counts()
        plist = sorted(p for p, n in counts.items() if p != a.ctrl and n >= 5)
        dropped = sorted(p for p, n in counts.items() if p != a.ctrl and not n >= 5)
        keep = (perts == a.ctrl) | np.isin(perts, plist)
        sel = np.where(keep)[0]
        Xc = X[idx[sel]]                      # CSR rows in file order
        perts, gclass, p_ko = perts[sel], gclass[sel], p_ko[sel]
        ctrl_mask = perts == a.ctrl
        n_ctrl = int(ctrl_mask.sum())
        print(f"\n[{a.dataset}] CT={ct}: {Xc.shape[0]} cells, {n_ctrl} controls, "
              f"{len(plist)} perturbations (dropped < 5 cells: {len(dropped)})", flush=True)

        # --- Wilcoxon on all cells + Mixscape + Wilcoxon: two scanpy calls ---
        grp_all = np.where(ctrl_mask, CTRL_LABEL, perts).astype(object)
        wil = wilcoxon_p(ad, sc, Xc, grp_all, plist, CTRL_LABEL)
        grp_fw = np.full(Xc.shape[0], "__drop__", dtype=object)
        grp_fw[ctrl_mask] = CTRL_LABEL
        fw_rule = {}
        for pert in plist:
            pm = perts == pert
            ko = pm & (gclass == "KO")
            nko = int(ko.sum())
            if nko >= 2:     # a single KO cell cannot be tested: all labelled cells instead
                grp_fw[ko] = pert
                fw_rule[pert] = ("KO", nko)
            else:
                grp_fw[pm] = pert
                fw_rule[pert] = ("all_labelled_no_KO" if nko == 0 else "all_labelled_single_KO",
                                 int(pm.sum()))
        fw = wilcoxon_p(ad, sc, Xc, grp_fw, plist, CTRL_LABEL)
        t_w = time.time() - t0

        # --- Welch + Mixscape-weighted Welch: the engine, per pair ---
        ones = np.ones(Xc.shape[0], dtype=np.float32)
        for pert in plist:
            pm = perts == pert
            pk = p_ko[pm]
            nko = int((gclass[pm] == "KO").sum())
            all_zero = bool(np.nanmax(pk) <= 1e-8)
            r = np.zeros(Xc.shape[0], dtype=np.float32)
            r[pm] = 1.0 if all_zero else pk
            res = {"Welch": eng._group_stats_sparse(ones, Xc, pm, ctrl_mask),
                   "MS_wtWelch": eng._group_stats_sparse(r, Xc, pm, ctrl_mask)}
            row = dict(dataset=a.dataset, ct=ct, pert=pert, n_cells=int(pm.sum()), n_ctrl=n_ctrl,
                       n_ko=nko, frac_ko=nko / pm.sum(), max_pko=float(np.nanmax(pk)),
                       mean_pko=float(np.nanmean(pk)), abstained=bool(np.nanmax(pk) <= 0.0),
                       wt_uniform_fallback=all_zero, fw_cells=fw_rule[pert][0],
                       fw_n=fw_rule[pert][1])
            pv = {}
            for t, rr in res.items():
                if rr is None:                 # a failed Welch test counts as p = 1 everywhere
                    pv[t] = (np.ones(len(genes)), np.ones(len(genes)))
                    row[f"{t}_none"] = True
                else:
                    pv[t] = (rr[3], rr[4])
                    row[f"{t}_n_pos_eff"] = rr[5]
            pv["Wilcoxon"] = wil[pert]
            pv["MS_filtWilcox"] = fw[pert]
            for t in TESTS:
                p, qq = pv[t]
                row[f"{t}_n_q05"] = int(np.sum(np.nan_to_num(qq, nan=1.0) < 0.05))
                for k in TOPKS:
                    row[f"{t}_top{k}"] = topk(p, k)
            rows.append(row)
        nfw = pd.Series([v[0] for v in fw_rule.values()]).value_counts().to_dict()
        info["per_ct"][ct] = dict(n_cells=int(Xc.shape[0]), n_ctrl=n_ctrl, n_perts=len(plist),
                                  dropped_lt5=dropped, fw_cells=nfw, t_wilcoxon_s=round(t_w),
                                  t_total_s=round(time.time() - t0))
        print(f"[{a.dataset}] CT={ct}: Mixscape + Wilcoxon cells {nfw}; {time.time() - t0:.0f}s",
              flush=True)
        del Xc
    os.makedirs(a.out)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "per_pair.csv"), index=False)
    info["t_total_s"] = round(time.time() - t_all)
    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(f"[{a.dataset}] done -> {a.out} ({info['t_total_s']}s)", flush=True)


if __name__ == "__main__":
    main()
