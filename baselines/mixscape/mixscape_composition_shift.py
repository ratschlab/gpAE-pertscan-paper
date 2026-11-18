#!/usr/bin/env python
"""Mixscape on the composition-shift design, then two Mixscape-based gene tests per arm.

The composition-shift object (built by analyses/composition_shift/ from Santinha control cells:
50 arms of 150 cells, 30 without an effect and 20 with a planted 100-gene programme in 60% of
their cells) asks whether a responder filter is fooled by a shift in sub-type composition
(Fig. 5d, Extended Data Fig. 5e). Mixscape (pertpy 0.10.0) runs on the whole object with the
settings of mixscape_penetrance.py; then each arm gets four tests (BH within the arm, q < 0.05):

  unweighted_s0   gpAE's Welch engine (--min-pos-eff, --min-ctrl, --moderation, --q), weights 1
  wilcoxon        scanpy rank_genes_groups of every arm against the controls
  ms_filtwilcox   Mixscape + Wilcoxon: the arm's KO-classified cells against the controls (all
                  cells of the arm when Mixscape calls fewer than 2 of them KO)
  ms_wtwelch      Mixscape-weighted Welch: unweighted_s0 with the arm's cells weighted by p_ko
                  (uniform when max p_ko <= 1e-8)

Inputs: --dataset (obs 'perturbation' with 'control', obs 'cell_types_broad') and --data-dir (its
build folder: arms.tsv, programme.tsv, cells.tsv.gz). Outputs in a new --out: per_arm_tests.tsv
(genes called; on programme arms also TP, TPR and average precision), per_arm_mixscape.tsv (KO
count, sub-type shares, precision and recall of the KO calls against the planted cells),
cells_mixscape.tsv.gz and run_info.json.

Example:
    python baselines/mixscape/mixscape_composition_shift.py \\
        --dataset <build>/santinha_composition_shift.h5ad --data-dir <build> \\
        --min-pos-eff 10 --min-ctrl 20 --moderation s0 --q 0.05 --min-de-genes 5 \\
        --out mixscape/composition_shift
"""
import argparse
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
CTRL = "control"
CTRL_LABEL = "__ctrl__"
SUBTYPES = ["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"]


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _patch_mixscape_abstain(counter):
    """Guard (as in mixscape_penetrance.py): a mixture with a non-finite initialisation abstains."""
    import numpy as _np
    import pertpy.tools._mixscape as _mx
    _Orig = _mx.MixscapeGaussianMixture

    class _SafeMixscapeGMM(_Orig):
        def fit(self, X, y=None):
            mi = None if self.means_init is None else _np.asarray(self.means_init, dtype=float)
            pi = (None if self.precisions_init is None
                  else _np.asarray(self.precisions_init, dtype=float))
            bad = ((mi is not None and not _np.all(_np.isfinite(mi))) or
                   (pi is not None and not _np.all(_np.isfinite(pi))))
            self._degenerate = bool(bad)
            if bad:
                counter["n"] += 1
                return self
            return super().fit(X, y)

        def predict_proba(self, X):
            if getattr(self, "_degenerate", False):
                n = _np.asarray(X).shape[0]
                p = _np.empty((n, 2), dtype=float)
                p[:, 0] = 1.0 - 1e-12
                p[:, 1] = 1e-12
                return p
            return super().predict_proba(X)

    _mx.MixscapeGaussianMixture = _SafeMixscapeGMM


def avg_precision(p, stat, is_pos):
    """Average precision of the positives with genes ranked by p ascending, ties by |stat|
    descending (as the design's own scoring)."""
    order = np.lexsort((-np.abs(np.nan_to_num(stat)), np.nan_to_num(p, nan=1.0)))
    hits = is_pos[order]
    if hits.sum() == 0:
        return np.nan
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].mean())


def wilcoxon(ad, sc, X, grp, groups, genes):
    """scanpy rank_genes_groups(wilcoxon, reference = controls) -> {group: (p, q, score)} in gene
    order"""
    keep = np.where(grp != "__drop__")[0]
    W = ad.AnnData(X=X[keep], obs=pd.DataFrame({"g": pd.Categorical(grp[keep])}),
                   var=pd.DataFrame(index=genes))
    sc.tl.rank_genes_groups(W, groupby="g", groups=list(groups), reference=CTRL_LABEL,
                            method="wilcoxon", use_raw=False)
    out = {}
    for g in groups:
        d = sc.get.rank_genes_groups_df(W, group=g).set_index("names").reindex(genes)
        out[g] = (d.pvals.to_numpy(float), d.pvals_adj.to_numpy(float), d.scores.to_numpy(float))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="the composition-shift h5ad")
    ap.add_argument("--data-dir", required=True,
                    help="its build folder (arms.tsv, programme.tsv, cells.tsv.gz)")
    ap.add_argument("--min-pos-eff", type=float, required=True)
    ap.add_argument("--min-ctrl", type=int, required=True)
    ap.add_argument("--moderation", required=True)
    ap.add_argument("--q", type=float, required=True)
    ap.add_argument("--min-de-genes", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    t0 = time.time()
    import anndata as ad
    import scanpy as sc
    import pertpy as pt
    from gpae.utils.utils import WelchTEngine
    sc.settings.verbosity = 0
    abstain = {"n": 0}
    _patch_mixscape_abstain(abstain)

    A = ad.read_h5ad(a.dataset)
    genes = A.var_names.astype(str).values
    names = A.obs_names.astype(str).values
    pert = A.obs["perturbation"].astype(str).values
    sub = A.obs["cell_types_broad"].astype(str).values
    X = A.X.tocsr()
    is_ctrl = pert == CTRL
    arms = pd.read_csv(os.path.join(a.data_dir, "arms.tsv"), sep="\t", keep_default_na=False)
    prog = pd.read_csv(os.path.join(a.data_dir, "programme.tsv"), sep="\t")
    cells = pd.read_csv(os.path.join(a.data_dir, "cells.tsv.gz"), sep="\t").set_index("obs_name")\
        .reindex(names)
    assert cells.arm.notna().all() and np.array_equal(cells.arm.astype(str).values, pert)
    penetrant = cells.penetrant.astype(bool).values
    is_prog_gene = np.isin(genes, prog.gene.values)
    assert is_prog_gene.sum() == len(prog)
    arm_list = list(arms.arm)
    print(f"[ms5d] {A.n_obs} cells x {len(genes)} genes, {len(arm_list)} arms, "
          f"{int(is_ctrl.sum())} controls", flush=True)

    # ---- Mixscape on a dense float32 copy ----
    M = ad.AnnData(X=np.asarray(X.toarray(), dtype=np.float32),
                   obs=pd.DataFrame({"perturbation": pert}, index=names),
                   var=pd.DataFrame(index=genes))
    sc.pp.pca(M, n_comps=50, svd_solver="arpack")
    ms = pt.tl.Mixscape()
    ms.perturbation_signature(M, pert_key="perturbation", control=CTRL, n_neighbors=20, n_dims=15)
    ms.mixscape(M, labels="perturbation", control=CTRL, layer="X_pert", perturbation_type="KO",
                min_de_genes=a.min_de_genes)
    gclass = M.obs["mixscape_class_global"].astype(str).values
    p_ko = M.obs["mixscape_class_p_ko"].values.astype(float)
    t_ms = time.time() - t0
    print(f"[ms5d] Mixscape done ({t_ms:.0f} s); {int((gclass == 'KO').sum())} KO cells; "
          f"guard hits {abstain['n']}", flush=True)
    del M

    # ---- tests ----
    eng = WelchTEngine(min_pos_eff=a.min_pos_eff, min_ctrl_cells=a.min_ctrl, min_var=1e-6,
                       weight_gamma=1.0, ctrl_weight_mode="r_matched",
                       variance_moderation=a.moderation, se_moderation_quantile=a.q)
    res = {}
    ones = np.ones(A.n_obs, dtype=np.float32)
    grp_all = np.where(is_ctrl, CTRL_LABEL, pert).astype(object)
    wil = wilcoxon(ad, sc, X, grp_all, arm_list, genes)
    grp_fw = np.full(A.n_obs, "__drop__", dtype=object)
    grp_fw[is_ctrl] = CTRL_LABEL
    msrows = []
    for arm in arm_list:
        m = pert == arm
        ko = m & (gclass == "KO")
        nko = int(ko.sum())
        use = ko if nko >= 2 else m
        grp_fw[use] = arm
        pk = p_ko[m]
        all_zero = bool(np.nanmax(pk) <= 1e-8)
        r = np.zeros(A.n_obs, dtype=np.float32)
        r[m] = 1.0 if all_zero else pk
        for test, w in (("unweighted_s0", ones), ("ms_wtwelch", r)):
            rr = eng._group_stats_sparse(w, X, m, is_ctrl)
            res[(arm, test)] = None if rr is None else dict(p=rr[3], q=rr[4], stat=rr[1],
                                                            n_pos=rr[5], n_ctrl=rr[6])
        res[(arm, "wilcoxon")] = dict(p=wil[arm][0], q=wil[arm][1], stat=wil[arm][2],
                                      n_pos=int(m.sum()), n_ctrl=int(is_ctrl.sum()))
        row = dict(arm=arm, n_cells=int(m.sum()), n_ko=nko, frac_ko=nko / m.sum(),
                   mean_pko=float(np.nanmean(pk)), max_pko=float(np.nanmax(pk)),
                   abstained=bool(np.nanmax(pk) <= 0.0), wt_uniform_fallback=all_zero,
                   fw_cells="KO" if nko >= 2 else ("all_labelled_no_KO" if nko == 0
                                                   else "all_labelled_single_KO"),
                   fw_n=int(use.sum()), n_penetrant=int((m & penetrant).sum()),
                   ko_penetrant=int((ko & penetrant).sum()))
        row["ko_precision"] = row["ko_penetrant"] / nko if nko else np.nan
        row["ko_recall"] = row["ko_penetrant"] / row["n_penetrant"] if row["n_penetrant"] \
            else np.nan
        for k in SUBTYPES:
            row[f"share_arm_{k}"] = float((sub[m] == k).mean())
            row[f"share_ko_{k}"] = float((sub[ko] == k).mean()) if nko else np.nan
        msrows.append(row)
    fw = wilcoxon(ad, sc, X, grp_fw, arm_list, genes)
    for arm in arm_list:
        res[(arm, "ms_filtwilcox")] = dict(p=fw[arm][0], q=fw[arm][1], stat=fw[arm][2],
                                           n_pos=int((grp_fw == arm).sum()),
                                           n_ctrl=int(is_ctrl.sum()))
    print(f"[ms5d] tests done ({time.time() - t0:.0f} s)", flush=True)

    meta = arms.set_index("arm")
    rows = []
    for (arm, test), r in res.items():
        base = dict(arm=arm, test=test, kind=meta.loc[arm, "kind"], rep=int(meta.loc[arm, "rep"]),
                    tv=float(meta.loc[arm, "tv"]), tv_signed=float(meta.loc[arm, "tv_signed"]),
                    f_inter=float(meta.loc[arm, "f_inter_target"]))
        if r is None:
            rows.append(dict(base, n_called=np.nan))
            continue
        called = np.nan_to_num(r["q"], nan=1.0) < 0.05
        out = dict(base, n_called=int(called.sum()), n_pos_eff=r["n_pos"], n_ctrl_eff=r["n_ctrl"])
        if base["kind"] == "prog":
            tp = int(called[is_prog_gene].sum())
            out.update(tp=tp, tpr=tp / is_prog_gene.sum(), other_called=int(called.sum()) - tp,
                       ap=avg_precision(r["p"], r["stat"], is_prog_gene))
        else:
            out.update(other_called=int(called.sum()))
        rows.append(out)
    os.makedirs(a.out)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "per_arm_tests.tsv"), sep="\t", index=False)
    ms_df = pd.DataFrame(msrows).merge(arms[["arm", "kind", "rep", "tv", "tv_signed",
                                             "f_inter_target"]], on="arm")
    ms_df.to_csv(os.path.join(a.out, "per_arm_mixscape.tsv"), sep="\t", index=False)
    pd.DataFrame({"obs_name": names, "arm": pert, "sub_type": sub, "penetrant": penetrant,
                  "ms_class_global": gclass, "p_ko": p_ko})\
        .to_csv(os.path.join(a.out, "cells_mixscape.tsv.gz"), sep="\t", index=False)
    info = dict(dataset=a.dataset, dataset_md5=md5(a.dataset), data_dir=a.data_dir,
                engine=dict(min_pos_eff=a.min_pos_eff, min_ctrl=a.min_ctrl,
                            moderation=a.moderation, q=a.q),
                min_de_genes=a.min_de_genes, abstain_guard_hits=int(abstain["n"]),
                t_mixscape_s=round(t_ms),
                t_total_s=round(time.time() - t0), pertpy=pt.__version__, scanpy=sc.__version__,
                anndata=ad.__version__)
    with open(os.path.join(a.out, "run_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(ms_df[["arm", "kind", "tv_signed", "n_ko", "fw_cells", "ko_precision", "ko_recall"]]
          .to_string(), flush=True)
    print(f"[ms5d] wrote {a.out} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
