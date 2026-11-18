#!/usr/bin/env python
"""Score the composition-shift runs: five gene tests per pseudo-perturbation.

For Fig. 5d and Extended Data Fig. 5e, each pseudo-perturbation (arm) is tested against the
controls (Benjamini-Hochberg over all genes of the arm, a call is q < 0.05) with:
  matched        gpAE-Welch: the pipeline's own meanstd_r_oof_train table, read from the run
  unweighted_s0  "Welch": gpAE's WelchTEngine, uniform weights, the runs' s0 moderation
  welch_ebayes   "Welch (eBayes)": the same engine with eBayes moderation, as in gene_tests.py
  wilcoxon       scanpy rank_genes_groups(method='wilcoxon', reference=control)
  labelled_only  perturbed cells weighted by their pseudo-posteriors, controls uniform (not drawn)
The UMI weight is 0 for every cell, so the pipeline's UMI-weighted table should equal
unweighted_s0; checks.json records the difference.

Inputs: --dataset (the object of build_dataset.py), --data-dir (its arms.tsv, programme.tsv),
--oroot (gpAE's paths.root_dir of the runs, holding logs/<exp>_s<seed>/ and
results/<exp>_s<seed>/probe_loop_1/stats/iter_1/), --exp and --seeds. If
<oroot>/rerun/<exp>_s<seed>_t1.npz exists (a re-run of each pair's classifier, which gives the
controls' pseudo-posteriors that the pipeline does not save), control-side columns are added to
per_arm_weights.tsv and checks.json; per_arm_tests.tsv does not depend on it.
Outputs (in a new --out-dir): per_arm_tests.tsv (calls, TPR, average precision),
per_arm_weights.tsv (Kish effective n, weighted sub-type shares), summary_by_level.tsv, checks.json.

Example (three runs trained as the folder README says):
    python analyses/composition_shift/score.py \\
        --dataset composition_shift/object/santinha_composition_shift.h5ad \\
        --data-dir composition_shift/object --oroot composition_shift/runs \\
        --exp santinha_composition_shift_gpae_nb --seeds 42,1,2 --out-dir composition_shift/score
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

SUBTYPES = ["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"]
CT = "cortical_neuronal"
CTRL = "control"


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def bh(p):
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=float)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order][::-1] * m / ranks[::-1]))[::-1]
    return np.clip(q, 0.0, 1.0)


def avg_precision(p, stat, is_pos):
    """AP of the positives with genes ranked by p ascending, ties broken by |stat| descending."""
    order = np.lexsort((-np.abs(np.nan_to_num(stat)), np.nan_to_num(p, nan=1.0)))
    hits = is_pos[order]
    if hits.sum() == 0:
        return np.nan
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].mean())


def auroc(pos, neg):
    from scipy.stats import rankdata
    x = np.concatenate([pos, neg])
    r = rankdata(x)
    n1, n0 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def kish(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12))


def read_table(path, genes):
    t = pd.read_csv(path)
    t = t.set_index("gene").reindex(genes)
    assert t.pval.notna().all(), f"genes missing in {path}"
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, help="the composition-shift h5ad")
    ap.add_argument("--data-dir", required=True, help="build output dir (arms.tsv, programme.tsv)")
    ap.add_argument("--oroot", required=True,
                    help="root of the training runs (gpAE's paths.root_dir)")
    ap.add_argument("--exp", required=True, help="experiment name; runs are <exp>_s<seed>")
    ap.add_argument("--seeds", default="42,1,2")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    if os.path.exists(a.out_dir):
        sys.exit(f"FATAL: {a.out_dir} exists; refusing to overwrite")
    import anndata as ad
    import scanpy as sc
    import yaml
    from gpae.utils.utils import WelchTEngine

    A = ad.read_h5ad(a.dataset)
    genes = A.var_names.astype(str).values
    names = A.obs_names.astype(str).values
    pert = A.obs["perturbation"].astype(str).values
    sub = A.obs["cell_types_broad"].astype(str).values
    X = A.X.tocsr()
    is_ctrl = pert == CTRL
    # kind "null" != NaN
    arms = pd.read_csv(os.path.join(a.data_dir, "arms.tsv"), sep="\t", keep_default_na=False)
    prog = pd.read_csv(os.path.join(a.data_dir, "programme.tsv"), sep="\t")
    is_prog_gene = np.isin(genes, prog.gene.values)
    assert is_prog_gene.sum() == len(prog)
    masks = {r.arm: pert == r.arm for r in arms.itertuples()}
    print(f"[score] {A.n_obs} cells x {len(genes)} genes, {len(arms)} arms, "
          f"{int(is_ctrl.sum())} controls", flush=True)

    seeds = [int(s) for s in a.seeds.split(",")]
    runs = {}
    for s in seeds:
        task = f"{a.exp}_s{s}"
        cfgs = glob.glob(os.path.join(a.oroot, "logs", task, "runs", "*", ".hydra", "config.yaml"))
        assert len(cfgs) == 1, (task, cfgs)
        it = os.path.join(a.oroot, "results", task, "probe_loop_1", "stats", "iter_1")
        runs[s] = dict(task=task, cfg=yaml.safe_load(open(cfgs[0])), cfg_path=cfgs[0], iter=it,
                       h5=os.path.join(it, f"encoded_cells_{task}__all_iter1.h5ad"),
                       rerun=os.path.join(a.oroot, "rerun", f"{task}_t1.npz"))
    pr = runs[seeds[0]]["cfg"]["probe"]
    for s in seeds[1:]:
        for k in ("variance_moderation", "se_moderation_quantile", "welch_gamma",
                  "ctrl_weight_mode"):
            assert runs[s]["cfg"]["probe"].get(k) == pr.get(k), (s, k)
    settings = dict(min_pos_eff=float(pr.get("welch_min_pos_eff", 10.0)),
                    min_ctrl=int(pr.get("welch_min_ctrl", 20)),
                    gamma=float(pr.get("welch_gamma", 1.0)),
                    moderation=str(pr.get("variance_moderation", "s0")),
                    q=float(pr.get("se_moderation_quantile", 0.5)),
                    ctrl_mode=str(pr.get("ctrl_weight_mode")))
    print(f"[score] engine settings from the runs: {settings}", flush=True)
    eng = WelchTEngine(min_pos_eff=settings["min_pos_eff"], min_ctrl_cells=settings["min_ctrl"],
                       min_var=1e-6, weight_gamma=settings["gamma"], ctrl_weight_mode="r_matched",
                       variance_moderation=settings["moderation"],
                       se_moderation_quantile=settings["q"])
    eng_eb = WelchTEngine(min_pos_eff=1.0, min_ctrl_cells=5, min_var=1e-6, weight_gamma=1.0,
                          ctrl_weight_mode="unweighted", variance_moderation="ebayes",
                          se_moderation_quantile=0.5)

    res = {}          # (seed or -1, arm, test) -> dict(p, q, stat, n_pos, n_ctrl)
    ones = np.ones(A.n_obs, dtype=np.float32)
    for arm, m in masks.items():
        for test, e in (("unweighted_s0", eng), ("welch_ebayes", eng_eb)):
            r = e._group_stats_sparse(ones, X, m, is_ctrl)
            assert r is not None, (arm, test)
            res[(-1, arm, test)] = dict(p=r[3], q=r[4], stat=r[1], n_pos=r[5], n_ctrl=r[6])
    print(f"[score] unweighted s0 + eBayes Welch done ({time.time() - t0:.0f} s)", flush=True)
    W = ad.AnnData(X=X, obs=pd.DataFrame({"perturbation": pd.Categorical(pert)}, index=names),
                   var=pd.DataFrame(index=genes))
    sc.tl.rank_genes_groups(W, groupby="perturbation", reference=CTRL, method="wilcoxon",
                            use_raw=False)
    for arm in masks:
        d = sc.get.rank_genes_groups_df(W, group=arm).set_index("names").reindex(genes)
        res[(-1, arm, "wilcoxon")] = dict(p=d.pvals.values, q=d.pvals_adj.values,
                                          stat=d.scores.values, n_pos=int(masks[arm].sum()),
                                          n_ctrl=int(is_ctrl.sum()))
    print(f"[score] Wilcoxon done ({time.time() - t0:.0f} s)", flush=True)

    checks = dict(settings=settings, dataset=a.dataset, dataset_md5=md5(a.dataset), runs={})
    wrows = []
    for s in seeds:
        R = runs[s]
        E = ad.read_h5ad(R["h5"])
        idx = pd.Index(E.obs_names.astype(str)).get_indexer(names)
        assert (idx >= 0).all() and len(np.unique(idx)) == len(idx), \
            "encoded cells != dataset cells"
        post = E.obs["posterior"].values.astype(np.float32)[idx]
        # own file; object arrays
        rr = np.load(R["rerun"], allow_pickle=True) if os.path.exists(R["rerun"]) else None
        if rr is not None:
            r_idx = pd.Index(rr["obs_names"].astype(str)).get_indexer(names)
            assert (r_idx >= 0).all()
            pairs = {p["pert"]: p for p in json.loads(str(rr["pairs"]))}
            ctrl_idx_rr = np.array(json.loads(str(rr["ctrl_idx_json"]))[CT])
            # dataset position of each re-run control row
            inv = np.empty(len(r_idx), dtype=np.int64)
            inv[r_idx] = np.arange(len(r_idx))
            ctrl_pos_ds = inv[ctrl_idx_rr]
            assert np.array_equal(np.sort(ctrl_pos_ds), np.where(is_ctrl)[0])
        chk = dict(u_vs_posthoc_max_abs_dlog10p=0.0, u_vs_posthoc_call_mismatch=0,
                   rerun_vs_pipeline_call_agree=[], rerun_vs_pipeline_spearman=[],
                   kish_ctrl_table_vs_rerun=[])
        for arm, m in masks.items():
            # the pipeline's UMI-weighted table == the post-hoc unweighted s0 test (engine identity)
            u = read_table(os.path.join(R["iter"], f"meanstd_u_{CT}__{arm}.csv"), genes)
            mine = res[(-1, arm, "unweighted_s0")]
            dl = np.abs(np.log10(np.maximum(u.pval.values, 1e-300))
                        - np.log10(np.maximum(mine["p"], 1e-300)))
            chk["u_vs_posthoc_max_abs_dlog10p"] = max(chk["u_vs_posthoc_max_abs_dlog10p"],
                                                      float(np.nanmax(dl)))
            chk["u_vs_posthoc_call_mismatch"] += int(
                ((u.qval.values < .05) != (mine["q"] < .05)).sum())
            # labelled-only (same engine, perturbed side weighted)
            r = eng._group_stats_sparse(post, X, m, is_ctrl)
            res[(s, arm, "labelled_only")] = (dict(p=r[3], q=r[4], stat=r[1], n_pos=r[5],
                                                   n_ctrl=r[6]) if r is not None else None)
            # matched = gpAE's own table
            t = read_table(os.path.join(R["iter"], f"meanstd_r_oof_train_{CT}__{arm}.csv"), genes)
            res[(s, arm, "matched")] = dict(p=t.pval.values, q=t.qval.values, stat=t.t.values,
                                            n_pos=int(t.n_pos_eff.iloc[0]),
                                            n_ctrl=int(t.n_ctrl.iloc[0]))
            pr_arm = post[m]
            row = dict(seed=s, arm=arm, mean_r_pos=float(pr_arm.mean()), kish_pos=kish(pr_arm),
                       kish_ctrl_table=int(t.n_ctrl.iloc[0]),
                       n_pos_eff_table=int(t.n_pos_eff.iloc[0]))
            for k in SUBTYPES:
                sk = sub[m] == k
                row[f"share_pos_raw_{k}"] = float(sk.mean())
                row[f"share_pos_r_{k}"] = float(pr_arm[sk].sum() / max(pr_arm.sum(), 1e-12))
                row[f"share_ctrl_raw_{k}"] = float((sub[is_ctrl] == k).mean())
            if rr is not None:
                p = pairs[arm]
                rp = rr["r_pos"][p["off_pos"]:p["off_pos"] + p["n_pos"]]
                rc = rr["r_ctrl"][p["off_ctrl"]:p["off_ctrl"] + p["n_ctrl"]]
                row.update(auroc_rerun=auroc(rp, rc), pi_star_rerun=p["pi_star"],
                           kish_ctrl_rerun=kish(rc), mean_r_ctrl_rerun=float(rc.mean()))
                sub_c = sub[ctrl_pos_ds]
                for k in SUBTYPES:
                    row[f"share_ctrl_r_{k}"] = float(rc[sub_c == k].sum() / max(rc.sum(), 1e-12))
                # re-run matched test (stored perturbed pseudo-posteriors + re-run control
                # pseudo-posteriors) against the pipeline's table
                ctrl_r = np.empty(int(is_ctrl.sum()), dtype=np.float32)
                order_c = np.argsort(ctrl_pos_ds)              # dataset order of controls
                ctrl_r[:] = rc[order_c]
                r2 = eng._group_stats_sparse(post, X, m, is_ctrl, ctrl_r=ctrl_r)
                if r2 is not None:
                    from scipy.stats import spearmanr
                    chk["rerun_vs_pipeline_call_agree"].append(
                        float(((r2[4] < .05) == (t.qval.values < .05)).mean()))
                    chk["rerun_vs_pipeline_spearman"].append(
                        float(spearmanr(-np.log10(np.maximum(r2[3], 1e-300)),
                                        -np.log10(np.maximum(t.pval.values, 1e-300)))[0]))
                    chk["kish_ctrl_table_vs_rerun"].append([int(t.n_ctrl.iloc[0]),
                                                            int(np.floor(kish(rc)))])
            wrows.append(row)
        for k in ("rerun_vs_pipeline_call_agree", "rerun_vs_pipeline_spearman"):
            v = chk[k]
            chk[k] = dict(n=len(v), min=float(np.min(v)), median=float(np.median(v))) if v else None
        kv = (np.array(chk["kish_ctrl_table_vs_rerun"], float) if chk["kish_ctrl_table_vs_rerun"]
              else None)
        chk["kish_ctrl_table_vs_rerun"] = (
            None if kv is None else
            dict(median_rel_diff=float(np.median(np.abs(kv[:, 1] - kv[:, 0])
                                                 / np.maximum(kv[:, 0], 1)))))
        chk["h5ad_md5"] = md5(R["h5"])
        chk["rerun_present"] = rr is not None
        checks["runs"][str(s)] = chk
        print(f"[score] seed {s}: {json.dumps(chk)}", flush=True)

    rows = []
    meta = arms.set_index("arm")
    for (s, arm, test), r in res.items():
        base = dict(seed=s if s >= 0 else np.nan, arm=arm, test=test, kind=meta.loc[arm, "kind"],
                    rep=int(meta.loc[arm, "rep"]), tv=float(meta.loc[arm, "tv"]),
                    tv_signed=float(meta.loc[arm, "tv_signed"]),
                    f_inter=float(meta.loc[arm, "f_inter_target"]))
        if r is None:
            rows.append(dict(base, n_called=np.nan))
            continue
        called = r["q"] < 0.05
        out = dict(base, n_called=int(called.sum()), n_pos_eff=r["n_pos"], n_ctrl_eff=r["n_ctrl"])
        if base["kind"] == "prog":
            tp = int(called[is_prog_gene].sum())
            out.update(tp=tp, tpr=tp / is_prog_gene.sum(), other_called=int(called.sum()) - tp,
                       ap=avg_precision(r["p"], r["stat"], is_prog_gene))
        else:
            out.update(other_called=int(called.sum()))
        rows.append(out)
    per = pd.DataFrame(rows)
    os.makedirs(a.out_dir)
    per.to_csv(os.path.join(a.out_dir, "per_arm_tests.tsv"), sep="\t", index=False)
    pd.DataFrame(wrows).to_csv(os.path.join(a.out_dir, "per_arm_weights.tsv"), sep="\t",
                               index=False)
    # summary per test x kind x signed TV: over the replicate arms (and the seeds, for the
    # seed-dependent tests)
    g = per.groupby(["test", "kind", "tv_signed"])
    summ = g.agg(tv=("tv", "first"), n=("arm", "size"), other_called_mean=("other_called", "mean"),
                 other_called_min=("other_called", "min"), other_called_max=("other_called", "max"),
                 tpr_mean=("tpr", "mean"), tpr_min=("tpr", "min"), tpr_max=("tpr", "max"),
                 ap_mean=("ap", "mean"), ap_min=("ap", "min"), ap_max=("ap", "max")).reset_index()
    summ.to_csv(os.path.join(a.out_dir, "summary_by_level.tsv"), sep="\t", index=False)
    checks["wall_s"] = time.time() - t0
    with open(os.path.join(a.out_dir, "checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1)
    print(summ.to_string(), flush=True)
    print(f"[score] wrote {a.out_dir} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
