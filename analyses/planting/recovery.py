#!/usr/bin/env python
"""Planting design, step 4: gene rankings of every arm, the held-out yardstick and its recovery.

Per arm (an "anchor" arm is the run's full original arm, a planted arm a half arm plus the added
surplus controls), every gene is ranked by welch_unw (unweighted Welch with s0 moderation, as in
labels/deg_counts/gene_tests.py), wilcoxon, rw_<bb>_s<k> (gpAE-Welch weighted by the arm's
out-of-fold pseudo-posteriors of classify_arms.py, backbone <bb>, classifier seed <k>) and the
diagnostic rwpos_<bb>_s<k> (perturbed group weighted only). The yardstick of a pair and half is the
held-out half against 500 held-out surplus controls; its top 50 genes are taken by Wilcoxon
(wilcoxon50, used in Fig. 5c) or Welch (welch50). Recovery is overlap@50 and the average precision
of the test's ranking for the yardstick's top 50. Rankings use log10 p from t and df (or z), also
for the stored gpAE tables, whose p-values have only 3 significant digits.

Inputs: --design and --expr (prepare_arms.py), --clf <bb>:<seed>:<npz of classify_arms.py>,
--stored-latent and --stored-iter1 (the training runs' latent and iteration-1 folder, per backbone)
and --stored-baselines (the per-pair gene tests). Outputs (refuses to overwrite): recovery_long.tsv
(per arm, test and yardstick; the input of Fig. 5c), mechanism_arms.tsv, anchor_checks.tsv (anchor
arms against the stored tables; not used by Fig. 5c), logp_arms.npz, logp_yardsticks.npz and
info.json.

Example (Replogle essential, training seed 1; IC and IN are the iteration-1 folders of its gpAE-CRPS
and gpAE-NB runs, <latent> their encoded_cells_<run>__all_iter1.h5ad):
    O=planting/k562_seed1
    python analyses/planting/recovery.py --design planting/k562/design \\
        --expr planting/k562/design/expr.h5ad \\
        --clf crps:1:$O/clf_crps_s1.npz crps:2:$O/clf_crps_s2.npz \\
              nb:1:$O/clf_nb_s1.npz nb:2:$O/clf_nb_s2.npz \\
        --stored-latent crps:$IC/<latent> nb:$IN/<latent> --stored-iter1 crps:$IC nb:$IN \\
        --stored-baselines gene_tests/replogle_essential_model_input/s0_q0.05 --out $O/stats
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import scipy.stats as st

from gpae.utils.utils import WelchTEngine

LN10 = np.log(10.0)
K = 50


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def logp_t(t, df):
    return (np.log(2.0) + st.t.logsf(np.abs(t), df)) / LN10


def logp_z(z):
    return (np.log(2.0) + st.norm.logsf(np.abs(z))) / LN10


# built in main() from --moderation / --se-q (defaults: the Replogle essential and Frangieh runs)
ENG_UNW = ENG_RW = None


def make_engines(moderation, se_q):
    unw = WelchTEngine(min_pos_eff=1.0, min_ctrl_cells=5, min_var=1e-6, weight_gamma=1.0,
                       ctrl_weight_mode="unweighted", variance_moderation=moderation,
                       se_moderation_quantile=se_q)
    rw = WelchTEngine(min_pos_eff=10.0, min_ctrl_cells=20, min_var=1e-6, weight_gamma=1.0,
                      ctrl_weight_mode="r_matched", variance_moderation=moderation,
                      se_moderation_quantile=se_q)
    return unw, rw


def welch(eng, Xc, Xp, w_pos=None, w_ctrl=None):
    """gpAE's _group_stats_sparse on [controls; positives].

    Returns (logp, t, n_pos_eff, n_ctrl_eff), or None when the engine skips the test."""
    X = sp.vstack([Xc, Xp]).tocsr()
    nc, npos = Xc.shape[0], Xp.shape[0]
    gm = np.r_[np.zeros(nc, bool), np.ones(npos, bool)]
    cm = ~gm
    r = np.r_[np.zeros(nc, np.float32), np.ones(npos, np.float32) if w_pos is None
              else w_pos.astype(np.float32)]
    res = eng._group_stats_sparse(r, X, gm, cm, ctrl_r=w_ctrl)
    if res is None:
        return None
    delta, t, df, p, q, n1, n0 = res
    return logp_t(t, df), t, n1, n0


def wilcox(Xc, Xp):
    X = sp.vstack([Xc, Xp]).tocsr()
    A = ad.AnnData(X=X.astype(np.float32))
    A.obs["grp"] = pd.Categorical(["control"] * Xc.shape[0] + ["arm"] * Xp.shape[0],
                                  categories=["control", "arm"])
    A.var_names = [f"g{i}" for i in range(X.shape[1])]
    sc.tl.rank_genes_groups(A, groupby="grp", reference="control", method="wilcoxon", use_raw=False)
    df = sc.get.rank_genes_groups_df(A, group="arm")
    idx = df["names"].str[1:].astype(int).values
    z = np.empty(X.shape[1]); z[idx] = df["scores"].values
    p = np.empty(X.shape[1]); p[idx] = df["pvals"].values
    return logp_z(z), z, p


def topk(lp, k=K):
    return np.argsort(lp, kind="stable")[:k]


def recovery(lp, Y):
    order = np.argsort(lp, kind="stable")
    rank = np.empty(len(lp), int); rank[order] = np.arange(1, len(lp) + 1)
    ry = np.sort(rank[Y])
    ap_ = float(np.mean(np.arange(1, len(Y) + 1) / ry))
    ov = len(set(order[:len(Y)]) & set(Y)) / len(Y)
    return ov, ap_


def kish(w):
    w = np.asarray(w, np.float64)
    return float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12))


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = st.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--design", required=True)
    ap.add_argument("--expr", required=True)
    ap.add_argument("--clf", nargs="+", required=True, help="<bb>:<seed>:<npz>")
    ap.add_argument("--stored-latent", nargs="+", required=True, help="<bb>:<all_iter1.h5ad>")
    ap.add_argument("--stored-iter1", nargs="+", required=True, help="<bb>:<iter_1 dir>")
    ap.add_argument("--stored-baselines", required=True,
                    help="folder with baseline_<ct>__<pert>.csv "
                         "(gene_tests.py on the model input, s0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--moderation", default="s0", choices=["s0", "none"],
                    help="Santinha runs: none")
    ap.add_argument("--se-q", type=float, default=0.05)
    ap.add_argument("--external-yardstick", default=None,
                    help="CSV pert,ct,gene,logFC,FDR (an external reference); "
                         "top 50 by FDR then |logFC|. Not used for Fig. 5c")
    a = ap.parse_args()
    global ENG_UNW, ENG_RW
    ENG_UNW, ENG_RW = make_engines(a.moderation, a.se_q)
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    os.makedirs(a.out)
    info = {"expr_md5": md5(a.expr), "clf": {}, "gpae_utils": WelchTEngine.__module__,
            "moderation": a.moderation, "se_q": a.se_q}

    E = ad.read_h5ad(a.expr)
    X = sp.csr_matrix(E.X, dtype=np.float32)
    row = {n: i for i, n in enumerate(E.obs_names)}
    genes = np.asarray(E.var_names)
    G = len(genes)
    grp = E.obs["group"].values
    ctv = E.obs["cell_type"].astype(str).values

    pairs = pd.read_csv(os.path.join(a.design, "design_pairs.tsv"), sep="\t")
    arms = pd.read_csv(os.path.join(a.design, "design_arms.tsv"), sep="\t")
    cells = pd.read_csv(os.path.join(a.design, "design_cells.tsv.gz"), sep="\t")
    yard = pd.read_csv(os.path.join(a.design, "design_yardstick.tsv.gz"), sep="\t")
    sroles = pd.read_csv(os.path.join(a.design, "design_surplus_roles.tsv"), sep="\t")
    by_arm = {k: g for k, g in cells.groupby("arm_id", sort=False)}

    clf = {}
    for spec in a.clf:
        bb, seed, path = spec.split(":", 2)
        clf[(bb, int(seed))] = np.load(path, allow_pickle=False)
        info["clf"][f"{bb}_s{seed}"] = {"path": path, "md5": md5(path)}
        mt = pd.read_csv(path.replace(".npz", "_meta.tsv"), sep="\t")
        clf[(bb, int(seed), "meta")] = mt.set_index("arm_id")
    bbs = sorted({k[0] for k in clf if len(k) == 2})
    seeds = sorted({k[1] for k in clf if len(k) == 2})
    log("classifier outputs", [k for k in clf if len(k) == 2])

    ctrl_names = {c_: E.obs_names[(grp == "ctrl_comparison") & (ctv == c_)].values
                  for c_ in sorted(set(pairs.ct))}
    anchor_ctrl = ctrl_names
    cpath = os.path.join(a.design, "design_controls.tsv")
    # controls split into comparison / hold / planting pool (not used for Fig. 5c)
    if os.path.exists(cpath):
        cd_ = pd.read_csv(cpath, sep="\t")
        anchor_ctrl = {c_: cd_.obs_name[cd_.ct == c_].values for c_ in sorted(set(pairs.ct))}
        ctrl_names = {c_: cd_.obs_name[(cd_.ct == c_) & (cd_.role == "comparison")].values
                      for c_ in sorted(set(pairs.ct))}
        info["control_split"] = {c_: [int(len(anchor_ctrl[c_])), int(len(ctrl_names[c_]))]
                                 for c_ in anchor_ctrl}
        log("control split (anchor all / diluted comparison):", info["control_split"])
    hold_names = {c_: sroles.obs_name[(sroles.ct == c_) & (sroles.role == "hold")].values
                  for c_ in sorted(set(pairs.ct))}

    def rows_X(nms):
        return X[np.array([row[n] for n in nms])]

    # ---------------- yardsticks ----------------
    Yw, Yt = {}, {}
    ylp = {}
    for (pk, s), g in yard.groupby(["pair_key", "split"]):
        c_ = pairs.set_index("pair_key").loc[pk, "ct"]
        Xc, Xp = rows_X(hold_names[c_]), rows_X(g.obs_name.values)
        lpw, _, _ = wilcox(Xc, Xp)
        rt = welch(ENG_UNW, Xc, Xp)
        Yw[(pk, s)] = topk(lpw)
        Yt[(pk, s)] = topk(rt[0])
        ylp[f"{pk}|{s}|wilcoxon"] = lpw.astype(np.float32)
        ylp[f"{pk}|{s}|welch"] = rt[0].astype(np.float32)
    log("yardsticks", len(Yw))

    Yext = {}
    if a.external_yardstick:
        ext = pd.read_csv(a.external_yardstick)
        info["external_yardstick_md5"] = md5(a.external_yardstick)
        gidx = {g_: i for i, g_ in enumerate(genes)}
        for (pe, c_), g in ext.groupby(["pert", "ct"]):
            g = g[g.gene.isin(gidx)].copy()
            g["absfc"] = g.logFC.abs()
            g = g.sort_values(["FDR", "absfc"], ascending=[True, False])
            Yext[f"{c_}|{pe}"] = np.array([gidx[x] for x in g.gene.values[:K]])
            info.setdefault("external_n_fdr05", {})[f"{c_}|{pe}"] = int((g.FDR < 0.05).sum())
        log("external yardstick pairs", sorted(Yext))

    rec_rows, mech_rows, anchor_rows = [], [], []
    lp_store = {}

    def score(arm_key, pk, split, method, lp):
        lp_store[f"{arm_key}|{method}"] = lp.astype(np.float32)
        if pk in Yext:
            ov, ap_ = recovery(lp, Yext[pk])
            rec_rows.append(dict(arm_id=arm_key, method=method, yardstick="arrayed50", overlap50=ov,
                                 ap=ap_))
        if split is None:
            return
        for yname, Y in [("wilcoxon50", Yw[(pk, split)]), ("welch50", Yt[(pk, split)])]:
            ov, ap_ = recovery(lp, Y)
            rec_rows.append(dict(arm_id=arm_key, method=method, yardstick=yname, overlap50=ov,
                                 ap=ap_))

    # ---------------- anchor arms (full original arm) ----------------
    stored_lat = {}
    for spec in a.stored_latent:
        bb, p = spec.split(":", 1)
        L = ad.read_h5ad(p, backed="r")
        stored_lat[bb] = pd.Series(np.asarray(L.obs["posterior"], dtype=np.float32),
                                   index=L.obs_names)
        info[f"stored_latent_{bb}_md5"] = md5(p)
    stored_dir = dict(s.split(":", 1) for s in a.stored_iter1)
    for _, r in pairs.iterrows():
        arm_key = f"{r.dataset}|{r.pair_key}|anchor"
        P = E.obs_names[(grp == "pert") & (ctv == r.ct)
                        & (E.obs["perturbation"].astype(str).values == r.pert)].values
        Xc, Xp = rows_X(anchor_ctrl[r.ct]), rows_X(P)
        res_u = welch(ENG_UNW, Xc, Xp)
        lpw, zw, pw = wilcox(Xc, Xp)
        score(arm_key, r.pair_key, None, "welch_unw", res_u[0])
        score(arm_key, r.pair_key, None, "wilcoxon", lpw)
        # the stored per-pair gene tests (labels/deg_counts/gene_tests.py on the model input)
        bfile = os.path.join(a.stored_baselines, f"baseline_{r.ct}__{r.pert}.csv")
        bt = pd.read_csv(bfile, dtype={"gene": str}, keep_default_na=False,
                         na_values=[""]).set_index("gene").loc[genes]
        pu = 10 ** res_u[0]
        d_w = np.abs(np.log10(np.maximum(bt.welch_pval.values, 1e-300))
                     - np.log10(np.maximum(pu, 1e-300)))
        d_x = np.abs(np.log10(np.maximum(bt.wilcox_pval.values, 1e-300))
                     - np.log10(np.maximum(pw, 1e-300)))
        arow = dict(pair_key=r.pair_key, tier=r.tier, n_cells=int(r.n_cells),
                    baseline_md5=md5(bfile), base_welch_max_abs_dlog10p=float(d_w.max()),
                    base_wilcox_max_abs_dlog10p=float(d_x.max()),
                    base_welch_top50_equal=len(
                        set(topk(np.log10(np.maximum(bt.welch_pval.values, 1e-300))))
                        & set(topk(res_u[0]))) / K,
                    base_wilcox_top50_equal=len(
                        set(topk(np.log10(np.maximum(bt.wilcox_pval.values, 1e-300))))
                        & set(topk(lpw))) / K)
        rw = {}
        for bb in bbs:
            sfile = glob.glob(os.path.join(
                stored_dir[bb],
                f"meanstd_r_oof_train_{r.ct.replace('/', '-')}__{r.pert.replace('/', '-')}.csv"))
            stab = pd.read_csv(sfile[0], dtype={"gene": str}, keep_default_na=False,
                               na_values=[""]).set_index("gene").loc[genes]
            lp_st = logp_t(stab.t.values, stab.df.values)
            score(arm_key, r.pair_key, None, f"stored_{bb}", lp_st)
            arow[f"stored_{bb}_n_pos_eff"] = int(stab.n_pos_eff.iloc[0])
            arow[f"stored_{bb}_n_ctrl"] = int(stab.n_ctrl.iloc[0])
            r_st = stored_lat[bb].loc[P].values
            arow[f"stored_{bb}_r_mean"] = float(r_st.mean())
            arow[f"stored_{bb}_kish_eff"] = kish(r_st) / len(r_st)
            for sd in seeds:
                z = clf[(bb, sd)]
                nm, rr, ro = z[arm_key + "::names"], z[arm_key + "::r"], z[arm_key + "::role"]
                rs = pd.Series(rr, index=nm)
                r_pos, r_ctl = rs.loc[P].values, rs.loc[anchor_ctrl[r.ct]].values
                res = welch(ENG_RW, Xc, Xp, w_pos=r_pos, w_ctrl=r_ctl)
                tag = f"rw_{bb}_s{sd}"
                if res is None:
                    arow[f"{tag}_failed"] = True
                    continue
                rw[(bb, sd)] = res[0]
                score(arm_key, r.pair_key, None, tag, res[0])
                arow[f"{tag}_n_pos_eff"] = int(res[2]); arow[f"{tag}_n_ctrl"] = int(res[3])
                arow[f"{tag}_r_mean"] = float(r_pos.mean())
                arow[f"{tag}_kish_eff"] = kish(r_pos) / len(r_pos)
                arow[f"{tag}_pi_star"] = float(clf[(bb, sd, "meta")].loc[arm_key, "pi_star"])
                arow[f"{tag}_vs_stored_rho_logp"] = float(st.spearmanr(res[0], lp_st)[0])
                arow[f"{tag}_vs_stored_top50"] = len(set(topk(res[0])) & set(topk(lp_st))) / K
                arow[f"{tag}_vs_stored_r_pearson"] = float(np.corrcoef(r_pos, r_st)[0, 1])
                arow[f"{tag}_vs_stored_r_spearman"] = float(st.spearmanr(r_pos, r_st)[0])
            if len(seeds) >= 2 and (bb, seeds[0]) in rw and (bb, seeds[1]) in rw:
                l0, l1 = rw[(bb, seeds[0])], rw[(bb, seeds[1])]
                arow[f"rw_{bb}_s{seeds[0]}_vs_s{seeds[1]}_rho_logp"] = float(
                    st.spearmanr(l0, l1)[0])
                arow[f"rw_{bb}_s{seeds[0]}_vs_s{seeds[1]}_top50"] = len(
                    set(topk(l0)) & set(topk(l1))) / K
                z0, z1 = clf[(bb, seeds[0])], clf[(bb, seeds[1])]
                a0 = pd.Series(z0[arm_key + "::r"], index=z0[arm_key + "::names"]).loc[P].values
                a1 = pd.Series(z1[arm_key + "::r"], index=z1[arm_key + "::names"]).loc[P].values
                arow[f"rw_{bb}_s{seeds[0]}_vs_s{seeds[1]}_r_pearson"] = float(
                    np.corrcoef(a0, a1)[0, 1])
                arow[f"rw_{bb}_s{seeds[0]}_vs_s{seeds[1]}_r_spearman"] = float(
                    st.spearmanr(a0, a1)[0])
        arow["welch_unw_vs_stored_crps_rho_logp"] = (
            float(st.spearmanr(res_u[0], lp_store[f"{arm_key}|stored_crps"])[0]) if "crps" in bbs
            else None)
        anchor_rows.append(arow)
    log("anchor arms done")

    # ---------------- planted arms ----------------
    for j, (_, r) in enumerate(arms.iterrows()):
        g = by_arm[r.arm_id]
        pos_names = g.obs_name.values
        role = g.role.values
        Xc, Xp = rows_X(ctrl_names[r.ct]), rows_X(pos_names)
        res_u = welch(ENG_UNW, Xc, Xp)
        lpw, _, _ = wilcox(Xc, Xp)
        score(r.arm_id, r.pair_key, r.split, "welch_unw", res_u[0])
        score(r.arm_id, r.pair_key, r.split, "wilcoxon", lpw)
        for bb in bbs:
            for sd in seeds:
                z = clf[(bb, sd)]
                rs = pd.Series(z[r.arm_id + "::r"], index=z[r.arm_id + "::names"])
                r_pos = rs.loc[pos_names].values
                r_ctl = rs.loc[ctrl_names[r.ct]].values
                mrow = dict(arm_id=r.arm_id, backbone=bb, seed=sd,
                            pi_star=float(clf[(bb, sd, "meta")].loc[r.arm_id, "pi_star"]),
                            n_calib_runs=int(clf[(bb, sd, "meta")].loc[r.arm_id, "n_calib_runs"]),
                            r_real_mean=float(r_pos[role == "real"].mean()),
                            r_added_mean=(float(r_pos[role == "added"].mean())
                                          if (role == "added").any() else float("nan")),
                            r_ctrl_mean=float(r_ctl.mean()),
                            auroc_real_vs_added=auroc(r_pos[role == "real"],
                                                      r_pos[role == "added"]),
                            auroc_real_vs_ctrl=auroc(r_pos[role == "real"], r_ctl),
                            auroc_added_vs_ctrl=(auroc(r_pos[role == "added"], r_ctl)
                                                 if (role == "added").any() else float("nan")),
                            weight_share_real=float(r_pos[role == "real"].sum()
                                                    / max(r_pos.sum(), 1e-12)),
                            kish_eff_pos=kish(r_pos) / len(r_pos), kish_n_pos=kish(r_pos),
                            kish_n_real_only=kish(r_pos[role == "real"]), kish_n_ctrl=kish(r_ctl))
                for tag, wc in [(f"rw_{bb}_s{sd}", r_ctl), (f"rwpos_{bb}_s{sd}", None)]:
                    res = welch(ENG_RW, Xc, Xp, w_pos=r_pos, w_ctrl=wc)
                    if res is None:
                        mrow[f"{tag.split('_')[0]}_failed"] = True
                        continue
                    score(r.arm_id, r.pair_key, r.split, tag, res[0])
                mech_rows.append(mrow)
        if j % 20 == 0:
            log(f"diluted arm {j + 1}/{len(arms)}")

    pd.DataFrame(rec_rows).to_csv(os.path.join(a.out, "recovery_long.tsv"), sep="\t", index=False)
    pd.DataFrame(mech_rows).to_csv(os.path.join(a.out, "mechanism_arms.tsv"), sep="\t", index=False)
    pd.DataFrame(anchor_rows).to_csv(os.path.join(a.out, "anchor_checks.tsv"), sep="\t",
                                     index=False)
    np.savez_compressed(os.path.join(a.out, "logp_arms.npz"), genes=genes.astype(str), **lp_store)
    np.savez_compressed(os.path.join(a.out, "logp_yardsticks.npz"), genes=genes.astype(str), **ylp)
    with open(os.path.join(a.out, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    log("done")


if __name__ == "__main__":
    main()
