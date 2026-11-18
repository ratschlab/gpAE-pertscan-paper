"""Tables of the factorial decomposition (Supplementary Table 1) from the arrays of decompose.py:
calibration, scoring and anchors.

Factorial cells: basis (ps / et) x statistic (l2 / edist / energy) x null (n1 / n2) x calibration
  p+BH   p = #(null >= obs) / R (scperturb's convention), BH per cell type over its 28
         perturbations, call q < 0.05
  z+SAM  pertscan.stats.compute_sam_fdr: z = (obs - null mean) / (null sd + s0), s0 = 5th
         percentile of the null sds of the cell type, FDR from pooled null z counts, call q < 0.05
Scores for AP / AUROC (84 pairs pooled, validated 12 against 72): -log10 p (ties form one threshold)
or z. Pseudo-perturbations: the share with p < 0.05 and the null families (28 pseudo-perturbations)
with at least one call. Anchors: the E-test basis against the stored 100-PC E-test, and the
ablation basis against the stored shared-space run.

Writes factorial.tsv, pseudo_arm_calibration.tsv, pseudo_arm_families.tsv, per_arm_long.tsv,
anchors.tsv, null_shapes_discordant.tsv and summary.txt into --out.

    python -m analyses.etest_ablations.decomposition_tables --arrays decomp \
        --pairs fig1e_santinha_pairs.tsv --etest-dir etest --ablation spca/santinha/sam_fdr_df.tsv \
        --out decomposition
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from pertscan.stats import compute_sam_fdr
from scipy.stats import skew
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

IN = RES = PAIRS = ETEST = ABLATION = None      # set by main()
CTS = ("Interneurons", "Deep_layer_neurons", "Supp_layer_neurons")
STATS = ("l2", "edist", "energy")
BASES = ("ps", "et")
NULLS = ("n1", "n2")
PSEUDO_SIZES = (75, 150, 300)
DISCORDANT = [("Interneurons", "Dgcr8"), ("Deep_layer_neurons", "Dgcr14"),
              ("Supp_layer_neurons", "Dgcr14"), ("Deep_layer_neurons", "Gnb1l")]


def labels():
    p = pd.read_csv(PAIRS, sep="\t")
    assert p.validated.sum() == 12 and len(p) == 84
    return p.set_index(["cell_type", "perturbation"]).validated.astype(bool)


def load():
    return {ct: dict(np.load(os.path.join(IN, f"decomp_{ct}.npz"))) for ct in CTS}


def sam(D, b, nu):
    """compute_sam_fdr on one (basis, null): returns DataFrame indexed by (cell_type,
    perturbation)."""
    parts = []
    for ct in CTS:
        d = D[ct]
        obs, null = d[f"{b}_obs"], d[f"{b}_{nu}"].astype(np.float64)       # (3, A), (3, A, R)
        A, R = obs.shape[1], null.shape[2]
        arms = d["arm_names"]
        rep = np.concatenate([np.ones(A, int), np.repeat(np.arange(2, R + 2), A)])
        pert = np.concatenate([arms, np.tile(arms, R)])
        cols = {s: np.concatenate([obs[i], null[i].T.reshape(-1)]) for i, s in enumerate(STATS)}
        parts.append(pd.DataFrame({"n_cells": "full_data", "cell_type": ct, "perturbation": pert,
                                   "rep": rep, **cols}))
    df, _ = compute_sam_fdr(pd.concat(parts, ignore_index=True), metrics=STATS, s0_percentile=5)
    return df.set_index(["cell_type", "perturbation"])


def perarm(D, b, nu):
    rows = []
    for ct in CTS:
        d = D[ct]
        obs, null = d[f"{b}_obs"], d[f"{b}_{nu}"].astype(np.float64)
        for i, s in enumerate(STATS):
            nm, sd = null[i].mean(1), null[i].std(1, ddof=1)
            s0 = np.percentile(sd, 5)
            p = (null[i] >= obs[i][:, None]).mean(1)
            q = multipletests(p, method="fdr_bh")[1]
            zn = (null[i] - nm[:, None]) / (sd[:, None] + s0)
            z = (obs[i] - nm) / (sd + s0)
            for k, arm in enumerate(d["arm_names"]):
                rows.append(dict(cell_type=ct, perturbation=arm, basis=b, null=nu, stat=s,
                                 n_arm=int(d["n_arm"][k]), obs=obs[i][k], null_mean=nm[k],
                                 null_sd=sd[k],
                                 null_skew=float(skew(null[i][k])), s0=s0, p=p[k], q_bh=q[k],
                                 z=z[k],
                                 pct=float((null[i][k] < obs[i][k]).mean()),
                                 tail_z2=float((zn[k] >= 2).mean()),
                                 tail_z3=float((zn[k] >= 3).mean())))
    return pd.DataFrame(rows)


def score(y, s):
    return average_precision_score(y, s), roc_auc_score(y, s)


def main():
    global IN, RES, PAIRS, ETEST, ABLATION
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arrays", required=True,
                    help="output folder of decompose.py (decomp_<cell type>.npz, run_meta.json)")
    ap.add_argument("--pairs", required=True,
                    help="the Santinha pair table (fig1e_santinha_pairs.tsv; the validated pairs)")
    ap.add_argument("--etest-dir", required=True,
                    help="folder of the E-test runs santinha_<cell type>_allgenes_100pc_10k/")
    ap.add_argument("--ablation", required=True,
                    help="sam_fdr_df.tsv of the shared-space run on Santinha")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    IN, RES, PAIRS, ETEST, ABLATION = a.arrays, a.out, a.pairs, a.etest_dir, a.ablation
    os.makedirs(RES, exist_ok=True)
    val = labels()
    D = load()
    meta = json.load(open(os.path.join(IN, "run_meta.json")))
    allrows = []
    for b in BASES:
        for nu in NULLS:
            pa = perarm(D, b, nu)
            sm = sam(D, b, nu)
            for s in STATS:
                pa_s = pa[pa.stat == s].set_index(["cell_type", "perturbation"])
                pa_s = pa_s.assign(z_sam=sm[f"z_{s}"].reindex(pa_s.index).values,
                                   q_sam=sm[f"qval_{s}_sam"].reindex(pa_s.index).values)
                # same z as pertscan
                assert np.allclose(pa_s.z, pa_s.z_sam, atol=1e-6), (b, nu, s)
                allrows.append(pa_s.reset_index())
    long = pd.concat(allrows, ignore_index=True)
    long["validated"] = val.reindex(list(zip(long.cell_type, long.perturbation))).values
    long.to_csv(os.path.join(RES, "per_arm_long.tsv"), sep="\t", index=False)

    # ---- factorial table
    fac = []
    for (b, nu, s), g in long.groupby(["basis", "null", "stat"], sort=False):
        y = g.validated.values
        for cal, called, sc in (("p+BH", g.q_bh < .05, -np.log10(g.p.clip(lower=1e-300))),
                                ("z+SAM", g.q_sam < .05, g.z)):
            ap, au = score(y, sc.values)
            fac.append(dict(basis=b, statistic=s, null=nu, calibration=cal,
                            validated_called=int((called & y).sum()),
                            nonvalidated_called=int((called & ~y).sum()),
                            AP=round(ap, 3), AUROC=round(au, 3)))
    fac = pd.DataFrame(fac)
    fac.to_csv(os.path.join(RES, "factorial.tsv"), sep="\t", index=False)

    # ---- anchors
    anc = []
    et_store = pd.concat([pd.read_csv(os.path.join(ETEST, f"santinha_{ct}_allgenes_100pc_10k",
                                                   "etest_results.tsv"),
                                      sep="\t") for ct in CTS]).set_index(["cell_type",
                                              "perturbation"])
    e = long[(long.basis == "et") & (long.null == "n1") & (long.stat == "edist")].set_index(
        ["cell_type", "perturbation"])
    st = et_store.reindex(e.index)
    se = np.sqrt(np.maximum(st.pvalue * (1 - st.pvalue), 1e-8) * 2 / 10000)
    anc.append(dict(anchor="E-test basis x edist x n1 vs stored E-test 100 PCs",
                    max_rel_edist_diff=float((np.abs(e.obs
                                                     - st.edist) / np.abs(st.edist).clip(
                                                             lower=1e-3)).max()),
                    max_abs_p_diff=float(np.abs(e.p - st.pvalue).max()),
                    max_p_diff_in_MC_sd=float((np.abs(e.p - st.pvalue) / se).max()),
                    stored_bh_calls=int((multipletests_ct(st.pvalue) < .05).sum()),
                    recomputed_bh_calls=int((e.q_bh < .05).sum())))
    ab = pd.read_csv(ABLATION, sep="\t").set_index(
        ["cell_type", "perturbation"])
    for s, col in (("l2", "l2_pca100"), ("energy", "energy_pca100")):
        p = long[(long.basis == "ps") & (long.null == "n2") & (long.stat == s)].set_index(
            ["cell_type", "perturbation"])
        a = ab.reindex(p.index)
        anc.append(dict(anchor=f"PertScan basis x {s} x n2 vs ablation z_{col}",
                        max_abs_z_diff=float(np.abs(p.z - a[f"z_{col}"]).max()),
                        max_abs_q_diff=float(np.abs(p.q_sam - a[f"qval_{col}_sam"]).max()),
                        ablation_calls=int((a[f"qval_{col}_sam"] < .05).sum()),
                        recomputed_calls=int((p.q_sam < .05).sum())))
    anc = pd.DataFrame(anc)
    anc.to_csv(os.path.join(RES, "anchors.tsv"), sep="\t", index=False)

    # ---- null shapes for the discordant pairs
    keys = pd.MultiIndex.from_tuples(DISCORDANT)
    ns = long.set_index(["cell_type", "perturbation"]).loc[keys].reset_index()
    ns = ns[["cell_type", "perturbation", "n_arm", "basis", "stat", "null", "obs", "null_mean",
             "null_sd",
             "null_skew", "z", "pct", "p", "tail_z2", "tail_z3", "q_bh", "q_sam"]]
    ns.to_csv(os.path.join(RES, "null_shapes_discordant.tsv"), sep="\t", index=False)
    pooled_tail = long.groupby(["basis", "null",
                                "stat"]).tail_z3.median().rename("median_arm_tail_z3")

    # ---- pseudo-arm calibration (control cells vs the remaining controls)
    cal, fam = [], []
    rng = np.random.default_rng(20261105)
    for ct in CTS:
        d = D[ct]
        size = d["pseudo_size"]
        for b in BASES:
            obs = d[f"{b}_pseudo_obs"]
            for nu in NULLS:
                nulls = {s: d[f"{b}_pseudo_{nu}_s{s}"].astype(np.float64) for s in PSEUDO_SIZES}
                for i, st_ in enumerate(STATS):
                    nm = {s: nulls[s][i].mean() for s in PSEUDO_SIZES}
                    sd = {s: nulls[s][i].std(ddof=1) for s in PSEUDO_SIZES}
                    p = np.array([(nulls[s][i] >= o).mean() for s, o in zip(size, obs[i])])
                    zr = np.array([(o - nm[s]) / sd[s] for s, o in zip(size, obs[i])])
                    zn_all = np.concatenate([(nulls[s][i] - nm[s]) / sd[s] for s in PSEUDO_SIZES])
                    cal.append(dict(cell_type=ct, basis=b, null=nu, stat=st_, n_pseudo=len(p),
                                    frac_p_lt_05=float((p < .05).mean()),
                                    frac_p_lt_01=float((p < .01).mean()),
                                    frac_z_ge2=float((zr >= 2).mean()),
                                    null_frac_z_ge2=float((zn_all >= 2).mean()),
                                    frac_z_ge3=float((zr >= 3).mean()),
                                    null_frac_z_ge3=float((zn_all >= 3).mean()),
                                    median_z=float(np.median(zr))))
                    # complete-null families of 28 pseudo-arms
                    s0 = None
                    nfam, any_bh, any_sam, fc_bh, fc_sam = 200, 0, 0, 0, 0
                    for _ in range(nfam):
                        pick = rng.choice(len(p), 28, replace=False)
                        qb = multipletests(p[pick], method="fdr_bh")[1]
                        n_bh = int((qb < .05).sum())
                        sds = np.array([sd[size[k]] for k in pick])
                        s0 = np.percentile(sds, 5)
                        z = np.array([(obs[i][k] - nm[size[k]]) / (sd[size[k]] + s0) for k in pick])
                        zn = {s: (nulls[s][i] - nm[s]) / (sd[s] + s0) for s in PSEUDO_SIZES}
                        cnt = {s: np.array([(zn[s] >= t).mean() for t in np.sort(z)[::-1]])
                               for s in PSEUDO_SIZES}
                        thr = np.sort(z)[::-1]
                        Vhat = sum(cnt[size[k]] for k in pick)
                        Rt = np.array([(z >= t).sum() for t in thr])
                        fdr = np.minimum.accumulate((Vhat / np.maximum(Rt, 1))[::-1])[::-1]
                        n_sam = int((fdr < .05).sum()) if (fdr < .05).any() else 0
                        any_bh += n_bh > 0
                        any_sam += n_sam > 0
                        fc_bh += n_bh
                        fc_sam += n_sam
                    fam.append(dict(cell_type=ct, basis=b, null=nu, stat=st_, n_families=nfam,
                                    frac_families_any_call_BH=any_bh / nfam,
                                    mean_false_calls_BH=fc_bh / nfam,
                                    frac_families_any_call_SAM=any_sam / nfam,
                                    mean_false_calls_SAM=fc_sam / nfam))
    pd.DataFrame(cal).to_csv(os.path.join(RES, "pseudo_arm_calibration.tsv"), sep="\t", index=False)
    pd.DataFrame(fam).to_csv(os.path.join(RES, "pseudo_arm_families.tsv"), sep="\t", index=False)

    with open(os.path.join(RES, "summary.txt"), "w") as fh:
        fh.write(json.dumps({k: meta[k] for k in ("versions", "h5ad_var_columns", "h5ad_X_type")},
                            indent=1))
        fh.write("\n\nper cell type (E-test basis):\n")
        fh.write(json.dumps(meta["cell_types"], indent=1, default=str))
        fh.write("\n\nanchors:\n" + anc.to_string(index=False))
        fh.write("\n\nfactorial:\n" + fac.to_string(index=False))
        fh.write("\n\nmedian per-arm tail P(z_null >= 3):\n" + pooled_tail.to_string())
    print(open(os.path.join(RES, "summary.txt")).read())



def multipletests_ct(pv):
    """BH per cell type on a Series indexed by (cell_type, perturbation)."""
    out = pd.Series(np.nan, index=pv.index)
    for ct in pv.index.get_level_values(0).unique():
        m = pv.index.get_level_values(0) == ct
        out[m] = multipletests(pv[m].values, method="fdr_bh")[1]
    return out


if __name__ == "__main__":
    main()
