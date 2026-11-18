"""Calls, true-negative calibration and growth of Replogle genome-wide (Fig. 2d and the growth
numbers of the text of Fig. 2c), with Replogle essential alongside.

Reads the annotated table of Replogle genome-wide (`annotate_genome_wide.py`: pertscan with the own
target and the 978 listed CRISPRi neighbours excluded, full_q / full_z; the E-test on 50 PCs of all
genes with the target kept, E_p / E_q; the control-null columns of the base table are reported but
not used by the figures) and the Replogle essential master table (`build_tables.py`). Writes into
--out-dir:
- hit_numbers.tsv: calls and call groups per subset;
- ntc_calibration.tsv (Fig. 2d): calls of the 249 non-targeting elements tested as perturbations,
  Clopper-Pearson intervals and the expected number under rule R1 (0.05 R / m n_null), and
  ntc_calibration_essential_vs_genome_wide.tsv, ntc_descriptive.tsv,
  ntc_calls_by_size_tertile.tsv;
- growth_shares_fig2c_style.tsv: share with a strong growth defect (gamma < -0.2) per call group;
- growth_recall_ed2d_style.tsv: recall of the strong-defect perturbations, with exact McNemar tests;
- growth_spearman_check.tsv, growth_group_auc_check.tsv (text of Fig. 2c): rank correlations and
  depletion AUCs of each call group against not-detected perturbations, bootstrap intervals
  (B 2,000, numpy.random.default_rng(20261110), drawn in this order);
- growth_matched_depth.tsv and the comparisons of the two screens
  (essential_genome_wide_*.tsv, essential_groups_called_in_genome_wide.tsv).
Growth: gamma of the companion screen of Replogle et al. 2022 (eLife 81856, Supp. file 2; mean of
the two replicates) and of Horlbeck et al. 2016; the table's columns are minus gamma.

    python -m analyses.pertscan_vs_etest.genome_wide_calls \
        --annotated all_arms_rescored.tsv.gz --master-k562 master/master_k562.tsv --out-dir out
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

SEED = 20261110
ESS, GW = "Replogle essential", "Replogle genome-wide"
ELIFE_ESS = "eLife companion gamma (the paper's source for Replogle essential)"


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    return proportion_confint(k, n, alpha=0.05, method="wilson")


def cp(k, n):
    return proportion_confint(k, n, alpha=0.05, method="beta")


def fmt(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100*k/n:.1f}%, {100*lo:.1f}-{100*hi:.1f})" if n else f"{k}/0"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--annotated", required=True,
                    help="annotated table of Replogle genome-wide (annotate_genome_wide.py)")
    ap.add_argument("--master-k562", required=True, help="master table of Replogle essential")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    ANNOTATED, ESSENTIAL_MASTER, RES = a.annotated, a.master_k562, a.out_dir
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # ----------------------------------------------------------------------------------------- load
    d = pd.read_csv(ANNOTATED, sep="\t")
    d["ntc"] = d.ntc.astype(str).eq("True")
    d["target_present"] = d.target_present.astype(str).eq("True")
    assert len(d) == 9771 and d.ntc.sum() == 249 and d.arm.is_unique
    d["ps_full"] = d.full_q < 0.05
    d["ps_ctrl"] = d.control_q < 0.05
    d["et"] = d.E_q < 0.05
    assert (d.ps_full.sum(), d.ps_ctrl.sum(), d.et.sum()) == (4557, 4563, 3512)
    for null, col in [("full", "ps_full"), ("control", "ps_ctrl")]:
        grp = np.select([d[col] & d.et, d[col] & ~d.et, ~d[col] & d.et], ["both", "PS_only",
                "ET_only"], "ND")
        d[f"grp_{null}"] = grp
        ref = d[f"{null}_group"].map({"Both": "both", "PertScan only": "PS_only",
                                      "E-test only": "ET_only", "Neither": "ND"})
        assert (ref == d[f"grp_{null}"]).all()
    d["gamma_comp"] = -d.companion
    d["gamma_horl"] = -d.horlbeck

    k6 = pd.read_csv(ESSENTIAL_MASTER, sep="\t", low_memory=False)
    k6["nontargeting"] = k6.nontargeting.astype(bool)
    k6["ps"] = k6.pertscan_call.astype(bool)
    k6["et"] = k6.etest_call_bh.astype(bool)
    k6["grp"] = np.select([k6.ps & k6.et, k6.ps & ~k6.et, ~k6.ps & k6.et], ["both", "PS_only",
            "ET_only"], "ND")
    assert len(k6) == 1957 and k6.nontargeting.sum() == 46

    out = {}

    # ------------------------------------------------------------------------------- 1. hit numbers
    rows = []
    for null in ["full", "control"]:
        for subset, m in [("gene arms", ~d.ntc), ("NTC arms", d.ntc), ("all arms", d.ntc | ~d.ntc)]:
            vc = d.loc[m, f"grp_{null}"].value_counts()
            rows.append(dict(dataset=GW, pertscan_null=null, subset=subset, n=int(m.sum()),
                             both=int(vc.get("both", 0)), PS_only=int(vc.get("PS_only", 0)),
                             ET_only=int(vc.get("ET_only", 0)), ND=int(vc.get("ND", 0)),
                             pertscan_calls=int(d.loc[m, "ps_full" if null == "full"
                                                      else "ps_ctrl"].sum()),
                             etest_calls=int(d.loc[m, "et"].sum())))
    for subset, m in [("gene arms", ~k6.nontargeting), ("NTC arms", k6.nontargeting), ("all arms",
            k6.nontargeting | ~k6.nontargeting)]:
        vc = k6.loc[m, "grp"].value_counts()
        rows.append(dict(dataset=ESS + " (paper)",
                         pertscan_null="full (paper run, +319 neighbours)", subset=subset,
                         n=int(m.sum()), both=int(vc.get("both", 0)), PS_only=int(vc.get("PS_only",
                                 0)),
                         ET_only=int(vc.get("ET_only", 0)), ND=int(vc.get("ND", 0)),
                         pertscan_calls=int(k6.loc[m, "ps"].sum()), etest_calls=int(k6.loc[m,
                                 "et"].sum())))
    H = pd.DataFrame(rows)
    H.to_csv(os.path.join(RES, "hit_numbers.tsv"), sep="\t", index=False)
    print(H.to_string(index=False))

    # --------------------------------------------------------------------------- 2. NTC calibration
    rows = []


    def calib(dataset, method, k, n, R, m):
        lo, hi = cp(k, n)
        p_exp = 0.05 * R / m
        e = n * p_exp
        return dict(dataset=dataset, method=method, ntc_called=k, ntc_tested=n, rate=k / n,
                    cp95_lo=lo, cp95_hi=hi,
                    calls_all_arms_R=R, arms_m=m, R1_expected_rate=p_exp, R1_expected_calls=e,
                    obs_over_expected=k / e,
                    binom_p_ge_k_at_R1=stats.binom.sf(k - 1, n, p_exp),
                    binom_p_ge_k_at_5pct=stats.binom.sf(k - 1, n, 0.05),
                    G1_binom_p_ge_k_at_10pct=stats.binom.sf(k - 1, n, 0.10))


    m8 = len(d)
    rows.append(calib(GW, "PertScan full null", int((d.ntc & d.ps_full).sum()), 249,
                      int(d.ps_full.sum()), m8))
    rows.append(calib(GW, "PertScan control null", int((d.ntc & d.ps_ctrl).sum()), 249,
                      int(d.ps_ctrl.sum()), m8))
    rows.append(calib(GW, "E-test (BH, target kept; rerun)", int((d.ntc & d.et).sum()), 249,
                      int(d.et.sum()), m8))
    m6 = len(k6)
    rows.append(calib(ESS + " (paper)", "PertScan (paper run)",
                      int((k6.nontargeting & k6.ps).sum()), 46, int(k6.ps.sum()), m6))
    rows.append(calib(ESS + " (paper)", "E-test (paper, BH, target kept)",
                      int((k6.nontargeting & k6.et).sum()), 46, int(k6.et.sum()), m6))
    C = pd.DataFrame(rows)
    # Replogle essential vs genome-wide, for the same method family
    extra = []
    for meth6, meth8 in [("PertScan (paper run)", "PertScan full null"), ("PertScan (paper run)",
            "PertScan control null"),
                         ("E-test (paper, BH, target kept)", "E-test (BH, target kept; rerun)")]:
        a = C[(C.dataset == ESS + " (paper)") & (C.method == meth6)].iloc[0]
        b = C[(C.dataset == GW) & (C.method == meth8)].iloc[0]
        tab = [[a.ntc_called, a.ntc_tested - a.ntc_called], [b.ntc_called, b.ntc_tested
                                                             - b.ntc_called]]
        extra.append(dict(comparison=f"{meth6} ({ESS}) vs {meth8} ({GW})",
                          fisher_p=stats.fisher_exact(tab)[1],
                          p_le_essential_count_if_genome_wide_rate=stats.binom.cdf(
                              a.ntc_called, a.ntc_tested, b.rate),
                          essential_calls_needed_for_R1_binom_p_lt_0p05=int(stats.binom.isf(
                              0.05, a.ntc_tested, a.R1_expected_rate) + 1)))
    C.to_csv(os.path.join(RES, "ntc_calibration.tsv"), sep="\t", index=False, float_format="%.5g")
    E = pd.DataFrame(extra)
    E.to_csv(os.path.join(RES, "ntc_calibration_essential_vs_genome_wide.tsv"), sep="\t",
             index=False,
             float_format="%.5g")
    print(C.to_string(index=False))
    print(E.to_string(index=False))

    # NTC descriptive: raw E-test p, sign test, size relation
    ntc = d[d.ntc]
    rows = []
    for name, s in [("PertScan full z", ntc.full_z), ("PertScan control z", ntc.control_z)]:
        kplus = int((s > 0).sum())
        rows.append(dict(stat=f"{name}: arms with z>0 (G2 sign test)", value=f"{kplus}/249",
                         p=stats.binom.sf(kplus - 1, 249, 0.5), extra=f"median z {s.median():.3f}"))
        r = stats.spearmanr(s, np.log(ntc.n_cells))
        rows.append(dict(stat=f"{name}: Spearman vs log n_cells (NTC)", value=f"{r.statistic:.3f}",
                         p=r.pvalue, extra=""))
    kE = int((ntc.E_p < 0.05).sum())
    rows.append(dict(stat="E-test raw p<0.05 among NTC", value=f"{kE}/249", p=stats.binom.sf(kE - 1,
            249, 0.05),
                     extra=f"expected 12.45; KS vs U(0,1) "
                           f"p={stats.kstest(ntc.E_p, 'uniform').pvalue:.3g}"))
    kE1 = int((ntc.E_p < 0.01).sum())
    rows.append(dict(stat="E-test raw p<0.01 among NTC", value=f"{kE1}/249", p=stats.binom.sf(kE1
            - 1, 249, 0.01), extra="expected 2.49"))
    r = stats.spearmanr(-np.log10(ntc.E_p), np.log(ntc.n_cells))
    rows.append(dict(stat="E-test -log10 p vs log n_cells (NTC)", value=f"{r.statistic:.3f}",
                     p=r.pvalue, extra=""))
    n6 = k6[k6.nontargeting]
    kE6 = int((n6.etest_p < 0.05).sum())
    rows.append(dict(stat=f"{ESS}: E-test raw p<0.05 among NTC (paper inclusive run)",
                     value=f"{kE6}/46",
                     p=stats.binom.sf(kE6 - 1, 46, 0.05),
                     extra=f"KS vs U(0,1) p={stats.kstest(n6.etest_p, 'uniform').pvalue:.3g}"))
    kp6 = int((n6.pertscan_z > 0).sum())
    rows.append(dict(stat=f"{ESS}: PertScan z>0 among NTC (paper run)", value=f"{kp6}/46",
                     p=stats.binom.sf(kp6 - 1, 46, 0.5),
                     extra=f"median z {n6.pertscan_z.median():.3f}"))
    r = stats.spearmanr(n6.pertscan_z, np.log(n6.n_cells))
    rows.append(dict(stat=f"{ESS}: PertScan z vs log n_cells (NTC)", value=f"{r.statistic:.3f}",
                     p=r.pvalue, extra=""))
    # called vs uncalled NTC size
    for name, col in [("PertScan full", "ps_full"), ("PertScan control", "ps_ctrl"), ("E-test",
            "et")]:
        a, b = ntc.loc[ntc[col], "n_cells"], ntc.loc[~ntc[col], "n_cells"]
        rows.append(dict(stat=f"{GW} NTC n_cells called vs not ({name})",
                         value=f"median {a.median():.0f} vs {b.median():.0f}",
                         p=stats.mannwhitneyu(a, b).pvalue, extra=""))
    # NTC call overlap
    rows.append(dict(stat=f"{GW} NTC called by PertScan full AND E-test", value=int((ntc.ps_full
            & ntc.et).sum()), p=np.nan,
                     extra=f"any of three: {int((ntc.ps_full | ntc.ps_ctrl | ntc.et).sum())}"))
    N = pd.DataFrame(rows)
    N.to_csv(os.path.join(RES, "ntc_descriptive.tsv"), sep="\t", index=False, float_format="%.4g")
    print(N.to_string(index=False))

    # NTC call rate by size tertile (same tertiles as design D: NTC n_cells tertiles)
    q = np.quantile(ntc.n_cells, [1 / 3, 2 / 3])
    rows = []
    for lo_, hi_, lab in [(0, q[0], "T1"), (q[0], q[1], "T2"), (q[1], 1e9, "T3")]:
        sub = ntc[(ntc.n_cells > lo_) & (ntc.n_cells <= hi_)]
        for name, col in [("PertScan full", "ps_full"), ("PertScan control", "ps_ctrl"), ("E-test",
                "et")]:
            k = int(sub[col].sum())
            rows.append(dict(tertile=lab, n_range=f"{sub.n_cells.min()}-{sub.n_cells.max()}",
                             method=name, called=k,
                             n=len(sub), rate=k / len(sub)))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "ntc_calls_by_size_tertile.tsv"), sep="\t",
                              index=False, float_format="%.4g")

    # ------------------------------------------------------------------------------------ 3. growth
    g = d[~d.ntc].copy()
    rows = []


    def shares(df, gcol, growth_col, label, universe):
        fin = df[df[growth_col].notna()]
        strong = fin[growth_col] < -0.2
        out_ = []
        for grp in ["PS_only", "both", "ET_only", "ND"]:
            msk = fin[gcol] == grp
            k, n = int((strong & msk).sum()), int(msk.sum())
            lo, hi = wilson(k, n)
            out_.append(dict(source=label, universe=universe, grouping=gcol, group=grp, strong=k,
                             n=n,
                             share=k / n if n else np.nan, wilson_lo=lo, wilson_hi=hi,
                             median_gamma=float(fin.loc[msk, growth_col].median()) if n
                             else np.nan))
        return out_


    for label, gcol6 in [(ELIFE_ESS, "gamma_comp"),
                         ("Horlbeck 2016 gamma", "gamma_horl")]:
        for gcol in ["grp_full", "grp_control"]:
            rows += shares(g, gcol, gcol6, label, GW + " gene arms >=40 cells")
            rows += shares(g[g.n_cells >= 76], gcol, gcol6, label, GW + " gene arms >=76 cells")
    # Replogle essential rows of the master table (>=76 cells: Fig. 2c; all: Extended Data Fig. 2d)
    k6g = k6[~k6.nontargeting].copy()
    for uni, m in [(ESS + " gene arms >=76 cells (Fig. 2c)", k6g.retained_ge76.astype(bool)),
                   (ESS + " gene arms >=40 cells", k6g.n_cells >= 40)]:
        rows += shares(k6g[m], "grp", "growth_gamma_mean_elife",
                       ELIFE_ESS, uni)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(RES, "growth_shares_fig2c_style.tsv"), sep="\t", index=False,
             float_format="%.4g")
    print(S.to_string(index=False))

    # ED2d-style recall of strong-defect arms
    rows = []


    def recall(df, growth_col, label, universe, calls):
        fin = df[df[growth_col].notna()]
        strong = fin[fin[growth_col] < -0.2]
        out_ = []
        for name, col in calls:
            k, n = int(strong[col].sum()), len(strong)
            lo, hi = wilson(k, n)
            out_.append(dict(source=label, universe=universe, method=name, recalled=k,
                             strong_arms=n, recall=k / n,
                             wilson_lo=lo, wilson_hi=hi))
        # paired McNemar exact between the first two call sets and the E-test
        for a_name, a_col in calls[:-1]:
            b_name, b_col = calls[-1]
            b01 = int((strong[a_col] & ~strong[b_col]).sum())
            b10 = int((~strong[a_col] & strong[b_col]).sum())
            out_.append(dict(source=label, universe=universe,
                             method=f"McNemar {a_name} vs {b_name}",
                             recalled=b01, strong_arms=b10, recall=np.nan,
                             wilson_lo=stats.binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10
                             else np.nan, wilson_hi=np.nan))
        return out_


    calls8 = [("PertScan full", "ps_full"), ("PertScan control", "ps_ctrl"), ("E-test", "et")]
    for label, gc in [("eLife companion gamma", "gamma_comp"), ("Horlbeck 2016 gamma",
                                                                "gamma_horl")]:
        rows += recall(g, gc, label, GW + " gene arms >=40 cells", calls8)
        rows += recall(g[g.n_cells >= 76], gc, label, GW + " gene arms >=76 cells", calls8)
    rows += recall(k6g, "growth_gamma_mean_elife", "eLife companion gamma",
                   ESS + " gene arms (Extended Data Fig. 2d)",
                   [("PertScan (paper)", "ps"), ("E-test (paper)", "et")])
    Rc = pd.DataFrame(rows)
    Rc.to_csv(os.path.join(RES, "growth_recall_ed2d_style.tsv"), sep="\t", index=False,
              float_format="%.4g")
    print(Rc.to_string(index=False))

    # growth checks: Spearman rho (+ paired bootstrap CI of the difference) and MWU AUCs with
    # bootstrap CIs
    rows = []
    B = 2000
    for src in ["horlbeck", "companion"]:
        u = g[g[src].notna()].reset_index(drop=True)
        r_ps = stats.spearmanr(u.full_z, u[src]).statistic
        r_pc = stats.spearmanr(u.control_z, u[src]).statistic
        r_et = stats.spearmanr(-u.E_p, u[src]).statistic
        # paired bootstrap of rank correlations (ranks recomputed per resample)
        idx = rng.integers(0, len(u), size=(B, len(u)))
        diffs = []
        fz, ep, gy = u.full_z.to_numpy(), (-u.E_p).to_numpy(), u[src].to_numpy()
        for b in range(B):
            ii = idx[b]
            diffs.append(stats.spearmanr(fz[ii], gy[ii]).statistic - stats.spearmanr(ep[ii],
                    gy[ii]).statistic)
        diffs = np.array(diffs)
        rows.append(dict(endpoint=src, n=len(u), rho_pertscan_full_z=r_ps,
                         rho_pertscan_control_z=r_pc, rho_etest_negp=r_et,
                         delta_full_minus_etest=r_ps - r_et, boot95_lo=np.quantile(diffs, 0.025),
                         boot95_hi=np.quantile(diffs, 0.975),
                         boot_frac_le0=float((diffs <= 0).mean())))
        for tp in [True, False]:
            v = u[u.target_present == tp]
            rows.append(dict(endpoint=f"{src} target_present={tp}", n=len(v),
                             rho_pertscan_full_z=stats.spearmanr(v.full_z, v[src]).statistic,
                             rho_pertscan_control_z=stats.spearmanr(v.control_z, v[src]).statistic,
                             rho_etest_negp=stats.spearmanr(-v.E_p, v[src]).statistic))
    RHO = pd.DataFrame(rows)
    RHO.to_csv(os.path.join(RES, "growth_spearman_check.tsv"), sep="\t", index=False,
               float_format="%.4g")
    print(RHO.to_string(index=False))


    def auc_ci(a, b, B=2000):
        a, b = np.asarray(a), np.asarray(b)
        auc = stats.mannwhitneyu(a, b).statistic / (len(a) * len(b))
        p = stats.mannwhitneyu(a, b).pvalue
        bs = []
        for _ in range(B):
            aa = a[rng.integers(0, len(a), len(a))]
            bb = b[rng.integers(0, len(b), len(b))]
            bs.append(stats.mannwhitneyu(aa, bb).statistic / (len(aa) * len(bb)))
        return auc, p, np.quantile(bs, 0.025), np.quantile(bs, 0.975)


    rows = []
    for src in ["horlbeck", "companion"]:
        for null in ["full", "control"]:
            u = g[g[src].notna()]
            G_ = {k_: u.loc[u[f"grp_{null}"] == k_, src] for k_ in ["both", "PS_only", "ET_only",
                    "ND"]}
            for a_, b_ in [("PS_only", "ND"), ("ET_only", "ND"), ("PS_only", "ET_only"), ("both",
                    "PS_only")]:
                auc, p, lo, hi = auc_ci(G_[a_], G_[b_])
                rows.append(dict(endpoint=src, null=null, comparison=f"{a_} vs {b_}",
                                 n_a=len(G_[a_]), n_b=len(G_[b_]),
                                 AUC_depletion=auc, mwu_p=p, boot95_lo=lo, boot95_hi=hi))
    AUC = pd.DataFrame(rows)
    AUC.to_csv(os.path.join(RES, "growth_group_auc_check.tsv"), sep="\t", index=False,
               float_format="%.4g")
    print(AUC.to_string(index=False))

    # matched-depth comparison: each test's top-k gene arms, k = the other test's number of gene
    # calls
    rows = []
    gz = g.sort_values("full_z", ascending=False)
    # E-test ranking; ties broken by nothing E-specific
    ge = g.sort_values(["E_p", "full_z"], ascending=[True, False])
    nE, nP = int(g.et.sum()), int(g.ps_full.sum())
    for k_, lab in [(nE, f"k = E-test gene calls ({nE})"),
                    (nP, f"k = PertScan full gene calls ({nP})")]:
        topP, topE = set(gz.arm[:k_]), set(ge.arm[:k_])
        if k_ == nE:
            topE = set(g.arm[g.et])  # exactly the E-test call set
        if k_ == nP:
            topP = set(g.arm[g.ps_full])
        for src, gc in [("companion", "gamma_comp"), ("horlbeck", "gamma_horl")]:
            fin = g[g[gc].notna()].set_index("arm")
            strong = set(fin.index[fin[gc] < -0.2])
            for nm, S_ in [("PertScan top-k only", topP - topE), ("E-test top-k only", topE - topP),
                           ("both top-k", topP & topE)]:
                S2 = S_ & set(fin.index)
                k2 = len(S2 & strong)
                lo, hi = wilson(k2, len(S2))
                rows.append(dict(depth=lab, endpoint=src, set=nm, n_with_gamma=len(S2), strong=k2,
                                 share=k2 / len(S2) if S2 else np.nan, wilson_lo=lo, wilson_hi=hi,
                                 median_gamma=float(fin.loc[sorted(S2), gc].median()) if S2
                                 else np.nan))
            rows.append(dict(depth=lab, endpoint=src, set="recall of strong: PertScan top-k",
                             n_with_gamma=len(strong),
                             strong=len(strong & topP), share=len(strong & topP) / len(strong)))
            rows.append(dict(depth=lab, endpoint=src, set="recall of strong: E-test top-k",
                             n_with_gamma=len(strong),
                             strong=len(strong & topE), share=len(strong & topE) / len(strong)))
    MD = pd.DataFrame(rows)
    MD.to_csv(os.path.join(RES, "growth_matched_depth.tsv"), sep="\t", index=False,
              float_format="%.4g")
    print(MD.to_string(index=False))

    # -------------------------------------------------- 4. Replogle essential vs genome-wide
    a6 = k6g[["arm", "n_cells", "ps", "et", "grp", "pertscan_z", "etest_p",
              "growth_gamma_mean_elife"]].rename(
        columns={c: c + "_essential" for c in ["n_cells", "ps", "et", "grp", "pertscan_z",
                                               "etest_p", "growth_gamma_mean_elife"]})
    a8 = g[["arm", "n_cells", "ps_full", "ps_ctrl", "et", "grp_full", "full_z", "E_p", "gamma_comp",
            "target_present"]].rename(
        columns={c: c + "_genome_wide" for c in ["n_cells", "ps_full", "ps_ctrl", "et",
                                                 "grp_full", "full_z", "E_p", "gamma_comp",
                                                 "target_present"]})
    J = a6.merge(a8, on="arm", how="inner", validate="1:1")
    rows = [dict(item=ESS + " gene arms", value=len(a6)),
            dict(item=GW + " gene arms", value=len(a8)),
            dict(item="shared genes (exact symbol)", value=len(J)),
            dict(item=f"{ESS} genes absent from {GW} arms", value=len(set(a6.arm) - set(a8.arm))),
            dict(item=f"example genes only in {ESS}", value=",".join(sorted(set(a6.arm)
                    - set(a8.arm))[:15]))]


    def kappa(x, y):
        x, y = np.asarray(x, bool), np.asarray(y, bool)
        po = (x == y).mean()
        pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        return (po - pe) / (1 - pe), po


    for nm, c6, c8 in [(f"PertScan {ESS} (paper) vs PertScan {GW} full", "ps_essential",
                        "ps_full_genome_wide"),
                       (f"PertScan {ESS} (paper) vs PertScan {GW} control", "ps_essential",
                        "ps_ctrl_genome_wide"),
                       (f"E-test {ESS} (paper) vs E-test {GW}", "et_essential", "et_genome_wide"),
                       (f"PertScan {GW} full vs E-test {GW} (shared genes)", "ps_full_genome_wide",
                        "et_genome_wide"),
                       (f"PertScan {ESS} vs E-test {ESS} (shared genes)", "ps_essential",
                        "et_essential")]:
        kap, po = kappa(J[c6], J[c8])
        tab = pd.crosstab(J[c6], J[c8])
        rows.append(dict(item=nm,
                         value=f"kappa {kap:.3f}; agreement {po:.3f}; essential/first called "
                               f"{int(J[c6].sum())}, "
                                        f"genome-wide/second called {int(J[c8].sum())}; both "
                                        f"{int((J[c6] & J[c8]).sum())}; "
                                        f"first only {int((J[c6] & ~J[c8]).sum())}; second only "
                                        f"{int((~J[c6] & J[c8]).sum())}; "
                                        f"neither {int((~J[c6] & ~J[c8]).sum())}"))
    rz = stats.spearmanr(J.pertscan_z_essential, J.full_z_genome_wide).statistic
    rows.append(dict(item=f"Spearman pertscan z {ESS} vs {GW} (shared)", value=f"{rz:.3f}"))
    rho = stats.spearmanr(-np.log10(J.etest_p_essential.clip(1e-6)),
                          -np.log10(J.E_p_genome_wide)).statistic
    rows.append(dict(item=f"Spearman E-test -log10p {ESS} vs {GW} (shared)", value=f"{rho:.3f}"))
    rows.append(dict(item=f"median n_cells shared genes {ESS} / {GW}",
                     value=f"{J.n_cells_essential.median():.0f} / "
                           f"{J.n_cells_genome_wide.median():.0f}"))
    OV = pd.DataFrame(rows)
    xt = pd.crosstab(J.grp_essential, J.grp_full_genome_wide, margins=True)
    OV.to_csv(os.path.join(RES, "essential_genome_wide_overlap.tsv"), sep="\t", index=False)
    xt.to_csv(os.path.join(RES, "essential_genome_wide_group_crosstab_fullnull.tsv"), sep="\t")
    print(OV.to_string(index=False))
    print(xt)
    # calls of Replogle essential also called in Replogle genome-wide, by group
    rows = []
    for grp in ["both", "PS_only", "ET_only", "ND"]:
        s = J[J.grp_essential == grp]
        ps8, et8 = s.ps_full_genome_wide, s.et_genome_wide
        rows.append(dict(essential_group=grp, n=len(s), genome_wide_pertscan_full=int(ps8.sum()),
                         genome_wide_etest=int(et8.sum()), genome_wide_both=int((ps8 & et8).sum()),
                         genome_wide_either=int((ps8 | et8).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "essential_groups_called_in_genome_wide.tsv"),
                              sep="\t", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    J.to_csv(os.path.join(RES, "essential_genome_wide_shared_genes.tsv.gz"), sep="\t", index=False,
             float_format="%.6g")


if __name__ == "__main__":
    main()
