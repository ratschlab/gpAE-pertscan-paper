"""Per-perturbation master tables and panel tables of pertscan against the scPerturb E-test on Shi,
Santinha, Frangieh and Replogle essential (Fig. 2, Extended Data Fig. 1e, 2b-2d).

For every tested pair (partition, perturbation), the master table of a dataset joins the pertscan
SAM q and z of the label tables (`--labels`; a call is q < 0.05), the E-test on 50 PCs of the data
as they are (all genes, own target kept: E-distance, permutation p and Benjamini-Hochberg
(primary), Holm and Holm-Sidak q within each partition), the Wilcoxon DEG count without the own
target (Replogle essential: also without the listed CRISPRi neighbours), the cell count, the
true-negative flag, the PC capture of `analyses/pc_capture` and the external endpoints (Frangieh:
fitness, killing and protein; Replogle essential: growth in the companion screen).

The panel tables count calls and overlaps (`panel_a_hits`, `panel_b_overlap`), summarise the DEG
counts per call group (`panel_c_deg_by_category`), score the calls against external positives
(`panel_d1_external_recall`: recall with Clopper-Pearson intervals, PertScan minus E-test with a
paired stratified bootstrap) and count the calls of true-negative perturbations against their
expected number (`panel_d2_nontargeting`): rule R1 = 0.05 R_p / m_p n_null,p for SAM and BH (R_p
calls among the m_p perturbations of partition p, n_null,p true negatives) and rule H1 = 0.05 /
(m_p - R_p + 1) n_null,p for Holm, both compared with the exact leave-one-out call probability in
checks/d2_expected_null_calls_loo.tsv. The ed_* tables hold further comparisons no figure shows.

Inputs: `--labels` (default labels/tables) and `--inputs`, the build_inputs/ folder of the deposit.
Outputs: <out>/master/master_<dataset>.tsv, <out>/panels/*.tsv, <out>/checks/*. Every check of
checks/build_checks.tsv must pass.

    python -m analyses.pertscan_vs_etest.build_tables --inputs build_inputs --out fig2_tables
"""
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score
from statsmodels.stats.multitest import multipletests

ALPHA = 0.05
B_BOOT = 10000
SEED = 20261030
CATS = ["both", "PertScan-only", "E-test-only", "neither"]


# ------------------------------------------------------------------------------------------ helpers
def adj(p, method):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    out[ok] = multipletests(p[ok], method=method)[1]
    return out


def add_corrections(df):
    """BH / Holm / Holm-Sidak on the raw E-test p, within each partition."""
    df = df.copy()
    for col, m in [("etest_q_bh", "fdr_bh"), ("etest_q_holm", "holm"), ("etest_q_holm_sidak",
            "holm-sidak")]:
        df[col] = np.nan
        for part, idx in df.groupby("partition").groups.items():
            df.loc[idx, col] = adj(df.loc[idx, "etest_p"], m)
    df["etest_call_bh"] = df.etest_q_bh < ALPHA
    df["etest_call_holm"] = df.etest_q_holm < ALPHA
    df["pertscan_call"] = df.pertscan_q < ALPHA
    for suf, col in [("", "etest_call_bh"), ("_holm", "etest_call_holm")]:
        p, e = df.pertscan_call, df[col]
        df["category" + suf] = np.select([p & e, p & ~e, ~p & e], CATS[:3], CATS[3])
    return df


def cp_ci(k, n, level=0.95):
    """Clopper-Pearson exact interval for k / n."""
    if n == 0:
        return (np.nan, np.nan)
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return (float(lo), float(hi))


def poisson_ci(k, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else stats.chi2.ppf(a / 2, 2 * k) / 2
    hi = stats.chi2.ppf(1 - a / 2, 2 * (k + 1)) / 2
    return (float(lo), float(hi))


def ap(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    if y[ok].sum() == 0:
        return np.nan
    return float(average_precision_score(y[ok], s[ok]))


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    ok = np.isfinite(s)
    if y[ok].all() or (~y[ok]).all():
        return np.nan
    return float(roc_auc_score(y[ok], s[ok]))


def strat_boot_idx(y, rng):
    """One stratified bootstrap resample (positives and negatives resampled separately)."""
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(~y)
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def md5(path):
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append(dict(check=name, ok=bool(ok), detail=str(detail)))
    if not ok:
        print(f"CHECK FAILED: {name} {detail}", file=sys.stderr)


# ---------------------------------------------------------------------------------------------- Shi
SHI_CT = {"005 L4-5 IT CTX Glut": ("L4_5", "005_L4_5_IT_CTX_Glut",
                                   "005_L4_5_IT_CTX_Glut_q5s0_stats"),
          "052 Pvalb Gaba": ("Pvalb", "052_Pvalb_Gaba", "052_Pvalb_Gaba_q5s0_stats"),
          "151 TH Prkcd Grin2c Glut": ("TH", "151_TH_Prkcd_Grin2c_Glut", "TH_Prkcd_q5s0_stats")}


def load_shi(I, LT):
    rows = []
    for ct, (ek, lab, st) in SHI_CT.items():
        L = pd.read_csv(f"{LT}/shi/significance/pval_df_{lab}.tsv", sep="\t")
        S = pd.read_csv(f"{LT}/shi/stats/sam_fdr_df_{lab}.tsv", sep="\t")
        C = pd.read_csv(f"{LT}/shi/stats/cell_counts_{lab}.tsv", sep="\t")
        ctrl_n_pertscan = int(C.loc[C.perturbation == "Non_target", "n_pert_cells"].iloc[0])
        C = C[C.perturbation != "Non_target"]
        E = pd.read_csv(f"{I}/shi/etest_reference/{ek}/etest_results.tsv", sep="\t")
        EC = pd.concat([pd.read_csv(f, sep="\t")
                        for f in sorted(glob.glob(
                                f"{I}/shi/etest_reference/{ek}/chunk*_cell_counts.tsv"))])
        ctrl_n_etest = int(EC.loc[EC.perturbation == "Non_target", "n_cells"].iloc[0])
        check(f"Shi {ek}: control cells PertScan == E-test", ctrl_n_pertscan == ctrl_n_etest,
              f"{ctrl_n_pertscan} {ctrl_n_etest}")
        EC = EC[EC.perturbation != "Non_target"].drop_duplicates()
        check(f"Shi {ek}: label q == stats q",
              np.allclose(L.set_index("perturbation").qval_l2_sam.sort_index(),
                          S.set_index("perturbation").qval_l2_sam.sort_index(), atol=0, rtol=0))
        check(f"Shi {ek}: same arms in labels / E-test / E-test cell counts / PertScan cell counts",
              set(L.perturbation) == set(E.perturbation) == set(EC.perturbation)
              == set(C.perturbation),
              f"{len(L)} {len(E)} {len(EC)} {len(C)}")
        d = (L[["perturbation", "qval_l2_sam"]].rename(columns={"qval_l2_sam": "pertscan_q"})
             .merge(S[["perturbation", "z_l2"]].rename(columns={"z_l2": "pertscan_z"}),
                    on="perturbation", validate="1:1")
             .merge(C[["perturbation", "n_pert_cells"]].rename(columns={"n_pert_cells": "n_cells"}),
                    on="perturbation", validate="1:1")
             .merge(E[["perturbation", "edist", "pvalue", "pvalue_adj"]].rename(
                    columns={"edist": "etest_edist", "pvalue": "etest_p",
                             "pvalue_adj": "etest_q_holm_sidak_stored"}),
                    on="perturbation", validate="1:1")
             .merge(EC[["perturbation", "n_cells"]].rename(columns={"n_cells": "n_cells_etest"}),
                    on="perturbation", validate="1:1"))
        check(f"Shi {ek}: PertScan and E-test cell counts agree", (d.n_cells
                == d.n_cells_etest).all(),
              int((d.n_cells != d.n_cells_etest).sum()))
        d.insert(0, "partition", re.sub(r"^\d+\s+", "", ct))
        d.insert(1, "partition_label", ct)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True).rename(columns={"perturbation": "arm"})
    d["nontargeting"] = d.arm.str.startswith("Safe_target_")
    d["nontargeting_type"] = np.where(d.nontargeting, "Safe_target (intergenic cut)", "")
    D = pd.read_csv(f"{LT}/shi/deg_counts.tsv", sep="\t")
    D = D.rename(columns={"cell_type": "partition_label", "perturbation": "arm"})
    d = d.merge(D[["partition_label", "arm", "n_deg_incl", "n_deg_excl", "n_deg_excl_rebh",
                   "target_in_family", "target_is_deg"]],
                on=["partition_label", "arm"], how="left", validate="1:1")
    check("Shi: every arm has a DEG count", d.n_deg_excl.notna().all(),
          int(d.n_deg_excl.isna().sum()))
    d = d.rename(columns={"n_deg_excl": "deg_n", "n_deg_incl": "deg_n_target_kept",
                          "n_deg_excl_rebh": "deg_n_rebh",
                          "target_is_deg": "deg_target_is_deg",
                          "target_in_family": "deg_target_tested"})
    d["deg_definition"] = "Wilcoxon BH q<.05 (archived q), own target removed"
    d["dataset"] = "Shi"
    d["retained_ge76"] = d.n_cells >= 76
    return add_pc_capture(add_corrections(d), I, "Shi")


# ----------------------------------------------------------------------------------------- Santinha
SANT_CT = ["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"]
VALIDATED = {"Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l"}


def load_santinha(I, LT):
    S = pd.read_csv(f"{LT}/santinha/stats/sam_fdr_df.tsv", sep="\t")
    C = pd.read_csv(f"{LT}/santinha/stats/cell_counts.tsv", sep="\t")
    C0 = C[C.perturbation == "control"].set_index("cell_type").n_pert_cells
    C = C[C.perturbation != "control"]
    rows = []
    for ct in SANT_CT:
        L = pd.read_csv(f"{LT}/santinha/significance/pval_df_{ct}.tsv", sep="\t")
        s = S[S.cell_type == ct]
        check(f"Santinha {ct}: label q == stats q",
              np.allclose(L.set_index("perturbation").qval_l2_sam.sort_index(),
                          s.set_index("perturbation").qval_l2_sam.sort_index(), atol=0, rtol=0))
        ex = {}
        for arm in ["allgenes", "hvg2000", "hvg2000_nopca"]:
            E = pd.read_csv(f"{I}/santinha/etest_reference/{ct}_{arm}/etest_results.tsv", sep="\t")
            E = E[E.perturbation != "control"]
            ex[arm] = E
        EC = pd.read_csv(f"{I}/santinha/etest_reference/{ct}_allgenes/cell_counts.tsv", sep="\t")
        check(f"Santinha {ct}: control cells PertScan == E-test",
              int(EC.loc[EC.perturbation == "control", "n_cells"].iloc[0]) == int(C0[ct]))
        EC = EC[EC.perturbation != "control"]
        c = C[C.cell_type == ct]
        check(f"Santinha {ct}: same 28 arms everywhere",
              set(L.perturbation) == set(ex["allgenes"].perturbation)
              == set(ex["hvg2000"].perturbation)
              == set(ex["hvg2000_nopca"].perturbation) == set(EC.perturbation)
              == set(c.perturbation) and len(L) == 28,
              f"{len(L)} {len(ex['allgenes'])} {len(EC)} {len(c)}")
        d = (L[["perturbation", "qval_l2_sam"]].rename(columns={"qval_l2_sam": "pertscan_q"})
             .merge(s[["perturbation", "z_l2"]].rename(columns={"z_l2": "pertscan_z"}),
                    on="perturbation", validate="1:1")
             .merge(c[["perturbation", "n_pert_cells"]].rename(columns={"n_pert_cells": "n_cells"}),
                    on="perturbation", validate="1:1")
             .merge(ex["allgenes"][["perturbation", "edist", "pvalue", "pvalue_adj"]].rename(
                    columns={"edist": "etest_edist", "pvalue": "etest_p",
                             "pvalue_adj": "etest_q_holm_sidak_stored"}),
                    on="perturbation", validate="1:1")
             .merge(EC[["perturbation", "n_cells"]].rename(columns={"n_cells": "n_cells_etest"}),
                    on="perturbation", validate="1:1"))
        for arm, tag in [("hvg2000", "hvg2000pcs"), ("hvg2000_nopca", "hvg2000genes")]:
            e = ex[arm][["perturbation", "pvalue"]].rename(columns={"pvalue": f"etest_{tag}_p"})
            d = d.merge(e, on="perturbation", validate="1:1")
            d[f"etest_{tag}_q_bh"] = adj(d[f"etest_{tag}_p"], "fdr_bh")
            d[f"etest_{tag}_q_holm"] = adj(d[f"etest_{tag}_p"], "holm")
        check(f"Santinha {ct}: PertScan and E-test cell counts agree", (d.n_cells
                == d.n_cells_etest).all())
        d.insert(0, "partition", ct)
        d.insert(1, "partition_label", ct)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True).rename(columns={"perturbation": "arm"})
    d["nontargeting"] = False
    d["nontargeting_type"] = ""
    D = pd.read_csv(f"{LT}/santinha/deg_counts.tsv", sep="\t")
    D = D.rename(columns={"cell_type": "partition", "perturbation": "arm"})
    d = d.merge(D[["partition", "arm", "n_deg_incl", "n_deg_excl", "n_deg_excl_rebh",
                   "target_in_family", "target_is_deg"]],
                on=["partition", "arm"], how="left", validate="1:1")
    check("Santinha: every arm has a DEG count", d.n_deg_excl.notna().all())
    d = d.rename(columns={"n_deg_excl": "deg_n", "n_deg_incl": "deg_n_target_kept",
                          "n_deg_excl_rebh": "deg_n_rebh",
                          "target_is_deg": "deg_target_is_deg",
                          "target_in_family": "deg_target_tested"})
    d["deg_definition"] = "Wilcoxon BH q<.05 (archived q), own target removed"
    d["validated_arrayed"] = d.arm.isin(VALIDATED)
    # sensitivity: pertscan at the setting of the other datasets (gene-level s0 = 5th percentile,
    # own target excluded) on the same Santinha file
    SD = pd.read_csv(f"{I}/santinha/sensitivity_gene_s0_5/sam_fdr_df.tsv", sep="\t").rename(
        columns={"cell_types_broad": "partition", "perturbation": "arm",
                 "z_l2": "pertscan_z_sens_gene_s0_5",
                 "qval_l2_sam": "pertscan_q_sens_gene_s0_5"})
    d = d.merge(SD[["partition", "arm", "pertscan_z_sens_gene_s0_5", "pertscan_q_sens_gene_s0_5"]],
                on=["partition", "arm"],
                how="left", validate="1:1")
    check("Santinha: the sensitivity run covers all 84 arms",
          d.pertscan_q_sens_gene_s0_5.notna().all())
    d["pertscan_call_sens_gene_s0_5"] = d.pertscan_q_sens_gene_s0_5 < ALPHA
    d["dataset"] = "Santinha"
    d["retained_ge76"] = d.n_cells >= 76
    return add_corrections(d)


# ----------------------------------------------------------------------------------------- Frangieh
FR_CT = ["untreated", "IFNg", "coculture"]
TIL_SHEETS = {"day14_vs_day7": ("a", "untreated"), "IFNg_vs_control": ("c", "IFNg"),
              "TIL1to1_vs_control": ("e", "coculture"), "TIL1to1_vs_IFNg": ("g", "coculture"),
              "TIL2to1_vs_control": ("i", "coculture"), "TIL2to1_vs_IFNg": ("k", "coculture"),
              "TIL4to1_vs_control": ("m", "coculture"), "TIL4to1_vs_IFNg": ("o", "coculture")}


def load_frangieh_supplement(I):
    x = pd.ExcelFile(f"{I}/frangieh/external/frangieh_supplement.xlsx")
    out = {}
    for ep, (letter, part) in TIL_SHEETS.items():
        t = pd.read_excel(x, sheet_name="Supplementary Table 2" + letter,
                          header=3).dropna(subset=["id"])
        assert not t.id.duplicated().any()
        t = t.rename(columns={"id": "arm"})
        for c in ["neg|fdr", "neg|lfc", "pos|fdr", "pos|lfc", "neg|p-value", "pos|p-value"]:
            t[c] = pd.to_numeric(t[c], errors="raise")
        out[ep] = (t[["arm", "neg|fdr", "neg|lfc", "pos|fdr", "pos|lfc"]].copy(), part)
    return out


def load_frangieh(I, LT):
    S = pd.read_csv(f"{LT}/frangieh/stats/sam_fdr_df.tsv", sep="\t")
    C = pd.read_csv(f"{LT}/frangieh/stats/cell_counts.tsv", sep="\t")
    rows = []
    for ct in FR_CT:
        L = pd.read_csv(f"{LT}/frangieh/significance/pval_df_{ct}.tsv", sep="\t")
        s = S[S.cell_type == ct]
        c = C[C.cell_type == ct]
        E = pd.read_csv(f"{I}/frangieh/etest_reference/{ct}/etest_results.tsv", sep="\t")
        EC = pd.concat([pd.read_csv(f, sep="\t")
                        for f in sorted(glob.glob(
                                f"{I}/frangieh/etest_reference/{ct}/chunk*/cell_counts.tsv"))])
        EC = EC[EC.perturbation != "control"].drop_duplicates()
        check(f"Frangieh {ct}: label q == stats q",
              np.allclose(L.set_index("perturbation").qval_l2_sam.sort_index(),
                          s.set_index("perturbation").qval_l2_sam.sort_index(), atol=0, rtol=0))
        check(f"Frangieh {ct}: same arms everywhere",
              set(L.perturbation) == set(E.perturbation) == set(EC.perturbation)
              == set(c.perturbation),
              f"{len(L)} {len(E)} {len(EC)} {len(c)}")
        d = (L[["perturbation", "qval_l2_sam"]].rename(columns={"qval_l2_sam": "pertscan_q"})
             .merge(s[["perturbation", "z_l2"]].rename(columns={"z_l2": "pertscan_z"}),
                    on="perturbation", validate="1:1")
             .merge(c[["perturbation", "n_pert_cells"]].rename(columns={"n_pert_cells": "n_cells"}),
                    on="perturbation", validate="1:1")
             .merge(E[["perturbation", "edist", "pvalue", "pvalue_adj"]].rename(
                    columns={"edist": "etest_edist", "pvalue": "etest_p",
                             "pvalue_adj": "etest_q_holm_sidak_stored"}),
                    on="perturbation", validate="1:1")
             .merge(EC[["perturbation", "n_cells"]].rename(columns={"n_cells": "n_cells_etest"}),
                    on="perturbation", validate="1:1"))
        check(f"Frangieh {ct}: PertScan and E-test cell counts agree", (d.n_cells
                == d.n_cells_etest).all())
        d.insert(0, "partition", ct)
        d.insert(1, "partition_label", ct)
        rows.append(d)
    d = pd.concat(rows, ignore_index=True).rename(columns={"perturbation": "arm"})
    d["nontargeting"] = d.arm.str.startswith("ONE_NON-GENE_SITE")
    d["nontargeting_type"] = np.where(d.nontargeting, "intergenic single-site guide", "")
    D = pd.read_csv(f"{LT}/frangieh/deg_counts.tsv", sep="\t")
    D = D.rename(columns={"cell_type": "partition", "perturbation": "arm"})
    d = d.merge(D[["partition", "arm", "n_deg_incl", "n_deg_excl", "n_deg_excl_rebh",
                   "target_in_family", "target_is_deg"]],
                on=["partition", "arm"], how="left", validate="1:1")
    check("Frangieh: every tested arm has a DEG count", d.n_deg_excl.notna().all(),
          int(d.n_deg_excl.isna().sum()))
    d = d.rename(columns={"n_deg_excl": "deg_n", "n_deg_incl": "deg_n_target_kept",
                          "n_deg_excl_rebh": "deg_n_rebh",
                          "target_is_deg": "deg_target_is_deg",
                          "target_in_family": "deg_target_tested"})
    d["deg_definition"] = "Wilcoxon BH q<.05 (archived q), own target removed"
    d["dataset"] = "Frangieh"
    d["retained_ge76"] = d.n_cells >= 76
    # external, gene-level (MAGeCK, Frangieh Suppl. Table 2): fitness and TIL killing; protein (a
    # per-arm score of the same cells)
    sup = load_frangieh_supplement(I)
    for ep, (t, part) in sup.items():
        t = t.rename(columns={k: f"{ep}_{k.replace('|', '_')}" for k in t.columns if k != "arm"})
        d = d.merge(t, on="arm", how="left", validate="m:1")
        d[f"{ep}_matched_partition"] = part
    d["day14_depleted"] = pd.array(np.where(d["day14_vs_day7_neg_fdr"].isna(), None,
                                            d["day14_vs_day7_neg_fdr"] < 0.05), dtype="boolean")
    P = pd.read_csv(f"{I}/frangieh/external_protein/protein_matched.tsv", sep="\t")
    P = P.rename(columns={"partition": "partition", "perturbation": "arm"})[["partition", "arm",
            "debiased_ms", "disjoint_reference_ms"]]
    P = P.rename(columns={"debiased_ms": "protein_debiased_ms",
                          "disjoint_reference_ms": "protein_disjoint_ref_ms"})
    d = d.merge(P, on=["partition", "arm"], how="left", validate="1:1")
    return add_pc_capture(add_corrections(d), I, "Frangieh")


# --------------------------------------------------------------------------------------------- K562
def load_k562(I, LT):
    L = pd.read_csv(f"{LT}/replogle_essential/significance/pval_df_K562.tsv", sep="\t")
    S = pd.read_csv(f"{LT}/replogle_essential/stats/sam_fdr_df.tsv", sep="\t")
    C = pd.read_csv(f"{LT}/replogle_essential/stats/cell_counts.tsv", sep="\t")
    E = pd.read_csv(f"{I}/k562/etest/k562_etest_all_arms_with_holm.tsv", sep="\t")
    check("K562: label q == stats q",
          np.allclose(L.set_index("perturbation").qval_l2_sam.sort_index(),
                      S.set_index("perturbation").qval_l2_sam.sort_index(), atol=0, rtol=0))
    check("K562: same 1,957 arms everywhere",
          set(L.perturbation) == set(S.perturbation) == set(C.perturbation)
          == set(E.perturbation) and len(L) == 1957, f"{len(L)} {len(S)} {len(C)} {len(E)}")
    check("K562: E-test p floored at 1e-5 like scperturb (no zeros)", (E.pvalue > 0).all()
          and np.isclose(E.pvalue.min(), 1e-5),
          E.pvalue.min())
    d = (L[["perturbation", "qval_l2_sam"]].rename(columns={"qval_l2_sam": "pertscan_q"})
         .merge(S[["perturbation", "z_l2"]].rename(columns={"z_l2": "pertscan_z"}),
                on="perturbation", validate="1:1")
         .merge(C[["perturbation", "n_pert_cells"]].rename(columns={"n_pert_cells": "n_cells"}),
                on="perturbation", validate="1:1")
         .merge(E[["perturbation", "edist", "pvalue", "n", "pvalue_adj_global_holm",
                   "pvalue_adj_global_holm_sidak"]].rename(
                columns={"edist": "etest_edist", "pvalue": "etest_p", "n": "n_cells_etest",
                         "pvalue_adj_global_holm": "etest_q_holm_stored",
                         "pvalue_adj_global_holm_sidak": "etest_q_holm_sidak_stored"}),
                on="perturbation", validate="1:1"))
    check("K562: PertScan and E-test cell counts agree", (d.n_cells == d.n_cells_etest).all())
    d.insert(0, "partition", "K562")
    d.insert(1, "partition_label", "K562 (Replogle essential)")
    d = d.rename(columns={"perturbation": "arm"})
    d["nontargeting"] = d.arm.str.startswith("NTCelem_")
    d["nontargeting_type"] = np.where(d.nontargeting,
                                      "non-targeting element (one NTC element per arm)", "")
    ex = pd.read_csv(f"{LT}/replogle_essential/replogle_essential_excluded_genes.tsv", sep="\t")
    d["pertscan_excluded_neighbour_rows"] = d.arm.map(ex.groupby("perturbation").gene.apply(
            lambda s: ";".join(map(str, s)))).fillna("")
    D = pd.read_csv(f"{LT}/replogle_essential/deg_counts.tsv", sep="\t")
    D = D[D.tested_arm].rename(columns={"perturbation": "arm"})
    d = d.merge(D[["arm", "n_deg_all", "n_deg_ex_target", "n_deg_ex_tn", "target_in_table",
                   "target_is_deg", "n_excl_deg"]],
                on="arm", how="left", validate="1:1")
    check("K562: every arm has a DEG count", d.n_deg_ex_tn.notna().all())
    d = d.rename(columns={"n_deg_ex_tn": "deg_n", "n_deg_all": "deg_n_target_kept",
                          "n_deg_ex_target": "deg_n_target_only_removed",
                          "target_is_deg": "deg_target_is_deg",
                          "target_in_table": "deg_target_tested",
                          "n_excl_deg": "deg_n_neighbour_rows_that_were_degs"})
    d["deg_definition"] = ("Wilcoxon BH q<.05 (archived q), own target + the arm's PertScan "
                           "exclusion rows (CRISPRi neighbours) removed")
    G = pd.read_csv(f"{I}/k562/growth/k562_growth_matched.tsv", sep="\t", low_memory=False)
    G = G.rename(columns={"perturbation": "arm"})
    g_mean = G[["dual_rep1_gamma", "dual_rep2_gamma"]].mean(axis=1, skipna=False)
    check("K562 growth: growth_gamma_mean == mean(dual_rep1, dual_rep2) where finite",
          np.allclose(g_mean[G.growth_gamma_mean.notna()], G.growth_gamma_mean.dropna(),
                      atol=1e-12))
    check("K562 growth: 884 arms with finite gamma", int(G.growth_gamma_mean.notna().sum()) == 884,
          int(G.growth_gamma_mean.notna().sum()))
    d = d.merge(G[["arm", "growth_gamma_mean", "growth_defect", "dual_rep1_gamma",
                   "dual_rep2_gamma", "match_status"]].rename(
                columns={"growth_gamma_mean": "growth_gamma_mean_elife",
                         "growth_defect": "growth_defect_elife",
                         "dual_rep1_gamma": "growth_gamma_rep1_elife",
                         "dual_rep2_gamma": "growth_gamma_rep2_elife",
                         "match_status": "growth_match_status"}), on="arm", how="left",
                         validate="1:1")
    # strong = gamma < -0.2 (the 'strong essential' cut of Replogle 2022)
    fin = d.growth_gamma_mean_elife.notna()
    d["growth_strong_defect_gamma_lt_m0.2"] = np.where(fin, d.growth_gamma_mean_elife < -0.2,
                                                       np.nan)
    cut = np.quantile(d.loc[fin, "growth_defect_elife"], 2 / 3)
    d["growth_top_tercile_defect"] = np.where(fin, d.growth_defect_elife >= cut, np.nan)
    d.attrs["growth_tercile_cut_defect"] = float(cut)
    d["dataset"] = "K562"
    d["retained_ge76"] = d.n_cells >= 76
    d = add_corrections(d)
    check("K562: Holm recomputed == the stored global Holm", np.allclose(d.etest_q_holm,
            d.etest_q_holm_stored, atol=1e-12))
    return add_pc_capture(d, I, "K562")


# --------------------------------------------------------------------------------------- PC capture
PC_GROUP = {"both": "both", "pertscan_only": "PertScan-only", "etest_only": "E-test-only",
            "neither": "neither"}


def add_pc_capture(d, I, ds):
    """Join the per-pair PC-capture outputs of analyses/pc_capture/pc_capture.py: share of the arm's
    mean shift inside the E-test's 50 PCs ('captured'), an arm-size-matched control-noise reference
    ('noise_captured') and their difference ('excess'). Santinha: not run."""
    pat = {"Shi": "shi/pc_capture/shi_*_pairs.tsv",
           "Frangieh": "frangieh/pc_capture/frangieh_*_pairs.tsv",
           "K562": "k562/pc_capture/k562_pairs.tsv"}[ds]
    P = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{I}/{pat}"))],
                  ignore_index=True)
    key = "partition_label" if ds == "Shi" else "partition"
    P = P.rename(columns={"cell_type": key, "perturbation": "arm", "captured": "pc_capture_share",
                          "noise_captured": "pc_capture_noise_share", "excess": "pc_capture_excess",
                          "shift_norm": "pc_capture_shift_norm",
                          "group": "pc_capture_group_in_source"})
    cols = [key, "arm", "pc_capture_share", "pc_capture_noise_share", "pc_capture_excess",
            "pc_capture_shift_norm",
            "pc_capture_group_in_source"]
    d = d.merge(P[cols], on=[key, "arm"], how="left", validate="1:1")
    check(f"{ds}: every arm has a PC-capture value", d.pc_capture_share.notna().all(),
          int(d.pc_capture_share.isna().sum()))
    check(f"{ds}: PC-capture source group == this package's BH category",
          (d.pc_capture_group_in_source.map(PC_GROUP) == d.category).all(),
          int((d.pc_capture_group_in_source.map(PC_GROUP) != d.category).sum()))
    return d


# ------------------------------------------------------------------------------------------- panels
def per_scope(d):
    """Yield (partition_scope, frame): 'all' + each partition."""
    yield "all", d
    if d.partition.nunique() > 1:
        for p, g in d.groupby("partition", sort=False):
            yield p, g


def panel_a(M):
    rows = []
    for ds, d in M.items():
        for scope, g in per_scope(d):
            n, nn = len(g), int(g.nontargeting.sum())
            for test, thr, col in [("PertScan", "SAM q<.05", "pertscan_call"), ("E-test",
                    "BH q<.05", "etest_call_bh"),
                                   ("E-test", "Holm q<.05", "etest_call_holm")]:
                k = int(g[col].sum())
                rows.append(dict(dataset=ds, partition=scope, test=test, threshold=thr,
                                 primary=thr != "Holm q<.05",
                                 n_arms=n, n_nontargeting=nn, n_gene_arms=n - nn, n_calls=k,
                                 pct_arms_called=100 * k / n,
                                 n_calls_gene_arms=int(g.loc[~g.nontargeting, col].sum()),
                                 n_calls_nontargeting=int(g.loc[g.nontargeting, col].sum())))
    return pd.DataFrame(rows)


def panel_b(M):
    rows = []
    for ds, d in M.items():
        for scope, g in per_scope(d):
            for corr, col in [("BH", "category"), ("Holm", "category_holm")]:
                cnt = g[col].value_counts()
                union = int(cnt.get("both", 0) + cnt.get("PertScan-only", 0)
                            + cnt.get("E-test-only", 0))
                nested = cnt.get("E-test-only", 0) == 0
                for c in CATS:
                    k = int(cnt.get(c, 0))
                    rows.append(dict(dataset=ds, partition=scope, etest_correction=corr,
                                     primary=corr == "BH", category=c,
                                     n_arms_in_category=k, n_union_called=union, n_arms=len(g),
                                     frac_of_union=(k / union if (union and c != "neither")
                                                    else np.nan),
                                     frac_of_arms=k / len(g), etest_nested_in_pertscan=bool(nested),
                                     jaccard=(cnt.get("both", 0) / union if union else np.nan)))
    return pd.DataFrame(rows)


def deg_summary(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(n=0, median=np.nan, q25=np.nan, q75=np.nan, mean=np.nan, n_ge1_deg=0,
                    frac_ge1_deg=np.nan)
    return dict(n=len(x), median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                q75=float(np.quantile(x, .75)),
                mean=float(x.mean()), n_ge1_deg=int((x >= 1).sum()),
                frac_ge1_deg=float((x >= 1).mean()))


def panel_c(M):
    rows = []
    for ds, d in M.items():
        defs = [("primary: own target removed" + (" + 319 neighbour rows" if ds == "K562" else ""),
                 "deg_n"),
                ("sensitivity: target kept (all genes)", "deg_n_target_kept"),
                ("sensitivity: BH re-run without target" if ds != "K562"
                 else "sensitivity: own target only removed",
                 "deg_n_rebh" if ds != "K562" else "deg_n_target_only_removed")]
        for scope, g in per_scope(d):
            for arm_scope, gg in [("all_arms", g), ("gene_arms", g[~g.nontargeting])]:
                for dname, col in defs:
                    for c in CATS:
                        r = deg_summary(gg.loc[gg.category == c, col])
                        rows.append(dict(dataset=ds, partition=scope, arm_scope=arm_scope,
                                         deg_definition=dname,
                                         primary=dname.startswith("primary"), category=c, **r))
    return pd.DataFrame(rows)


def recall_block(ds, endpoint, universe_name, u, pos_col, rng, extra=None):
    """Recall / precision / AP for both tests on universe u (rows = arms), positives u[pos_col]."""
    y = u[pos_col].astype(bool).values
    out = []
    tests = [("PertScan", "SAM q<.05", "pertscan_call", "pertscan_z"), ("E-test", "BH q<.05",
            "etest_call_bh", "etest_edist"),
             ("E-test", "Holm q<.05", "etest_call_holm", "etest_edist")]
    # paired stratified bootstrap for AP and recall differences (PertScan - E-test BH)
    zs, es = u.pertscan_z.values, u.etest_edist.values
    cp, ce = u.pertscan_call.values, u.etest_call_bh.values
    bs = []
    for _ in range(B_BOOT):
        i = strat_boot_idx(y, rng)
        yy = y[i]
        a1, a2 = ap(yy, zs[i]), ap(yy, es[i])
        r1, r2 = cp[i][yy].mean(), ce[i][yy].mean()
        bs.append((a1, a2, a1 - a2, r1, r2, r1 - r2))
    bs = np.array(bs)
    ci = lambda j: (float(np.nanquantile(bs[:, j], .025)), float(np.nanquantile(bs[:, j], .975)))
    for test, thr, ccol, scol in tests:
        k = int((u[ccol].values & y).sum())
        npos = int(y.sum())
        ncall = int(u[ccol].sum())
        lo, hi = cp_ci(k, npos)
        apv = ap(y, u[scol].values)
        j = 0 if test == "PertScan" else 1
        row = dict(dataset=ds, endpoint=endpoint, universe=universe_name, test=test, threshold=thr,
                   primary=thr != "Holm q<.05", n_universe=len(u), n_positive=npos,
                   prevalence=npos / len(u),
                   n_called=ncall, n_called_positive=k, recall=k / npos if npos else np.nan,
                   recall_ci95_low=lo, recall_ci95_high=hi,
                   precision=k / ncall if ncall else np.nan,
                   ranking_statistic=scol.replace("pertscan_z",
                                                  "PertScan z (z_l2)").replace("etest_edist",
                                                          "E-distance"),
                   ranking_AP=apv, ranking_AP_chance=npos / len(u),
                   ranking_AP_boot_ci95_low=ci(j)[0] if thr != "Holm q<.05" else np.nan,
                   ranking_AP_boot_ci95_high=ci(j)[1] if thr != "Holm q<.05" else np.nan,
                   ranking_AUROC=auroc(y, u[scol].values),
                   ranking_AP_alt_statistic=("-log10 E-test p (floored at 1/runs)" if test
                                             == "E-test" else ""),
                   ranking_AP_alt=(ap(y, -np.log10(u.etest_p.values)) if test == "E-test"
                                   else np.nan),
                   positives_called=";".join(sorted((u.partition + "|" + u.arm)[u[ccol].values
                           & y])))
        if extra:
            row.update(extra)
        out.append(row)
    diff = dict(dataset=ds, endpoint=endpoint, universe=universe_name,
                test="PertScan minus E-test (BH)", threshold="difference",
                primary=True, n_universe=len(u), n_positive=int(y.sum()), prevalence=y.mean(),
                recall=out[0]["recall"] - out[1]["recall"], recall_ci95_low=ci(5)[0],
                recall_ci95_high=ci(5)[1],
                ranking_statistic="z_l2 vs E-distance", ranking_AP=out[0]["ranking_AP"]
                - out[1]["ranking_AP"],
                ranking_AP_boot_ci95_low=ci(2)[0], ranking_AP_boot_ci95_high=ci(2)[1])
    if extra:
        diff.update(extra)
    out.append(diff)
    # reference: arm size alone (fitness defects shrink arms), ranked fewest cells first
    refr = dict(dataset=ds, endpoint=endpoint, universe=universe_name,
                test="reference: fewer cells ranked first (-n_cells)",
                threshold="none", primary=False, n_universe=len(u), n_positive=int(y.sum()),
                prevalence=y.mean(),
                ranking_statistic="-n_cells", ranking_AP=ap(y, -u.n_cells.values),
                ranking_AP_chance=y.mean(),
                ranking_AUROC=auroc(y, -u.n_cells.values))
    if extra:
        refr.update(extra)
    out.append(refr)
    return out


def panel_d_recall(M, rng):
    rows = []
    # Santinha arrayed validation (84 pairs, 12 positives)
    s = M["Santinha"]
    rows += recall_block("Santinha", "arrayed validation (Dgcr8/Dgcr14/Ufd1l/Gnb1l x 3 cell types)",
                         "all 84 pairs", s, "validated_arrayed", rng)
    y = s.validated_arrayed.values
    k = int((s.pertscan_call_sens_gene_s0_5.values & y).sum())
    rows.append(dict(dataset="Santinha",
                     endpoint="arrayed validation (Dgcr8/Dgcr14/Ufd1l/Gnb1l x 3 cell types)",
                     universe="all 84 pairs",
                     test="PertScan, sensitivity: gene-level s0 = 5th pct (shared recipe; dgcr8 "
                          "run D)",
                     threshold="SAM q<.05", primary=False, n_universe=len(s),
                     n_positive=int(y.sum()), prevalence=y.mean(),
                     n_called=int(s.pertscan_call_sens_gene_s0_5.sum()), n_called_positive=k,
                     recall=k / y.sum(),
                     recall_ci95_low=cp_ci(k, int(y.sum()))[0], recall_ci95_high=cp_ci(k,
                             int(y.sum()))[1],
                     precision=k / max(1, int(s.pertscan_call_sens_gene_s0_5.sum())),
                     ranking_statistic="PertScan z (z_l2), run D",
                     ranking_AP=ap(y, s.pertscan_z_sens_gene_s0_5.values),
                     ranking_AP_chance=y.mean(),
                     ranking_AUROC=auroc(y, s.pertscan_z_sens_gene_s0_5.values),
                     positives_called=";".join(sorted(
                         (s.partition + "|" + s.arm)[s.pertscan_call_sens_gene_s0_5.values & y]))))
    # Frangieh day-14 fitness, untreated
    f = M["Frangieh"]
    fu = f[(f.partition == "untreated") & ~f.nontargeting & f.day14_vs_day7_neg_fdr.notna()].copy()
    fu["pos"] = fu.day14_vs_day7_neg_fdr < 0.05
    rows += recall_block("Frangieh",
                         "day-14 vs day-7 fitness, depleted (MAGeCK neg|fdr<.05), untreated arms",
                         "all tested untreated gene arms in Suppl. Table 2a", fu, "pos", rng)
    fr = fu[fu.retained_ge76]
    rows += recall_block("Frangieh",
                         "day-14 vs day-7 fitness, depleted (MAGeCK neg|fdr<.05), untreated arms",
                         "retained (>=76 cells) untreated gene arms", fr, "pos", rng)
    # K562 growth: strong defect (primary) and top tercile of growth defect (sensitivity)
    k = M["K562"]
    kg = k[k.growth_gamma_mean_elife.notna()].copy()
    for rule, col in [("strong growth defect: gamma < -0.2 (pre-declared primary)",
                       "growth_strong_defect_gamma_lt_m0.2"),
                      ("top tercile of growth defect (pre-declared sensitivity)",
                       "growth_top_tercile_defect")]:
        kg["pos"] = kg[col].astype(bool)
        rows += recall_block("K562", f"eLife 81856 day 8-20 growth; {rule}",
                             "all tested arms with a matched gamma", kg, "pos", rng)
        kr = kg[kg.retained_ge76]
        rows += recall_block("K562", f"eLife 81856 day 8-20 growth; {rule}",
                             "retained (>=76 cells) arms with a matched gamma", kr, "pos", rng)
    return pd.DataFrame(rows)


NULL_TESTS = [("PertScan", "SAM q<.05", "pertscan_call"), ("E-test", "BH q<.05", "etest_call_bh"),
              ("E-test", "Holm q<.05", "etest_call_holm")]
# Expected calls of non-targeting elements tested as perturbations: the call threshold t of such an
# element with a uniform p depends on the correction. R1 is the BH step-up threshold at rank R; it
# holds for BH and is applied to SAM q. It does not hold for Holm (step-down, family-wise): with R
# Holm calls among m perturbations a non-targeting element is called only if p <= about
# 0.05 / (m - R + 1) (rule H1).
NULL_RULE_TEXT = {
    "SAM q<.05": "R1 (pre-declared; SAM q treated like BH): sum over partitions p of 0.05 * R_p / "
                 "m_p * n_null,p "
                 "(R_p calls of that test, m_p perturbations, n_null,p non-targeting elements "
                 "tested as perturbations in partition p)",
    "BH q<.05": "R1 (pre-declared; BH step-up threshold at rank R_p): sum over partitions p of "
                "0.05 * R_p / m_p * n_null,p "
                "(R_p calls of that test, m_p perturbations, n_null,p non-targeting elements "
                "tested as perturbations in partition p)",
    "Holm q<.05": "H1 (Holm step-down threshold at rank R_p; replaces R1, which holds only for "
                  "BH): sum over partitions p of 0.05 / (m_p - R_p + 1) * n_null,p (R_p Holm "
                  "calls, m_p perturbations, n_null,p non-targeting elements tested as "
                  "perturbations in p)",
}


def null_call_threshold(thr, R, m):
    """Call threshold t of a non-targeting element with a uniform p, given R calls among the m
    perturbations of one family.
    R1 (BH, and SAM q treated like BH): the step-up threshold at rank R, 0.05 * R / m.
    H1 (Holm): the step-down threshold at rank R, 0.05 / (m - R + 1)."""
    if thr == "Holm q<.05":
        return ALPHA / (m - R + 1)
    return ALPHA * R / m


def panel_d_null(M):
    rows = []
    for ds, d in M.items():
        if ds == "Santinha":
            nv = d[~d.validated_arrayed]
            for test, thr, col in NULL_TESTS:
                k = int(nv[col].sum())
                lo, hi = cp_ci(k, len(nv))
                rows.append(dict(dataset=ds, partition="all",
                                 arm_set="72 non-validated pairs (not true nulls)", test=test,
                                 threshold=thr, primary=thr != "Holm q<.05", n_nontargeting=len(nv),
                                 n_called=k,
                                 rate=k / len(nv), rate_ci95_low=lo, rate_ci95_high=hi,
                                 calls_R=np.nan, arms_m=np.nan,
                                 null_call_threshold_t=np.nan, expected_null_calls_pooled=np.nan,
                                 expected_null_calls_per_partition=np.nan,
                                 expected_rule="not applicable (no non-targeting elements "
                                               "tested as perturbations)"))
            continue
        for test, thr, col in NULL_TESTS:
            exp_parts = []
            for scope, g in per_scope(d):
                nul = g[g.nontargeting]
                if len(nul) == 0 and scope != "all":
                    continue
                k = int(nul[col].sum())
                R, m = int(g[col].sum()), len(g)
                t = null_call_threshold(thr, R, m)
                e_pooled = t * len(nul)
                if scope != "all":
                    exp_parts.append(e_pooled)
                rows.append(dict(dataset=ds, partition=scope, arm_set=d.loc[d.nontargeting,
                        "nontargeting_type"].iloc[0], test=test,
                                 threshold=thr, primary=thr != "Holm q<.05",
                                 n_nontargeting=len(nul),
                                 n_called=k,
                                 rate=k / len(nul) if len(nul) else np.nan,
                                 rate_ci95_low=cp_ci(k, len(nul))[0], rate_ci95_high=cp_ci(k,
                                         len(nul))[1],
                                 calls_R=R, arms_m=m, null_call_threshold_t=t,
                                 expected_null_calls_pooled=e_pooled,
                                 expected_rule=NULL_RULE_TEXT[thr]))
            # per-partition sum for the 'all' row
            allrow = [r for r in rows if r["dataset"] == ds and r["test"] == test
                      and r["threshold"] == thr and r["partition"] == "all"][-1]
            allrow["expected_null_calls_per_partition"] = (
                float(np.sum(exp_parts)) if exp_parts else allrow["expected_null_calls_pooled"])
            for r in rows:
                if (r["dataset"] == ds and r["test"] == test and r["threshold"] == thr
                        and r["partition"] != "all"):
                    r["expected_null_calls_per_partition"] = r["expected_null_calls_pooled"]
    out = pd.DataFrame(rows)
    e = out.expected_null_calls_per_partition
    out["obs_over_expected"] = out.n_called / e
    out["poisson_p_ge_obs_calibration_check"] = [
        float(stats.poisson.sf(k - 1, mu)) if (np.isfinite(mu) and mu > 0) else np.nan for k,
        mu in zip(out.n_called, e)]
    cols = ["dataset", "partition", "arm_set", "test", "threshold", "primary", "n_nontargeting",
            "n_called", "rate",
            "rate_ci95_low", "rate_ci95_high", "calls_R", "arms_m", "null_call_threshold_t",
            "expected_null_calls_pooled",
            "expected_null_calls_per_partition", "obs_over_expected", "expected_rule",
            "poisson_p_ge_obs_calibration_check"]
    return out[cols]


# meta.json / the upstream runs column
ETEST_RUNS = {"Shi": 100000, "Santinha": 10000, "Frangieh": 100000, "K562": 100000}


def _called(p, i, method):
    return multipletests(p, method=method)[1][i] < ALPHA


def loo_threshold_continuous(p, i, method):
    """Exact call threshold of arm i given the other arms' observed p (leave-one-out), continuous p.
    BH: 0.05 * R0 / m, R0 = calls with p_i set to 0 (the standard BH lemma: arm i is called iff
    p_i <= 0.05 R0 / m).
    Holm: 0.05 / (m - K), K = other arms called with p_i set to 1 (arm i placed last in the
    step-down order)."""
    p = np.array(p, float)
    m = len(p)
    if method == "fdr_bh":
        p[i] = 0.0
        return ALPHA * int((multipletests(p, method=method)[1] < ALPHA).sum()) / m
    p[i] = 1.0
    return ALPHA / (m - int((multipletests(p, method=method)[1] < ALPHA).sum()))


def loo_cstar(p, i, method, runs):
    """Largest permutation count c (p_i = c / runs) at which arm i is still called with the rule of
    these tables (q < .05), all other p fixed; 0 if not even p_i = 1 / runs is called. Calls are
    monotone in p_i."""
    p = np.array(p, float)
    p[i] = 1.0 / runs
    if not _called(p, i, method):
        return 0
    p[i] = 1.0
    if _called(p, i, method):
        return runs
    lo, hi = 1, runs
    while hi - lo > 1:
        mid = (lo + hi) // 2
        p[i] = mid / runs
        if _called(p, i, method):
            lo = mid
        else:
            hi = mid
    return lo


def d2_loo_check(M, D2):
    """Check of the E-test expectations in panel_d2 against the exact leave-one-out (LOO) call
    probability of each non-targeting element, holding every other perturbation's observed p fixed,
    within its partition (the family of the correction):
    - continuous uniform p: sum_i t_i with t_i = loo_threshold_continuous;
    - scPerturb permutation grid: p = max(c, 1) / runs with c ~ Uniform{0..runs} under the null
      (scperturb etest: n_failures = clip(#perm >= obs, 1, inf); pvalue = n_failures / runs), so
      P(called) = (c* + 1) / (runs + 1).
    Also records the R1 formula 0.05 * R / m applied to every row, for comparison."""
    rows, same_calls = [], []
    for ds in ["Shi", "Frangieh", "K562"]:
        d = M[ds]
        runs = ETEST_RUNS[ds]
        for thr, method, col in [("BH q<.05", "fdr_bh", "etest_call_bh"), ("Holm q<.05", "holm",
                "etest_call_holm")]:
            part_rows = []
            for part, g in d.groupby("partition", sort=False):
                p = g.etest_p.to_numpy(float)
                m, R = len(p), int(g[col].sum())
                same_calls.append(bool(((multipletests(p, method=method)[1] < ALPHA)
                                        == g[col].to_numpy(bool)).all()))
                idx = np.flatnonzero(g.nontargeting.to_numpy(bool))
                tc = np.array([loo_threshold_continuous(p, i, method) for i in idx])
                cs = np.array([loo_cstar(p, i, method, runs) for i in idx])
                pg = np.where(cs >= 1, (cs + 1) / (runs + 1), 0.0)
                grid_ok = bool(np.all(cs / runs <= tc + 1e-12) and np.all(tc < (cs + 1) / runs
                        + 1e-12))
                t = null_call_threshold(thr, R, m)
                part_rows.append(dict(dataset=ds, partition=part, test="E-test", threshold=thr,
                                      rule="H1" if thr == "Holm q<.05" else "R1", arms_m=m,
                                      calls_R=R, n_nontargeting=len(idx),
                                      n_nontargeting_called=int(g.loc[g.nontargeting, col].sum()),
                                      permutation_runs=runs,
                                      rule_threshold_t=t, expected_rule=t * len(idx),
                                      loo_threshold_continuous_min=float(tc.min()),
                                      loo_threshold_continuous_max=float(tc.max()),
                                      expected_loo_continuous=float(tc.sum()),
                                      loo_cstar_min=int(cs.min()), loo_cstar_max=int(cs.max()),
                                      expected_loo_perm_grid=float(pg.sum()),
                                      cstar_brackets_continuous_threshold=grid_ok,
                                      superseded_first_build_R1_formula=ALPHA * R / m * len(idx)))
            P = pd.DataFrame(part_rows)
            rows += part_rows
            if len(P) > 1:
                s = dict(dataset=ds, partition="all (sum over partitions)", test="E-test",
                         threshold=thr, rule=P.rule.iloc[0],
                         arms_m=int(P.arms_m.sum()), calls_R=int(P.calls_R.sum()),
                         n_nontargeting=int(P.n_nontargeting.sum()),
                         n_nontargeting_called=int(P.n_nontargeting_called.sum()),
                         permutation_runs=runs)
                for c in ["expected_rule", "expected_loo_continuous", "expected_loo_perm_grid",
                          "superseded_first_build_R1_formula"]:
                    s[c] = float(P[c].sum())
                s["cstar_brackets_continuous_threshold"] = bool(
                        P.cstar_brackets_continuous_threshold.all())
                rows.append(s)
    check("panel_d2 LOO: per-partition BH / Holm recomputed from etest_p == the master calls "
          "(all 7 partitions x 2)",
          all(same_calls) and len(same_calls) == 14, f"{sum(same_calls)}/{len(same_calls)}")
    L = pd.DataFrame(rows)
    L["loo_cstar_min"] = L.loo_cstar_min.astype("Int64")
    L["loo_cstar_max"] = L.loo_cstar_max.astype("Int64")
    L["ratio_rule_over_loo_continuous"] = L.expected_rule / L.expected_loo_continuous
    # checks: (1) panel_d2 carries exactly these rule values; (2) H1 is within 1% of the exact LOO
    # (continuous): the LOO threshold of an uncalled non-targeting element is 0.05 / (m - R), so the
    # ratio is (m - R) / (m - R + 1) > 0.99 here; (3) the brute-force grid search brackets the
    # closed-form LOO threshold for every non-targeting element.
    Dsel = D2[D2.test == "E-test"].copy()
    Dsel["key"] = (Dsel.dataset + "|"
                   + Dsel.partition.where(Dsel.partition != "all", "all (sum over partitions)")
                   + "|" + Dsel.threshold)
    L["key"] = L.dataset + "|" + L.partition + "|" + L.threshold
    for ds in ["K562"]:  # single partition: the 'all' row is the partition row
        sel = Dsel.dataset == ds
        Dsel.loc[sel, "key"] = Dsel.loc[sel, "dataset"] + "|K562|" + Dsel.loc[sel, "threshold"]
    x = L.merge(Dsel[["key", "expected_null_calls_per_partition"]], on="key", how="left",
                validate="1:1")
    check("panel_d2: E-test BH / Holm expected == R1 / H1 recomputed in the LOO check (every "
          "partition and the sums)",
          x.expected_null_calls_per_partition.notna().all()
          and np.allclose(x.expected_null_calls_per_partition, x.expected_rule, rtol=1e-12, atol=0),
          f"{int(x.expected_null_calls_per_partition.notna().sum())}/{len(x)} matched")
    h = L[L.threshold == "Holm q<.05"]
    check("panel_d2: Holm H1 within 1% of the exact leave-one-out expectation (continuous p), "
          "every partition and sum",
          bool(np.all(np.abs(h.ratio_rule_over_loo_continuous - 1) < 0.01)),
          f"ratio range {h.ratio_rule_over_loo_continuous.min():.5f}-"
          f"{h.ratio_rule_over_loo_continuous.max():.5f}")
    check("panel_d2 LOO: grid search c*/runs <= closed-form LOO threshold < (c*+1)/runs for "
          "every non-targeting element (BH and Holm)",
          bool(L.cstar_brackets_continuous_threshold.all()))
    return L.drop(columns="key")


def ed_tables(M, rng):
    eds = {}
    # p-floor / Holm resolution
    rows = []
    # meta.json / the upstream runs column
    RUNS = {"Shi": 100000, "Santinha": 10000, "Frangieh": 100000, "K562": 100000}
    for ds, d in M.items():
        for scope, g in per_scope(d):
            pmin = 1.0 / RUNS[ds]
            rows.append(dict(dataset=ds, partition=scope, n_arms=len(g),
                             etest_permutation_runs=RUNS[ds], etest_p_floor=pmin,
                             min_observed_p=float(g.etest_p.min()),
                             n_arms_at_floor=int((g.etest_p <= pmin + 1e-15).sum()),
                             holm_calls=int(g.etest_call_holm.sum()),
                             bh_calls=int(g.etest_call_bh.sum()),
                             holm_sidak_calls=int((g.etest_q_holm_sidak < ALPHA).sum()),
                             largest_p_called_bh=float(g.loc[g.etest_call_bh, "etest_p"].max())
                             if g.etest_call_bh.any() else np.nan,
                             holm_calls_at_floor=int((g.etest_call_holm & (g.etest_p <= pmin
                                     + 1e-15)).sum())))
    eds["ed_etest_holm_pfloor"] = pd.DataFrame(rows)
    # Santinha E-test variants (HVG-2000 PCs; HVG-2000 gene space) - ED only
    s = M["Santinha"]
    rows = []
    for tag, label in [("", "50 PCs of all genes (convention)"), ("hvg2000pcs_",
            "50 PCs of 2,000 HVGs"),
                       ("hvg2000genes_", "2,000 HVGs, gene space, no PCA")]:
        qb = s[f"etest_{tag}q_bh"] if tag else s.etest_q_bh
        qh = s[f"etest_{tag}q_holm"] if tag else s.etest_q_holm
        for scope, g in per_scope(s):
            idx = g.index
            rows.append(dict(dataset="Santinha", partition=scope, etest_space=label,
                             bh_calls=int((qb[idx] < ALPHA).sum()),
                             holm_calls=int((qh[idx] < ALPHA).sum()),
                             bh_calls_validated=int(((qb[idx] < ALPHA)
                                                     & g.validated_arrayed).sum()),
                             holm_calls_validated=int(((qh[idx] < ALPHA)
                                                       & g.validated_arrayed).sum()),
                             bh_calls_nonvalidated=int(((qb[idx] < ALPHA)
                                                        & ~g.validated_arrayed).sum())))
    for tag, col, label in [("pertscan_published", "pertscan_call",
                             "PertScan, published labels (gene-level s0 off) = convention"),
                            ("pertscan_sens", "pertscan_call_sens_gene_s0_5",
                             "PertScan, gene-level s0 = 5th pct (shared recipe), run D")]:
        for scope, g in per_scope(s):
            rows.append(dict(dataset="Santinha", partition=scope, etest_space=label,
                             bh_calls=int(g[col].sum()), holm_calls=np.nan,
                             bh_calls_validated=int((g[col] & g.validated_arrayed).sum()),
                             holm_calls_validated=np.nan,
                             bh_calls_nonvalidated=int((g[col] & ~g.validated_arrayed).sum())))
    eds["ed_santinha_test_variants"] = pd.DataFrame(rows).rename(columns={
        "etest_space": "test_variant", "bh_calls": "calls_bh_or_sam",
        "bh_calls_validated": "calls_validated_bh_or_sam",
        "bh_calls_nonvalidated": "calls_nonvalidated_bh_or_sam", "holm_calls": "calls_holm",
        "holm_calls_validated": "calls_validated_holm"})
    # Frangieh TIL killing / IFNg viability endpoints (pos = enriched = resistance, neg = depleted =
    # sensitisation)
    f = M["Frangieh"]
    rows = []
    for ep, (letter, part) in TIL_SHEETS.items():
        for direction in ["pos", "neg"]:
            for uname, sel in [("all tested gene arms", lambda x: x), ("retained >=76 cells",
                    lambda x: x[x.retained_ge76])]:
                u = f[(f.partition == part) & ~f.nontargeting
                      & f[f"{ep}_{direction}_fdr"].notna()].copy()
                u = sel(u).copy()
                u["pos"] = u[f"{ep}_{direction}_fdr"] < 0.05
                if u.pos.sum() == 0:
                    rows.append(dict(endpoint=ep, matched_partition=part, direction=direction,
                                     universe=uname, n_universe=len(u),
                                     n_positive=0))
                    continue
                # pos: more cells first; neg: fewer first
                u["n_cells_ref"] = u.n_cells if direction == "pos" else -u.n_cells
                for test, ccol, scol in [("PertScan", "pertscan_call", "pertscan_z"),
                                         ("E-test BH", "etest_call_bh", "etest_edist"),
                                         ("E-test Holm", "etest_call_holm", "etest_edist"),
                                         ("cell count only (pos: more cells first; neg: fewer "
                                          "first)", None, "n_cells_ref")]:
                    k = int((u[ccol] & u.pos).sum()) if ccol else np.nan
                    rows.append(dict(endpoint=ep, matched_partition=part, direction=direction,
                                     universe=uname,
                                     n_universe=len(u), n_positive=int(u.pos.sum()), test=test,
                                     n_called=int(u[ccol].sum()) if ccol else np.nan,
                                     n_called_positive=k,
                                     recall=k / u.pos.sum() if ccol else np.nan,
                                     recall_ci95_low=cp_ci(k, int(u.pos.sum()))[0] if ccol
                                     else np.nan,
                                     recall_ci95_high=cp_ci(k, int(u.pos.sum()))[1] if ccol
                                     else np.nan,
                                     ranking_statistic=scol, ranking_AP=ap(u.pos, u[scol]),
                                     AP_chance=u.pos.mean(),
                                     positives=";".join(sorted(u.loc[u.pos, "arm"])),
                                     positives_called=";".join(sorted(u.loc[u.pos & u[ccol],
                                             "arm"])) if ccol else ""))
    eds["ed_frangieh_viability_til"] = pd.DataFrame(rows)
    # Frangieh protein (same cells; a debiased per-arm protein score, own antigen excluded)
    rows = []
    for part in FR_CT:
        u = f[(f.partition == part) & ~f.nontargeting & f.protein_debiased_ms.notna()]
        for test, scol in [("PertScan z", "pertscan_z"), ("E-distance", "etest_edist"),
                           ("cell count only", "n_cells")]:
            for ep in ["protein_debiased_ms", "protein_disjoint_ref_ms"]:
                rho = stats.spearmanr(u[scol], u[ep]).statistic
                # bootstrap CI over arms
                bsr = []
                x1, x2 = u[scol].values, u[ep].values
                for _ in range(2000):
                    i = rng.integers(0, len(u), len(u))
                    bsr.append(stats.spearmanr(x1[i], x2[i]).statistic)
                rows.append(dict(dataset="Frangieh", partition=part, statistic=test,
                                 protein_score=ep, n_arms=len(u),
                                 spearman_rho=float(rho),
                                 rho_boot_ci95_low=float(np.nanquantile(bsr, .025)),
                                 rho_boot_ci95_high=float(np.nanquantile(bsr, .975))))
    eds["ed_frangieh_protein"] = pd.DataFrame(rows)
    # K562 growth, continuous (Spearman with growth defect), both universes
    k = M["K562"]
    rows = []
    for uname, u in [("all tested arms with a matched gamma", k[k.growth_gamma_mean_elife.notna()]),
                     ("retained (>=76 cells) arms with a matched gamma",
                      k[k.growth_gamma_mean_elife.notna() & k.retained_ge76])]:
        for test, scol in [("PertScan z", "pertscan_z"), ("E-distance", "etest_edist"),
                           ("cell count only", "n_cells")]:
            rows.append(dict(dataset="K562", universe=uname, statistic=test, n_arms=len(u),
                             spearman_rho_with_growth_defect=float(stats.spearmanr(u[scol],
                                     u.growth_defect_elife).statistic)))
        for test, ccol in [("PertScan", "pertscan_call"), ("E-test BH", "etest_call_bh"),
                           ("E-test Holm", "etest_call_holm")]:
            for called in [True, False]:
                g = u[u[ccol] == called]
                rows.append(dict(dataset="K562", universe=uname,
                                 statistic=f"median growth defect, {test} "
                                           f"{'called' if called else 'not called'}",
                                 n_arms=len(g),
                                 median_growth_defect=float(g.growth_defect_elife.median())))
        for c in CATS:
            g = u[u.category == c]
            rows.append(dict(dataset="K562", universe=uname,
                             statistic=f"median growth defect, category {c} (BH)",
                             n_arms=len(g),
                             median_growth_defect=float(g.growth_defect_elife.median()) if len(g)
                             else np.nan))
    eds["ed_k562_growth_continuous"] = pd.DataFrame(rows)
    # matched-depth DEGs (k = PertScan calls per partition; PertScan top-k = its calls; E-test top-k
    # = the k arms with the largest E-distance)
    rows = []
    for ds, d in M.items():
        for scope, g in per_scope(d):
            if scope == "all" and d.partition.nunique() > 1:
                continue  # matched depth is defined within a partition
            k = int(g.pertscan_call.sum())
            ps = g[g.pertscan_call]
            et = g.sort_values("etest_edist", ascending=False).head(k)
            for dname, col in [("primary: own target removed" + (" + 319 neighbour rows" if ds
                    == "K562" else ""), "deg_n"),
                               ("sensitivity: target kept (all genes)", "deg_n_target_kept")]:
                a1, a2 = ps[col].values.astype(float), et[col].values.astype(float)
                bm, bf = [], []
                for _ in range(2000):
                    x1 = rng.choice(a1, len(a1)); x2 = rng.choice(a2, len(a2))
                    bm.append(np.median(x1) - np.median(x2)); bf.append((x1 >= 1).mean()
                            - (x2 >= 1).mean())
                rows.append(dict(dataset=ds, partition=scope, k_matched=k, deg_definition=dname,
                                 primary=dname.startswith("primary"),
                                 median_deg_pertscan=float(np.median(a1)) if k else np.nan,
                                 median_deg_etest=float(np.median(a2)) if k else np.nan,
                                 median_diff_boot_ci95_low=float(np.quantile(bm, .025)) if k
                                 else np.nan,
                                 median_diff_boot_ci95_high=float(np.quantile(bm, .975)) if k
                                 else np.nan,
                                 frac_ge1_pertscan=float((a1 >= 1).mean()) if k else np.nan,
                                 frac_ge1_etest=float((a2 >= 1).mean()) if k else np.nan,
                                 frac_ge1_diff_boot_ci95_low=float(np.quantile(bf, .025)) if k
                                 else np.nan,
                                 frac_ge1_diff_boot_ci95_high=float(np.quantile(bf, .975)) if k
                                 else np.nan,
                                 mean_deg_pertscan=float(a1.mean()) if k else np.nan,
                                 mean_deg_etest=float(a2.mean()) if k else np.nan,
                                 n_shared_arms=int(len(set(ps.arm) & set(et.arm)))))
    eds["ed_matched_depth_degs"] = pd.DataFrame(rows)
    # PC capture by category
    rows = []
    for ds, d in M.items():
        if "pc_capture_share" not in d.columns:
            continue
        for scope, g in per_scope(d):
            for c in CATS:
                x = g[g.category == c]
                rows.append(dict(dataset=ds, partition=scope, category=c, n=len(x),
                                 median_captured_share=x.pc_capture_share.median(),
                                 q25_captured_share=x.pc_capture_share.quantile(.25),
                                 q75_captured_share=x.pc_capture_share.quantile(.75),
                                 median_noise_share=x.pc_capture_noise_share.median(),
                                 median_excess=x.pc_capture_excess.median()))
    eds["ed_pc_capture_by_category"] = pd.DataFrame(rows)
    return eds


MASTER_COLS = ["dataset", "partition", "partition_label", "arm", "nontargeting",
               "nontargeting_type", "n_cells", "retained_ge76",
               "pertscan_z", "pertscan_q", "pertscan_call", "etest_edist", "etest_p", "etest_q_bh",
               "etest_q_holm",
               "etest_q_holm_sidak", "etest_call_bh", "etest_call_holm", "category",
               "category_holm",
               "deg_n", "deg_definition", "deg_n_target_kept", "deg_target_tested",
               "deg_target_is_deg"]


def main():
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap_.add_argument("--inputs", required=True,
                     help="folder of the E-test, PC-capture, growth and external-endpoint tables "
                          "(the build_inputs/ folder of the data deposit)")
    ap_.add_argument("--labels", default="labels/tables",
                     help="the label tables (pertscan outputs, excluded genes, DEG counts)")
    ap_.add_argument("--out", required=True)
    a = ap_.parse_args()
    I = a.inputs
    LT = a.labels
    for sub in ["master", "panels", "checks"]:
        p = os.path.join(a.out, sub)
        if os.path.exists(p) and os.listdir(p):
            sys.exit(f"refusing: {p} is not empty")
        os.makedirs(p, exist_ok=True)
    rng = np.random.default_rng(SEED)
    M = {"Shi": load_shi(I, LT), "Santinha": load_santinha(I, LT), "Frangieh": load_frangieh(I, LT),
         "K562": load_k562(I, LT)}
    for ds, d in M.items():
        extra = [c for c in d.columns if c not in MASTER_COLS]
        d = d[[c for c in MASTER_COLS if c in d.columns] + extra]
        d = d.sort_values(["partition", "arm"], key=lambda s: s.astype(str)).reset_index(drop=True)
        M[ds] = d
        d.to_csv(os.path.join(a.out, "master", f"master_{ds.lower()}.tsv"), sep="\t", index=False)
    tabs = {"panel_a_hits": panel_a(M), "panel_b_overlap": panel_b(M),
            "panel_c_deg_by_category": panel_c(M),
            "panel_d1_external_recall": panel_d_recall(M, rng),
            "panel_d2_nontargeting": panel_d_null(M)}
    tabs.update(ed_tables(M, rng))
    for name, t in tabs.items():
        t.to_csv(os.path.join(a.out, "panels", f"{name}.tsv"), sep="\t", index=False)
    # exact leave-one-out check of the expected E-test calls of non-targeting elements (no RNG)
    d2_loo_check(M, tabs["panel_d2_nontargeting"]).to_csv(os.path.join(a.out, "checks",
            "d2_expected_null_calls_loo.tsv"),
                                                       sep="\t", index=False)
    kfin = M["K562"].growth_defect_elife.dropna()
    kret = M["K562"].loc[M["K562"].retained_ge76, "growth_defect_elife"].dropna()
    meta = dict(growth_strong_defect_rule="gamma_mean < -0.2 (growth_defect > 0.2)",
                growth_top_tercile_cut_defect_all884=float(np.quantile(kfin, 2 / 3)),
                growth_top_tercile_cut_note="cut fixed on the 884 arms with a matched gamma and "
                                            "applied unchanged to the retained subset",
                growth_top_tercile_cut_defect_if_recomputed_on_retained728=float(np.quantile(kret,
                        2 / 3)),
                n_growth_finite=int(len(kfin)), n_growth_finite_retained=int(len(kret)),
                bootstrap_B=B_BOOT, seed=SEED, alpha=ALPHA)
    json.dump(meta, open(os.path.join(a.out, "checks", "build_meta.json"), "w"), indent=1)
    pd.DataFrame(CHECKS).to_csv(os.path.join(a.out, "checks", "build_checks.tsv"), sep="\t",
                                index=False)
    print(pd.DataFrame(CHECKS).to_string())
    if not all(c["ok"] for c in CHECKS):
        sys.exit("some checks failed")


if __name__ == "__main__":
    main()
