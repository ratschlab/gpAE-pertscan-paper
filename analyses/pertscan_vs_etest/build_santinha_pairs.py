#!/usr/bin/env python3
"""The Santinha pair table of Fig. 1d (pertscan against the scPerturb E-test, 84 pairs), its long
form and its summary numbers, built from per-pair source tables.

Reads the copies in <record>/inputs/ (the published pertscan labels and run, the E-test runs on all
genes and on the 2,000 highly variable genes with and without PCA, the shared-space ablation re-run,
a pertscan sensitivity run and the q-value tables of the published labels) and the cohort check in
<record>/cluster_outputs/cohort_check/ (the tests' cells equal the analysed object's). Writes into
--out, refusing to overwrite unless --force:
  fig1e_santinha_pairs.tsv        one row per (cell type, perturbation) pair (84 rows)
  fig1e_santinha_panel_long.tsv   one row per (test, pair): the panel rows and the variants
  fig1e_summary.tsv               every summary number, with its expected value (plan_value)
  records/build_checks.txt        every consistency check (each must pass or the build stops)

    python -m analyses.pertscan_vs_etest.build_santinha_pairs --record fig1e_record --out fig1e
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests as _multipletests


def multipletests(p, **kw):
    """statsmodels multipletests; Holm-Sidak evaluates log1p(-p), which warns (harmlessly) at
    p = 1."""
    with np.errstate(divide="ignore"):
        return _multipletests(p, **kw)

INP = None        # <record>/inputs, set by main()
CTS = ["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"]  # panel column order
VAL_GENES = ["Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l"]
ALPHA = 0.05
OUTS = ["fig1e_santinha_pairs.tsv", "fig1e_santinha_panel_long.tsv", "fig1e_summary.tsv",
        os.path.join("records", "build_checks.txt")]

CHECKS = []


def check(cond, msg):
    CHECKS.append(("PASS" if cond else "FAIL") + "  " + msg)
    print(CHECKS[-1], flush=True)
    if not cond:
        sys.exit("ABORT: check failed: " + msg)


def rd(*p):
    return pd.read_csv(os.path.join(INP, *p), sep="\t")


def key(df):
    return list(zip(df["cell_type"], df["perturbation"]))


# --------------------------------------------------------------------------------------------------
def load_pertscan():
    lab = pd.concat([rd("pertscan_published_labels", f"pval_df_{ct}.tsv") for ct in CTS],
                    ignore_index=True)
    check(len(lab) == 84 and not lab.duplicated(["cell_type", "perturbation"]).any(),
          f"published label files: {len(lab)} unique pairs (expect 84 = 28 x 3)")
    check(set(lab["n_cells"]) == {"full_data"},
          "label files are n_cells == 'full_data' (no subsampling)")
    sam = rd("pertscan_published_run_top100", "sam_fdr_df_santinha.tsv")
    m = lab.merge(sam, on=["cell_type", "perturbation"], suffixes=("_label", "_run"))
    check(len(m) == 84, "published run SAM table covers the 84 label pairs")
    dq = (m["qval_l2_sam_label"] - m["qval_l2_sam_run"]).abs().max()
    check(dq == 0, f"label q == published run SAM q, 84/84, max|dq| = {dq}")
    # the stored energypca50 run carries identical L2 columns (same config for L2, same seeds)
    e50 = rd("pertscan_energypca50_run", "sam_fdr_df.tsv")
    mm = sam.merge(e50, on=["cell_type", "perturbation"], suffixes=("", "_e50"))
    for c in ["z_l2", "z_no_s0_l2", "null_mean_l2", "null_std_l2", "qval_l2_sam"]:
        d = (mm[c] - mm[c + "_e50"]).abs().max()
        check(d < 1e-12,
              f"published run {c} == data/distance_based_run_stats_santinha (energypca50 run) {c}; "
              f"max|d| = {d:.1e}")
    pv = rd("pertscan_published_run_top100", "pval_df.tsv")
    df = (m[["cell_type", "perturbation", "qval_l2_sam_label", "z_l2", "z_no_s0_l2", "null_mean_l2",
             "null_std_l2"]]
          .rename(columns={"qval_l2_sam_label": "pertscan_q", "z_l2": "pertscan_z",
                           "z_no_s0_l2": "pertscan_z_no_s0",
                           "null_mean_l2": "pertscan_null_mean", "null_std_l2": "pertscan_null_sd"})
          .merge(pv[["cell_type", "perturbation",
                     "p_unadj_l2"]].rename(columns={"p_unadj_l2": "pertscan_p_perm"}),
                 on=["cell_type", "perturbation"]))
    df["pertscan_d_obs"] = df["pertscan_null_mean"] + df["pertscan_z_no_s0"] * df[
            "pertscan_null_sd"]
    # s0 implied by z = (d - mean) / (sd + s0): one constant per cell type
    s0 = (df["pertscan_d_obs"]
          - df["pertscan_null_mean"]) / df["pertscan_z"] - df["pertscan_null_sd"]
    df["pertscan_s0_cell_type"] = df["cell_type"].map(df.assign(s0=s0).groupby("cell_type")[
            "s0"].median())
    spread = df.assign(s0=s0).groupby("cell_type")["s0"].agg(lambda x: x.max() - x.min()).max()
    check(spread < 1e-9,
          f"implied cell-level s0 is one constant per cell type (max within-type spread "
          f"{spread:.1e})")
    p5 = df.groupby("cell_type")["pertscan_null_sd"].agg(lambda x: np.percentile(x, 5))
    d5 = (df.groupby("cell_type")["pertscan_s0_cell_type"].first() - p5).abs().max()
    check(d5 < 1e-9,
          f"that s0 = 5th percentile (numpy linear) of the 28 null SDs of the cell type (max|d| "
          f"{d5:.1e}); "
                     f"so z = (d_obs - null_mean) / (null_sd + s0)")
    # SAM q is a monotone function of z within a cell type
    for ct, g in df.groupby("cell_type"):
        g = g.sort_values("pertscan_z", ascending=False)
        check(bool((np.diff(g["pertscan_q"].values) >= -1e-12).all()),
              f"{ct}: SAM q non-decreasing as z decreases")
    df["pertscan_called"] = df["pertscan_q"] < ALPHA
    return df


def load_etest(arm, prefix):
    rows = []
    for ct in CTS:
        d = os.path.join("etest_reference", f"{ct}_{arm}")
        r = rd(d, "etest_results.tsv")
        meta = json.load(open(os.path.join(INP, d, "meta.json")))
        cc = rd(d, "cell_counts.tsv")
        check(meta["runs"] == 10000 and meta["dist"] == "sqeuclidean"
              and meta["sample_correct"] is True
              and meta["correction"] == "holm-sidak" and meta["min_cells_per_perturbation"] == 75
              and meta["cell_type"] == ct,
              f"E-test {arm} {ct}: meta = 10,000 runs, sqeuclidean, sample_correct, "
                                           f"holm-sidak, min 75 cells")
        ctrl = r[r["perturbation"] == "control"]
        check(len(ctrl) == 1 and float(ctrl["edist"].iloc[0]) == 0.0
              and float(ctrl["pvalue"].iloc[0]) == 1.0,
              f"E-test {arm} {ct}: control row is the placeholder (edist 0, p 1)")
        # the scPerturb package corrected over 29 rows (28 perturbations + the control placeholder):
        # reproduce exactly
        hs29 = multipletests(r["pvalue"].values, alpha=ALPHA, method="holm-sidak")[1]
        d29 = np.abs(hs29 - r["pvalue_adj"].values).max()
        check(d29 < 1e-12,
              f"E-test {arm} {ct}: stored pvalue_adj == Holm-Sidak over 29 rows incl. control "
                           f"(max|d| {d29:.1e})")
        r = r.copy()
        r["q_holm_sidak_package_m29"] = r["pvalue_adj"]
        r["q_bh_incl_control_m29"] = multipletests(r["pvalue"].values, method="fdr_bh")[1]
        p = r[r["perturbation"] != "control"].copy()
        check(len(p) == 28, f"E-test {arm} {ct}: 28 perturbations tested")
        n_meta = meta["n_cells_total"] - meta["n_cells_control"]
        cc_p = cc[cc["perturbation"] != "control"]
        check(int(cc_p["n_cells"].sum()) == n_meta and int(cc[cc.perturbation
                                                              == "control"]["n_cells"].iloc[0])
              == meta["n_cells_control"],
              f"E-test {arm} {ct}: cell_counts.tsv consistent with meta.json")
        # primary convention (as etest_combine.py for Shi/Frangieh): correct over the tested
        # perturbations only
        p["q_bh"] = multipletests(p["pvalue"].values, method="fdr_bh")[1]
        p["q_holm"] = multipletests(p["pvalue"].values, method="holm")[1]
        p["q_holm_sidak"] = multipletests(p["pvalue"].values, method="holm-sidak")[1]
        p = p.merge(cc_p[["perturbation", "n_cells"]], on="perturbation")
        p["n_control_cells"] = meta["n_cells_control"]
        rows.append(p)
    e = pd.concat(rows, ignore_index=True)
    keep = ["cell_type", "perturbation", "edist", "pvalue", "q_bh", "q_holm", "q_holm_sidak",
            "q_holm_sidak_package_m29", "q_bh_incl_control_m29", "n_cells", "n_control_cells"]
    e = e[keep].rename(columns={c: f"{prefix}_{c}" for c in keep[2:]})
    e = e.rename(columns={f"{prefix}_pvalue": f"{prefix}_p"})
    for c in ["bh", "holm", "holm_sidak", "holm_sidak_package_m29", "bh_incl_control_m29"]:
        e[f"{prefix}_called_{c}"] = e[f"{prefix}_q_{c}"] < ALPHA
    return e


def load_sharedpca():
    old = rd("pertscan_energypca50_run", "sam_fdr_df.tsv")
    o = old[["cell_type", "perturbation", "z_energy_pca", "qval_energy_pca_sam", "z_l2_pca",
             "qval_l2_pca_sam"]].rename(
        columns={"z_energy_pca": "sharedpca50_energy_z",
                 "qval_energy_pca_sam": "sharedpca50_energy_q",
                 "z_l2_pca": "sharedpca50_l2_z", "qval_l2_pca_sam": "sharedpca50_l2_q"})
    new = rd("sharedpca_100pc_rerun", "sam_fdr_df.tsv")
    n = new[["cell_type", "perturbation", "z_energy_pca100_tx", "qval_energy_pca100_tx_sam",
             "z_l2_pca100_tx",
             "qval_l2_pca100_tx_sam", "z_l2_tx", "qval_l2_tx_sam", "z_l2", "qval_l2_sam"]].rename(
        columns={"z_energy_pca100_tx": "sharedpca100tx_energy_z",
                 "qval_energy_pca100_tx_sam": "sharedpca100tx_energy_q",
                 "z_l2_pca100_tx": "sharedpca100tx_l2_z",
                 "qval_l2_pca100_tx_sam": "sharedpca100tx_l2_q",
                 "z_l2_tx": "pertscan_tx_z", "qval_l2_tx_sam": "pertscan_tx_q",
                 "z_l2": "_rerun_pertscan_z", "qval_l2_sam": "_rerun_pertscan_q"})
    s = o.merge(n, on=["cell_type", "perturbation"])
    check(len(s) == 84, "shared-PCA tables (old 50-PC run, 100-PC re-run) cover the 84 pairs")
    for c in ["sharedpca50_energy", "sharedpca50_l2", "sharedpca100tx_energy", "sharedpca100tx_l2",
              "pertscan_tx"]:
        s[f"{c}_called"] = s[f"{c}_q"] < ALPHA
    return s


def load_gs05():
    d = rd("pertscan_gs05_sensitivity_D", "sam_fdr_df_with_dobs.tsv")
    prm = json.load(open(os.path.join(INP, "pertscan_gs05_sensitivity_D", "params.json")))
    check(prm["gene_s0_percentile"] == 5 and prm["exclude_target_gene"] is True
          and prm["top_n_features"] == 100
          and prm["h5ad_md5"] == "3b3767da33b195131bda45df43b12472" and prm["status"] == "OK",
          "gene-s0 sensitivity run D: gene_s0 5, own target excluded, top-100, input md5 3b3767da, "
          "status OK")
    d = d[["cell_type", "perturbation", "z_l2", "qval_l2_sam"]].rename(
        columns={"z_l2": "pertscan_gs05_z", "qval_l2_sam": "pertscan_gs05_q"})
    d["pertscan_gs05_called"] = d["pertscan_gs05_q"] < ALPHA
    return d


def rank_desc(df, col):
    """1 = largest value within the cell type; ties broken by perturbation name (deterministic)."""
    out = pd.Series(index=df.index, dtype=int)
    for ct, g in df.groupby("cell_type"):
        order = g.sort_values([col, "perturbation"], ascending=[False, True]).index
        out.loc[order] = np.arange(1, len(order) + 1)
    return out.astype(int)


def rank_p(df, col):
    """1 = smallest p within the cell type; ties share the lowest rank ('min')."""
    return df.groupby("cell_type")[col].rank(method="min", ascending=True).astype(int)


# --------------------------------------------------------------------------------------------------
def main(record, PKG, force):
    global INP
    INP = os.path.join(record, "inputs")
    for f in OUTS:
        if os.path.exists(os.path.join(PKG, f)) and not force:
            sys.exit(f"refusing to overwrite {f} (use --force to replace this script's own "
                     "outputs)")

    ps = load_pertscan()
    e_pc = load_etest("allgenes", "etest")
    e_hg = load_etest("hvg2000_nopca", "etest_hvggenes")
    e_hp = load_etest("hvg2000", "etest_hvgpca")
    sp = load_sharedpca()
    gs = load_gs05()
    coh = pd.read_csv(os.path.join(record, "cluster_outputs", "cohort_check",
                                   "pair_cell_counts.tsv"), sep="\t")
    cj = json.load(open(os.path.join(record, "cluster_outputs", "cohort_check",
                                     "cohort_check.json")))
    check(cj["frozen_md5"] == "0a15ca52cd7534d951c84f0a52e85ad0" and cj["parent_md5"]
          == "3b3767da33b195131bda45df43b12472"
          and cj["frozen_cells_equal_parent_test_filter_cells"] and cj["cell_labels_equal"]
          and cj["per_pair_counts_equal"]
          and cj["n_cells_frozen"] == 38941,
          "cohort check: the tests' cells (parent file, cell_types_broad, >= 75 cells) == the "
          "model input's 38,941 cells, names + labels + per-pair counts")

    # ---- cell counts from every source must agree
    coh_p = coh[~coh["is_control"]][["cell_type", "perturbation", "n_cells_frozen"]]
    coh_p = coh_p[coh_p["n_cells_frozen"] > 0]
    pc = rd("pertscan_published_run_top100",
            "cell_counts.tsv").rename(columns={"n_pert_cells": "n_cells_pertscan"})
    pc = pc[pc["cell_type"].isin(CTS) & (pc["perturbation"] != "control")]
    cmp = (coh_p.merge(pc[["cell_type", "perturbation", "n_cells_pertscan"]], on=["cell_type",
            "perturbation"], how="outer")
           .merge(e_pc[["cell_type", "perturbation", "etest_n_cells"]], on=["cell_type",
                   "perturbation"], how="outer")
           .merge(e_hg[["cell_type", "perturbation", "etest_hvggenes_n_cells"]], on=["cell_type",
                   "perturbation"], how="outer")
           .merge(e_hp[["cell_type", "perturbation", "etest_hvgpca_n_cells"]], on=["cell_type",
                   "perturbation"], how="outer"))
    ok = (len(cmp) == 84 and not cmp.isna().any().any()
          and (cmp["n_cells_frozen"] == cmp["n_cells_pertscan"]).all()
          and (cmp["n_cells_frozen"] == cmp["etest_n_cells"]).all()
          and (cmp["n_cells_frozen"] == cmp["etest_hvggenes_n_cells"]).all()
          and (cmp["n_cells_frozen"] == cmp["etest_hvgpca_n_cells"]).all())
    check(ok,
          "per-pair cell counts identical in the frozen file, the PertScan run and all 3 E-test "
          "runs (84/84)")
    ctrl = coh[coh["is_control"]].set_index("cell_type")["n_cells_frozen"]
    check(all(int(ctrl[ct]) == int(e_pc[e_pc.cell_type == ct]["etest_n_control_cells"].iloc[0])
              for ct in CTS),
          "control cells per cell type identical in the frozen file and the E-test runs (764 / 758 "
          "/ 633)")
    check(int(coh["n_cells_frozen"].sum()) == 38941 and int(ctrl.sum()) == 2155,
          "frozen cohort = 38,941 cells = 36,786 perturbed (84 pairs) + 2,155 controls")

    # ---- cross-check against the q-value tables of the published labels (values rounded to 4 d.p.)
    abbr = {"Intern": "Interneurons", "Deep": "Deep_layer_neurons", "Supp": "Supp_layer_neurons"}
    for fn, e in [("etest_allgenes_qvals.tsv", e_pc), ("etest_hvg2000_nopca_qvals.tsv", e_hg),
                  ("etest_hvg2000_qvals.tsv", e_hp)]:
        t = pd.read_csv(os.path.join(INP, "santinha_qvalue_tables_crosscheck", fn), sep="\t",
                        header=[0, 1], index_col=0)
        pre = [c for c in e.columns if c.endswith("_q_bh")][0][:-5]
        worst = 0.0
        for (ab, kind), col in t.items():
            for pert, v in col.items():
                pert = pert.replace(" *", "").strip()
                row = e[(e.cell_type == abbr[ab]) & (e.perturbation == pert)].iloc[0]
                ours = row[f"{pre}_q_bh"] if kind == "q_BH" else row[
                        f"{pre}_q_holm_sidak_package_m29"]
                worst = max(worst, abs(round(float(ours), 4) - float(v)))
        check(worst <= 1e-4 + 1e-12,
              f"{fn}: q_BH == our BH over 28 perturbations and q_holm_sidak == the package's "
                                     f"stored Holm-Sidak (m=29), all 84 pairs, to the table's 4 "
                                     f"d.p. (max|d| {worst:.1e})")
    t = pd.read_csv(os.path.join(INP, "santinha_qvalue_tables_crosscheck", "pertscan_qvals.tsv"),
                    sep="\t", index_col=0)
    worst = max(abs(round(float(ps[(ps.cell_type == ct) & (ps.perturbation == pert.replace(" *",
            "").strip())]
                              ["pertscan_q"].iloc[0]), 4) - float(v)) for ct in t.columns for pert,
                              v in t[ct].items())
    check(worst <= 1e-4 + 1e-12,
          f"pertscan_qvals.tsv == the published label q, all 84 pairs, to 4 d.p. (max|d| "
          f"{worst:.1e})")

    # ---- master table
    df = (ps.merge(e_pc.drop(columns=["etest_n_cells", "etest_n_control_cells"]), on=["cell_type",
            "perturbation"])
          .merge(e_hg.drop(columns=["etest_hvggenes_n_cells", "etest_hvggenes_n_control_cells"]),
                 on=["cell_type", "perturbation"])
          .merge(e_hp.drop(columns=["etest_hvgpca_n_cells", "etest_hvgpca_n_control_cells"]),
                 on=["cell_type", "perturbation"])
          .merge(sp, on=["cell_type", "perturbation"])
          .merge(gs, on=["cell_type", "perturbation"])
          .merge(coh_p.rename(columns={"n_cells_frozen": "n_cells"}), on=["cell_type",
                  "perturbation"]))
    check(len(df) == 84, "master table has 84 rows after joining every source")
    df["n_control_cells"] = df["cell_type"].map(ctrl).astype(int)
    df["validated"] = df["perturbation"].isin(VAL_GENES)
    check(int(df["validated"].sum()) == 12 and (df[df.validated].groupby("cell_type").size()
                                                == 4).all(),
          "validated set = {Dgcr8, Dgcr14, Ufd1l, Gnb1l} x 3 cell types = 12 pairs (4 per cell "
          "type)")
    dz = (df["pertscan_z"] - df["_rerun_pertscan_z"]).abs().max()
    same = bool((df["pertscan_called"] == (df["_rerun_pertscan_q"] < ALPHA)).all())
    check(same and dz < 1e-3,
          f"shared-PCA package re-run of the published PertScan L2 (same draws): identical calls, "
                              f"max|dz| {dz:.1e}")
    df = df.drop(columns=["_rerun_pertscan_z", "_rerun_pertscan_q"])

    # ---- ranks within cell type
    df["rank_pertscan_z"] = rank_desc(df, "pertscan_z")
    df["rank_pertscan_q"] = df.groupby("cell_type")["pertscan_q"].rank(method="min").astype(int)
    for pre in ["etest", "etest_hvggenes", "etest_hvgpca"]:
        df[f"rank_{pre}_edist"] = rank_desc(df, f"{pre}_edist")
        df[f"rank_{pre}_p"] = rank_p(df, f"{pre}_p")
    for pre in ["sharedpca50_energy", "sharedpca50_l2", "sharedpca100tx_energy",
                "sharedpca100tx_l2",
                "pertscan_tx", "pertscan_gs05"]:
        df[f"rank_{pre}_z"] = rank_desc(df, f"{pre}_z")
    df["any_test_called"] = df[["pertscan_called", "etest_called_bh", "etest_called_holm",
                                "etest_hvggenes_called_bh",
                                "etest_hvgpca_called_bh", "sharedpca50_energy_called",
                                "sharedpca100tx_energy_called",
                                "sharedpca50_l2_called", "sharedpca100tx_l2_called"]].any(axis=1)

    # column order
    first = ["cell_type", "perturbation", "n_cells", "n_control_cells", "validated",
             "pertscan_z", "pertscan_q", "pertscan_called", "rank_pertscan_z",
             "etest_edist", "etest_p", "etest_q_bh", "etest_called_bh", "etest_q_holm",
             "etest_called_holm",
             "rank_etest_edist", "rank_etest_p"]
    rest = [c for c in df.columns if c not in first]
    df = df[first + rest]
    df["cell_type"] = pd.Categorical(df["cell_type"], CTS, ordered=True)
    df = df.sort_values(["cell_type", "rank_pertscan_z"]).reset_index(drop=True)
    df["cell_type"] = df["cell_type"].astype(str)

    # ---- long panel table
    # (row id, role, label, statistic col, statistic name, p col, q col, q method, called col, rank
    # col)
    specs = [
        ("pertscan", "main",
         "PertScan: L2 in the selected feature space (top-100 genes), published labels",
         "pertscan_z", "z (SAM statistic, cell-level s0)", "pertscan_p_perm", "pertscan_q",
         "SAM permutation FDR within cell type (1,000 label permutations)", "pertscan_called",
         "rank_pertscan_z"),
        ("etest", "main", "E-test: scPerturb reference E-distance, 50 PCs of all genes",
         "etest_edist", "E-distance (sqeuclidean, sample-corrected)", "etest_p", "etest_q_bh",
         "BH over the 28 perturbations of the cell type", "etest_called_bh", "rank_etest_edist"),
        ("etest_hvg_genes", "variant", "E-test variant: 2,000 HVGs, gene space (no PCA)",
         "etest_hvggenes_edist", "E-distance (sqeuclidean, sample-corrected)", "etest_hvggenes_p",
         "etest_hvggenes_q_bh",
         "BH over the 28 perturbations of the cell type", "etest_hvggenes_called_bh",
         "rank_etest_hvggenes_edist"),
        ("etest_hvg_pca50", "variant", "E-test variant: 2,000 HVGs -> 50 PCs",
         "etest_hvgpca_edist", "E-distance (sqeuclidean, sample-corrected)", "etest_hvgpca_p",
         "etest_hvgpca_q_bh",
         "BH over the 28 perturbations of the cell type", "etest_hvgpca_called_bh",
         "rank_etest_hvgpca_edist"),
        ("sharedpca50_energy", "ablation",
         "Shared-PCA ablation, energy distance, 50 PCs, target kept (old, stored)",
         "sharedpca50_energy_z", "z (SAM statistic)", None, "sharedpca50_energy_q",
         "SAM permutation FDR within cell type", "sharedpca50_energy_called",
         "rank_sharedpca50_energy_z"),
        ("sharedpca50_l2", "ablation", "Shared-PCA ablation, L2, 50 PCs, target kept (old, stored)",
         "sharedpca50_l2_z", "z (SAM statistic)", None, "sharedpca50_l2_q",
         "SAM permutation FDR within cell type", "sharedpca50_l2_called", "rank_sharedpca50_l2_z"),
        ("sharedpca100tx_energy", "ablation",
         "Shared-PCA ablation, energy distance, 100 PCs, own target excluded (re-run 2026-10-30)",
         "sharedpca100tx_energy_z", "z (SAM statistic)", None, "sharedpca100tx_energy_q",
         "SAM permutation FDR within cell type", "sharedpca100tx_energy_called",
         "rank_sharedpca100tx_energy_z"),
        ("sharedpca100tx_l2", "ablation",
         "Shared-PCA ablation, L2, 100 PCs, own target excluded (re-run 2026-10-30)",
         "sharedpca100tx_l2_z", "z (SAM statistic)", None, "sharedpca100tx_l2_q",
         "SAM permutation FDR within cell type", "sharedpca100tx_l2_called",
         "rank_sharedpca100tx_l2_z"),
        ("pertscan_gs05", "sensitivity",
         "PertScan sensitivity: gene-level s0 = 5th pct (shared recipe), own target excluded",
         "pertscan_gs05_z", "z (SAM statistic, cell-level s0)", None, "pertscan_gs05_q",
         "SAM permutation FDR within cell type", "pertscan_gs05_called", "rank_pertscan_gs05_z"),
    ]
    longs = []
    for rid, role, label, sc, sname, pc_, qc, qm, cc_, rc in specs:
        t = df[["cell_type", "perturbation", "n_cells", "validated"]].copy()
        t.insert(0, "panel_row", rid)
        t.insert(1, "panel_role", role)
        t.insert(2, "test_label", label)
        t["validated_gene"] = np.where(t["validated"], t["perturbation"], "")
        t["statistic_name"] = sname
        t["statistic_value"] = df[sc].values
        t["p_value"] = df[pc_].values if pc_ else np.nan
        t["q_value"] = df[qc].values
        t["q_method"] = qm
        t["called"] = df[cc_].values
        if rid == "etest":
            t["q_holm"] = df["etest_q_holm"].values
            t["called_holm"] = df["etest_called_holm"].values
        elif rid in ("etest_hvg_genes", "etest_hvg_pca50"):
            pre = "etest_hvggenes" if rid == "etest_hvg_genes" else "etest_hvgpca"
            t["q_holm"] = df[f"{pre}_q_holm"].values
            t["called_holm"] = df[f"{pre}_called_holm"].values
        else:
            t["q_holm"] = np.nan
            t["called_holm"] = pd.NA
        t["x_rank_in_cell_type"] = df[rc].values
        longs.append(t)
    lg = pd.concat(longs, ignore_index=True)
    lg["cell_type"] = pd.Categorical(lg["cell_type"], CTS, ordered=True)
    lg["panel_row"] = pd.Categorical(lg["panel_row"], [s[0] for s in specs], ordered=True)
    lg = lg.sort_values(["panel_row", "cell_type", "x_rank_in_cell_type"]).reset_index(drop=True)
    lg["cell_type"] = lg["cell_type"].astype(str)
    lg["panel_row"] = lg["panel_row"].astype(str)

    # ---- summary
    S = []

    def add(metric, method, value, scope="all 84 pairs", n=None, plan=None, note=""):
        """plan: the expected value (plan_value); '8/12'-style strings compare exactly, numbers
        within its own rounding (e.g. '0.99' -> +-0.005, '.998' -> +-0.0005, '265' -> +-0.5)."""
        agree = ""
        if plan is not None and value is not None:
            try:
                p = float(plan)
                agree = str(abs(float(value) - p) <= 0.5 * 10 ** (-_decimals(plan)) + 1e-12)
            except ValueError:
                agree = str(str(value) == plan)
        num, den = value, None
        if isinstance(value, str) and "/" in value:
            num, den = (int(x) for x in value.split("/"))
        S.append(dict(metric=metric, method=method, scope=scope, value=value, value_numeric=num,
                      denominator=den,
                      n=n, plan_value=plan if plan is not None else "", agrees_with_plan=agree,
                      note=note))

    calls = [("PertScan (published labels, SAM q<.05)", "pertscan_called", "8/12"),
             ("E-test BH q<.05 (50 PCs, all genes)", "etest_called_bh", "3/12"),
             ("E-test Holm q<.05 (50 PCs, all genes)", "etest_called_holm", "2/12"),
             ("E-test Holm-Sidak q<.05 (50 PCs, all genes; over 28 perturbations)",
              "etest_called_holm_sidak", None),
             ("E-test Holm-Sidak as stored by the package (control row in the family, m=29)",
              "etest_called_holm_sidak_package_m29", "2/12"),
             ("E-test BH incl. control row (m=29; sensitivity)", "etest_called_bh_incl_control_m29",
              None),
             ("E-test HVG gene space BH q<.05 (2,000 HVGs, no PCA)", "etest_hvggenes_called_bh",
              "4/12"),
             ("E-test HVG gene space Holm q<.05", "etest_hvggenes_called_holm", "3/12"),
             ("E-test HVG->50 PCs BH q<.05", "etest_hvgpca_called_bh", None),
             ("E-test HVG->50 PCs Holm q<.05", "etest_hvgpca_called_holm", None),
             ("Shared-PCA energy 50 PCs, target kept (old)", "sharedpca50_energy_called", "4/12"),
             ("Shared-PCA L2 50 PCs, target kept (old)", "sharedpca50_l2_called", None),
             ("Shared-PCA energy 100 PCs, own target excluded (re-run)",
              "sharedpca100tx_energy_called", "4/12"),
             ("Shared-PCA L2 100 PCs, own target excluded (re-run)", "sharedpca100tx_l2_called",
              "4/12"),
             ("PertScan, own target blocked, same draws as the labels", "pertscan_tx_called", None),
             ("PertScan sensitivity gene-s0 5 (shared recipe), own target excluded (run D)",
              "pertscan_gs05_called", "7/12")]
    notes = {
        "Shared-PCA energy 50 PCs, target kept (old)": "the plan's 'shared-PC ablation 4/12' = "
                                                       "this old 50-PC run",
        "Shared-PCA energy 100 PCs, own target excluded (re-run)":
            "plan value 4/12 is the 50-PC ablation; re-run at 100 PCs with the own target excluded "
            "(analyses/etest_ablations) -> 7/12",
        "Shared-PCA L2 100 PCs, own target excluded (re-run)": "as the energy row: plan 4/12 = old "
                                                               "50-PC run",
        "PertScan sensitivity gene-s0 5 (shared recipe), own target excluded (run D)":
            "sensitivity only (the published 8/12 is kept); 5/12 in one of four permutation "
            "streams",
        "E-test Holm q<.05 (50 PCs, all genes)": "plain Holm over the 28 perturbations (K562 "
                                                 "convention: Holm in brackets)",
        "E-test HVG gene space BH q<.05 (2,000 HVGs, no PCA)": "the plan's 'HVG space' = this "
                                                               "gene-space (no PCA) variant",
    }
    for name, col, plan in calls:
        v = int(df.loc[df.validated, col].sum())
        nv = int(df.loc[~df.validated, col].sum())
        add("validated pairs called", name, f"{v}/12", plan=plan, note=notes.get(name, ""))
        add("non-validated pairs called", name, f"{nv}/72", plan="0/72" if plan is not None
            else None)
        add("total calls", name, int(df[col].sum()), n=84)
        for ct in CTS:
            g = df[df.cell_type == ct]
            add("validated pairs called", name, f"{int(g.loc[g.validated, col].sum())}/4", scope=ct)
            add("total calls", name, int(g[col].sum()), scope=ct, n=28)
    # head-to-head at the paper convention (PertScan labels vs E-test BH); the same Santinha numbers
    # feed Fig 2a/2b
    both = int((df.pertscan_called & df.etest_called_bh).sum())
    add("overlap: called by both", "PertScan labels vs E-test BH", both, n=84, plan="3",
        note="Fig 2b Santinha 3/5/0")
    add("overlap: PertScan only", "PertScan labels vs E-test BH", int((df.pertscan_called
            & ~df.etest_called_bh).sum()),
        n=84, plan="5")
    add("overlap: E-test only", "PertScan labels vs E-test BH", int((~df.pertscan_called
            & df.etest_called_bh).sum()),
        n=84, plan="0")
    add("% of arms called", "PertScan labels", round(100 * df.pertscan_called.mean(), 2), n=84,
        plan="9.5",
        note="Fig 2a Santinha 9.5 vs 3.6")
    add("% of arms called", "E-test BH", round(100 * df.etest_called_bh.mean(), 2), n=84,
        plan="3.6")
    def calls_of(c):
        return set(map(tuple, df.loc[df[c], ["cell_type", "perturbation"]].values))
    P, E = calls_of("pertscan_called"), calls_of("etest_called_bh")
    for a, b, la, lb in [(E, P, "E-test BH", "PertScan"),
                         (calls_of("etest_hvggenes_called_bh"), P, "E-test HVG space BH",
                          "PertScan"),
                         (E, calls_of("sharedpca50_energy_called"), "E-test BH",
                          "shared-PCA energy 50 PCs"),
                         (calls_of("sharedpca50_energy_called"), P, "shared-PCA energy 50 PCs",
                          "PertScan"),
                         (E, calls_of("sharedpca100tx_energy_called"), "E-test BH",
                          "shared-PCA energy 100 PCs tx"),
                         (calls_of("sharedpca100tx_energy_called"), P,
                          "shared-PCA energy 100 PCs tx", "PertScan"),
                         (calls_of("pertscan_gs05_called"), P, "PertScan gene-s0 5 (run D)",
                          "PertScan")]:
        add("call set nested (A subset of B)", f"A = {la}; B = {lb}", str(a <= b),
            note="B - A: " + ("; ".join(f"{ct}|{g}" for ct, g in sorted(b - a)) or "none"))
    missed = sorted(set(map(tuple, df.loc[df.validated & ~df.any_test_called, ["cell_type",
            "perturbation"]].values)))
    add("validated pairs called by no test or variant", "all tests in this package",
        f"{len(missed)}/12",
        note="; ".join(f"{ct}|{g}" for ct, g in missed))
    nv_any = int(df.loc[~df.validated, ["pertscan_called", "etest_called_bh"]].any(axis=1).sum())
    add("non-validated pairs called by either test", "PertScan or E-test BH", f"{nv_any}/72",
        plan="0/72")

    # threshold-free ranking of validated vs not, pooled over the 84 pairs
    y = df["validated"].astype(int).values
    scores = [("PertScan z (published)", df["pertscan_z"].values, "0.99", ".998",
               "pooled z (calibrated per cell type)"),
              ("E-test -log10 p (50 PCs)", -np.log10(df["etest_p"].values), "0.55", ".846",
               "pooled permutation p (calibrated per pair); tied p form one threshold"),
              ("E-test E-distance (50 PCs)", df["etest_edist"].values, None, None,
               "raw E-distance pooled across cell types (scale differs by cell type); sensitivity "
               "only"),
              ("E-test BH q (50 PCs), ranked by -q", -df["etest_q_bh"].values, None, None,
               "sensitivity only"),
              ("E-test HVG gene space -log10 p", -np.log10(df["etest_hvggenes_p"].values), None,
               None, ""),
              ("E-test HVG gene space E-distance", df["etest_hvggenes_edist"].values, None, None,
               "sensitivity only"),
              ("E-test HVG->50 PCs -log10 p", -np.log10(df["etest_hvgpca_p"].values), None, None,
               ""),
              ("Shared-PCA energy 50 PCs z (old)", df["sharedpca50_energy_z"].values, None, None,
               ""),
              ("Shared-PCA L2 50 PCs z (old)", df["sharedpca50_l2_z"].values, None, None, ""),
              ("Shared-PCA energy 100 PCs, target excluded, z",
               df["sharedpca100tx_energy_z"].values, None, None, ""),
              ("Shared-PCA L2 100 PCs, target excluded, z", df["sharedpca100tx_l2_z"].values, None,
               None, ""),
              ("PertScan z, own target blocked, same draws", df["pertscan_tx_z"].values, None, None,
               ""),
              ("PertScan z, gene-s0 5 sensitivity (run D)", df["pertscan_gs05_z"].values, None,
               None, "")]
    for name, s, plan_ap, plan_auc, note in scores:
        add("AP validated vs not (pooled)", name, round(float(average_precision_score(y, s)), 4),
            n=84, plan=plan_ap,
            note=f"chance = 12/84 = {12 / 84:.3f}; " + note)
        add("AUROC validated vs not (pooled)", name, round(float(roc_auc_score(y, s)), 4), n=84,
            plan=plan_auc, note=note)
    for ct in CTS:
        g = df[df.cell_type == ct]
        yy = g["validated"].astype(int).values
        add("AP validated vs not", "PertScan z (published)", round(float(average_precision_score(yy,
                g["pertscan_z"])), 4),
            scope=ct, n=28, note="chance = 4/28")
        add("AP validated vs not", "E-test -log10 p (50 PCs)",
            round(float(average_precision_score(yy, -np.log10(g["etest_p"]))), 4), scope=ct, n=28,
            note="chance = 4/28")
        add("AP validated vs not", "E-test E-distance (50 PCs)",
            round(float(average_precision_score(yy, g["etest_edist"])), 4), scope=ct, n=28,
            note="chance = 4/28")

    # cells per pair: detected vs not detected
    for name, col, plan in [("PertScan", "pertscan_called", ("265", "470")), ("E-test BH",
            "etest_called_bh", None),
                            ("PertScan or E-test BH", None, None)]:
        det = df["pertscan_called"] | df["etest_called_bh"] if col is None else df[col]
        md, mn = float(df.loc[det, "n_cells"].median()), float(df.loc[~det, "n_cells"].median())
        add("median cells per pair, detected", name, md, n=int(det.sum()), plan=plan[0] if plan
            else None)
        add("median cells per pair, not detected", name, mn, n=int((~det).sum()), plan=plan[1]
            if plan else None)
    for ct in CTS:
        g = df[df.cell_type == ct]
        for name, col in [("PertScan", "pertscan_called"), ("E-test BH", "etest_called_bh")]:
            det = g[col]
            add("median cells per pair, detected", name, float(g.loc[det, "n_cells"].median())
                if det.any() else None,
                scope=ct, n=int(det.sum()))
            add("median cells per pair, not detected", name, float(g.loc[~det, "n_cells"].median()),
                scope=ct,
                n=int((~det).sum()))
    for lab, mask in [("validated", df.validated), ("non-validated", ~df.validated)]:
        add("median cells per pair", lab, float(df.loc[mask, "n_cells"].median()),
            n=int(mask.sum()))
    add("cohort cells", "model input (md5 0a15ca52)", 38941,
        note="36,786 perturbed in 84 pairs + 2,155 controls")

    # ranks of validated pairs within their cell type
    for _, r in df[df.validated].iterrows():
        add("within-cell-type rank of validated pair (1 = top of 28)", "PertScan z",
            int(r["rank_pertscan_z"]),
            scope=f"{r.cell_type}|{r.perturbation}")
        add("within-cell-type rank of validated pair (1 = top of 28)", "E-test E-distance",
            int(r["rank_etest_edist"]),
            scope=f"{r.cell_type}|{r.perturbation}")
        add("within-cell-type rank of validated pair (1 = top of 28)",
            "E-test p (ties share the lowest rank)",
            int(r["rank_etest_p"]), scope=f"{r.cell_type}|{r.perturbation}")
    # the best-ranked NON-validated pair per cell type (what a reader sees first among the grey
    # dots)
    for ct in CTS:
        g = df[(df.cell_type == ct) & ~df.validated]
        for name, rc, sc in [("PertScan z", "rank_pertscan_z", "pertscan_z"), ("E-test E-distance",
                "rank_etest_edist",
                                                                               "etest_edist")]:
            r = g.sort_values(rc).iloc[0]
            add("best-ranked non-validated pair (rank of 28)", name, int(r[rc]),
                scope=f"{ct}|{r.perturbation}",
                note=f"statistic {r[sc]:.4g}")
    sm = pd.DataFrame(S)
    sm["n"] = sm["n"].astype("Int64")
    sm["denominator"] = sm["denominator"].astype("Int64")

    # ---- write
    os.makedirs(os.path.join(PKG, "records"), exist_ok=True)
    df.to_csv(os.path.join(PKG, OUTS[0]), sep="\t", index=False, float_format="%.10g")
    lg.to_csv(os.path.join(PKG, OUTS[1]), sep="\t", index=False, float_format="%.10g")
    sm.to_csv(os.path.join(PKG, OUTS[2]), sep="\t", index=False)
    with open(os.path.join(PKG, OUTS[3]), "w") as fh:
        fh.write("\n".join(CHECKS) + "\n")
    print(f"[done] {len(df)} pairs, {len(lg)} long rows, {len(sm)} summary rows, "
          f"{len(CHECKS)} checks passed")


def _decimals(plan):
    s = str(plan)
    return len(s.split(".")[1]) if "." in s else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--record", required=True,
        help="folder holding inputs/ and cluster_outputs/ (layout in the module docstring)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--force", action="store_true", help="replace this script's own outputs")
    a = ap.parse_args()
    main(a.record, a.out, a.force)
