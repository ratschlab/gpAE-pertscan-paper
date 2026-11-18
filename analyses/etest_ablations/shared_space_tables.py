"""Tables of the shared-space ablation on Shi and Santinha (Extended Data Fig. 2a, 2b), from the
outputs of shared_space.py.

Reads --results (pca/santinha/, the Shi runs in --shi-dir, pertscan_l2x/, prep_shi/), the Shi labels
(--labels: significance/pval_df_<cell type>.tsv) and --inputs (the stored 50-PC runs of the
published pipeline, the published Santinha statistics, the pertscan re-run of Santinha with the own
target blocked, and the E-test runs). Writes into --out, among others:
  santinha_main.tsv   validated (of 12) and non-validated (of 72) pairs called, AP and AUROC per
                      method (Extended Data Fig. 2a; the Santinha bars of Extended Data Fig. 2b)
  shi_calls.tsv       calls per cell type and pooled ('all') per method, overlap with the pertscan
                      labels and the E-test, true-negative perturbations called (Extended Data
                      Fig. 2b)

    python -m analyses.etest_ablations.shared_space_tables --inputs spca_inputs \
        --results spca --out spca/summary
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests

Q = 0.05
IN = OUT = SUM = LT = SHI_DIR = None      # set by main()

VAL = {"Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l"}
SHI = {"005 L4-5 IT CTX Glut": ("005_L4_5_IT_CTX_Glut", "005_L4_5_IT_CTX_Glut_q5s0_stats", "L4_5"),
       "052 Pvalb Gaba": ("052_Pvalb_Gaba", "052_Pvalb_Gaba_q5s0_stats", "Pvalb"),
       "151 TH Prkcd Grin2c Glut": ("151_TH_Prkcd_Grin2c_Glut", "TH_Prkcd_q5s0_stats", "TH")}
NEW = {"energy_pca50": "energy, 50 PC, target kept", "l2_pca50": "L2, 50 PC, target kept",
       "energy_pca100": "energy, 100 PC, target kept", "l2_pca100": "L2, 100 PC, target kept",
       "energy_pca100_tx": "energy, 100 PC, own target excluded",
       "l2_pca100_tx": "L2, 100 PC, own target excluded"}


def calls(df, m):
    return set(map(tuple, df.loc[df[f"qval_{m}_sam"] < Q, ["cell_type", "perturbation"]].values))


def etest_bh(path_fmt, cts):
    rows = []
    for ct, key in cts.items():
        d = pd.read_csv(path_fmt.format(key), sep="\t")
        d = d[d.perturbation != "control"].copy()
        d["cell_type"] = ct
        d["q_bh"] = multipletests(d.pvalue, method="fdr_bh")[1]
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def save(df, name):
    df.to_csv(f"{SUM}/{name}.tsv", sep="\t", index=False)
    print(f"\n## {name}\n{df.to_string(index=False)}")


# ============================================================================ Santinha
def santinha():
    p = f"{OUT}/pca/santinha/sam_fdr_df.tsv"
    if not os.path.exists(p):
        print("santinha: no results yet")
        return
    new = pd.read_csv(p, sep="\t")
    old = pd.read_csv(f"{IN}/distance_based_run_stats_santinha/sam_fdr_df.tsv", sep="\t")
    # --- anchor: old 50-PC run vs the same draws re-computed here
    m = new.merge(old, on=["cell_type", "perturbation"], suffixes=("", "_old"))
    rows = []
    for new_m, old_m in (("energy_pca50", "energy_pca"), ("l2_pca50", "l2_pca"), ("l2", "l2")):
        z, zo = m[f"z_{new_m}"], m[f"z_{old_m}" + ("" if new_m != old_m else "_old")]
        nm, nmo = m[f"null_mean_{new_m}"], m[f"null_mean_{old_m}" + ("" if new_m != old_m
                else "_old")]
        ns, nso = m[f"null_std_{new_m}"], m[f"null_std_{old_m}" + ("" if new_m != old_m
                else "_old")]
        q, qo = m[f"qval_{new_m}_sam"], m[f"qval_{old_m}_sam" + ("" if new_m != old_m else "_old")]
        rows.append({"metric (new vs stored)": f"{new_m} vs {old_m}", "arms": len(m),
                     "calls new": int((q < Q).sum()), "calls stored": int((qo < Q).sum()),
                     "identical calls": int(((q < Q) == (qo < Q)).sum()),
                     "max |dz|": float((z - zo).abs().max()),
                     "max rel d null_mean": float(((nm - nmo).abs() / nmo.abs()).max()),
                     "max rel d null_std": float(((ns - nso).abs() / nso.abs()).max()),
                     "max |dq|": float((q - qo).abs().max()),
                     "spearman z": float(z.corr(zo, method="spearman"))})
    save(pd.DataFrame(rows), "santinha_anchor")

    # --- main: validated recovery, ranking, overlaps
    et = etest_bh(IN + "/scperturb_etest_reference_santinha/{}_allgenes/etest_results.tsv",
                  {c: c for c in ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"]})
    drop = pd.read_csv(f"{IN}/santinha_sam_fdr_drop.tsv", sep="\t").rename(
        columns={"cell_types_broad": "cell_type"})
    y = new.perturbation.isin(VAL).astype(int).values
    lab8 = calls(old.assign(), "l2")                   # published PertScan labels (8, target kept)
    lab7 = calls(drop, "l2")                           # pertscan re-run, own target blocked (7)
    e3 = set(map(tuple, et.loc[et.q_bh < Q, ["cell_type", "perturbation"]].values))
    rows = []
    specs = [("PertScan published labels (top-100 L2, target kept)", old, "l2"),
             ("PertScan, same draws, own target blocked", new, "l2_tx"),
             ("old shared PCA energy 50 PC (stored)", old, "energy_pca"),
             ("old shared PCA L2 50 PC (stored)", old, "l2_pca")] + \
            [(f"shared PCA {v}", new, k) for k, v in NEW.items()]
    for name, df, mt in specs:
        c = calls(df, mt)
        d = df.set_index(["cell_type", "perturbation"]).loc[new.set_index(["cell_type",
                "perturbation"]).index]
        rows.append({"method": name, "calls": len(c),
                     "validated recovered (of 12)": sum(p in VAL for _, p in c),
                     "non-validated called (of 72)": sum(p not in VAL for _, p in c),
                     "AP (pooled z, 84 arms)": round(average_precision_score(y, d[f"z_{mt}"]), 3),
                     "AUROC": round(roc_auc_score(y, d[f"z_{mt}"]), 3),
                     "in published PertScan 8": len(c & lab8), "in E-test BH 3": len(c & e3),
                     "called pairs": "; ".join(f"{a[:4]}:{b}" for a, b in sorted(c))})
    me = new.merge(et, on=["cell_type", "perturbation"])
    ye = me.perturbation.isin(VAL).astype(int)
    rows.append({"method": "E-test BH (scPerturb reference, 50 PC, target kept)", "calls": len(e3),
                 "validated recovered (of 12)": sum(p in VAL for _, p in e3),
                 "non-validated called (of 72)": sum(p not in VAL for _, p in e3),
                 "AP (pooled z, 84 arms)": round(average_precision_score(ye, -np.log10(me.pvalue)),
                                                 3),
                 "AUROC": round(roc_auc_score(ye, -np.log10(me.pvalue)), 3),
                 "in published PertScan 8": len(e3 & lab8), "in E-test BH 3": len(e3),
                 "called pairs": "; ".join(f"{a[:4]}:{b}" for a, b in sorted(e3))})
    save(pd.DataFrame(rows), "santinha_main")
    print(
            f"(pertscan re-run with gene-level s0 5 and its own draws, own target blocked: "
            f"{len(lab7)} calls)")


# ============================================================================ Shi
def shi():
    parts = []
    for ct, (slug, _, _) in SHI.items():
        p = f"{OUT}/{SHI_DIR}/{slug}/sam_fdr_df.tsv"
        if os.path.exists(p):
            parts.append(pd.read_csv(p, sep="\t"))
    if not parts:
        print("shi: no results yet")
        return
    new = pd.concat(parts, ignore_index=True)
    have = sorted(set(new.cell_type))
    lab = pd.concat([pd.read_csv(f"{LT}/shi/significance/pval_df_{SHI[c][0]}.tsv", sep="\t")
                     for c in have], ignore_index=True)
    old = pd.concat([pd.read_csv(
            f"{IN}/distance_based_run_stats_2_original/{SHI[c][1]}/energypca50_sam_fdr_df.tsv",
                                 sep="\t") for c in have], ignore_index=True)
    et = etest_bh(IN + "/scperturb_etest_reference_perturbai/{}/etest_results.tsv",
                  {c: SHI[c][2] for c in have})
    key = ["cell_type", "perturbation"]
    full = new.merge(lab[key + ["qval_l2_sam"]].rename(columns={"qval_l2_sam": "q_label"}),
                     on=key) \
              .merge(old[key + ["qval_energy_pca_sam", "qval_l2_pca_sam", "z_energy_pca",
                                "z_l2_pca"]], on=key) \
              .merge(et[key + ["q_bh", "pvalue"]], on=key)
    assert len(full) == len(new) == len(lab), (len(full), len(new), len(lab))
    full["nontargeting"] = full.perturbation.str.startswith("Safe_target")

    # --- statistical anchor: 50-PC target-kept on pertscan draws vs the stored old run
    rows = []
    for ct in have + ["all"]:
        d = full if ct == "all" else full[full.cell_type == ct]
        for nm, om in (("energy_pca50", "energy_pca"), ("l2_pca50", "l2_pca")):
            a, b = d[f"qval_{nm}_sam"] < Q, d[f"qval_{om}_sam"] < Q
            rows.append({"cell_type": ct, "metric": nm, "calls new": int(a.sum()),
                         "calls stored (old run)": int(b.sum()),
                         "both": int((a & b).sum()), "new only": int((a & ~b).sum()),
                         "stored only": int((~a & b).sum()),
                         "spearman z": round(d[f"z_{nm}"].corr(d[f"z_{om}"], method="spearman"),
                                             4)})
    save(pd.DataFrame(rows), "shi_anchor_50pc")

    # --- calls per metric, overlaps, non-targeting elements tested as perturbations
    rows = []
    lab_set = set(map(tuple, full.loc[full.q_label < Q, key].values))
    e_set = set(map(tuple, full.loc[full.q_bh < Q, key].values))
    for ct in have + ["all"]:
        d = full if ct == "all" else full[full.cell_type == ct]
        N, n0 = len(d), int(d.nontargeting.sum())
        for name, col in [("PertScan labels (410 set)", "q_label"), ("E-test BH (target kept)",
                "q_bh"),
                          ("old stored run: energy, 50 PC, target kept", "qval_energy_pca_sam"),
                          ("old stored run: L2, 50 PC, target kept", "qval_l2_pca_sam")] + \
                         [(v, f"qval_{k}_sam") for k, v in NEW.items()]:
            c = d[col] < Q
            R = int(c.sum())
            s = set(map(tuple, d.loc[c, key].values))
            rows.append({"cell_type": ct, "method": name, "calls": R,
                         "in PertScan labels": len(s & lab_set), "in E-test BH": len(s & e_set),
                         "nontargeting called": int((c & d.nontargeting).sum()), "nontargeting": n0,
                         "expected null calls (q*R*n0/N)": round(Q * R * n0 / N, 2)})
    save(pd.DataFrame(rows), "shi_calls")

    # --- old Fig 2b-style Venn: PertScan / shared PCA / E-test
    for pm in ("energy_pca100_tx", "l2_pca100_tx", "energy_pca50"):
        a = full.q_label < Q
        b = full[f"qval_{pm}_sam"] < Q
        c = full.q_bh < Q
        reg = []
        for pa in (1, 0):
            for pb in (1, 0):
                for pc in (1, 0):
                    if pa == pb == pc == 0:
                        continue
                    msk = (a == bool(pa)) & (b == bool(pb)) & (c == bool(pc))
                    reg.append({"PertScan": pa, f"shared PCA ({pm})": pb, "E-test BH": pc,
                                "pairs": int(msk.sum()),
                                "examples": ", ".join(full.loc[msk, "perturbation"].head(6))})
        save(pd.DataFrame(reg), f"shi_venn_{pm}")

    # --- what the exclusion did (100 PC kept -> excluded)
    diag = pd.concat([pd.read_csv(f"{OUT}/{SHI_DIR}/{SHI[c][0]}/arms_diagnostics.tsv", sep="\t")
                      for c in have])
    x = full.merge(diag[key + ["target_present", "target_share_top_k", "angle_to_inclusive"]],
                   on=key)
    rows = []
    for m in ("energy", "l2"):
        k, e = x[f"qval_{m}_pca100_sam"] < Q, x[f"qval_{m}_pca100_tx_sam"] < Q
        rows.append({"metric": m, "kept": int(k.sum()), "excluded": int(e.sum()), "lost": int((k
                & ~e).sum()),
                     "gained": int((~k & e).sum()),
                     "lost: median target share in top-100 PCs": round(x.loc[k & ~e,
                             "target_share_top_k"].median(), 4),
                     "all tested: median target share": round(x.target_share_top_k.median(), 4),
                     "spearman z kept vs excluded": round(x[f"z_{m}_pca100"].corr(x[
                             f"z_{m}_pca100_tx"], method="spearman"), 4)})
    save(pd.DataFrame(rows), "shi_exclusion_effect")
    full.to_csv(f"{SUM}/shi_per_arm.tsv", sep="\t", index=False)


def diagnostics():
    rows = []
    for top in ("pca", "pca_v2"):
      for d in sorted(os.listdir(f"{OUT}/{top}")) if os.path.isdir(f"{OUT}/{top}") else []:
        for root, _, files in os.walk(f"{OUT}/{top}/{d}"):
            if "arms_diagnostics.tsv" not in files:
                continue
            g = pd.read_csv(f"{root}/arms_diagnostics.tsv", sep="\t")
            v = pd.read_csv(f"{root}/validation_exact_eigh.tsv", sep="\t")
            c = pd.read_csv(f"{root}/dcor_check.tsv", sep="\t")
            meta = json.load(open(f"{root}/run_meta.json"))
            rows.append({"run": os.path.relpath(root, OUT), "arms": len(g),
                         "target in var_names": int(g.target_present.sum()),
                         "max residual (rel.)": g.residual_rel.max(),
                         "interlacing ok": bool(g.interlace_ok.dropna().all()),
                         "max angle fast vs exact eigh": v.max_angle_fast_vs_exact.max() if len(v)
                         else np.nan,
                         "max rel diff obs energy fast vs exact": (
                             (v.energy_obs_fast
                              - v.energy_obs_exact).abs() / v.energy_obs_exact.abs()).max()
                              if len(v) else np.nan,
                         "max rel diff ours vs dcor": c.rel_diff.max(),
                         "median target share in top-100": round(g.target_share_top_k.median(), 4),
                         "max target share in top-100": round(g.target_share_top_k.max(), 4),
                         "median M / J": f"{g.M.median():.0f} / {g.J.median():.0f}",
                         "minutes": round(meta["seconds"] / 60, 1)})
    if rows:
        save(pd.DataFrame(rows), "basis_diagnostics")
    chk = []
    for slug, *_ in SHI.values():
        p = f"{OUT}/pertscan_l2x/{slug}/label_check.json"
        if os.path.exists(p):
            chk.append(json.load(open(p)))
    if chk:
        save(pd.DataFrame(chk), "shi_label_rederivation")


def main():
    global IN, OUT, SUM, LT, SHI_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="the stored runs (see the module docstring)")
    ap.add_argument("--results", required=True, help="outputs of shared_space.py")
    ap.add_argument("--labels", default="labels/tables", help="the label tables")
    ap.add_argument("--shi-dir", default="pca_v2/shi",
                    help="the Shi runs inside --results (one folder per cell type)")
    ap.add_argument("--out", required=True, help="output folder of the tables")
    a = ap.parse_args()
    IN, OUT, SUM, LT, SHI_DIR = a.inputs, a.results, a.out, a.labels, a.shi_dir
    os.makedirs(SUM, exist_ok=True)
    santinha()
    shi()
    diagnostics()


if __name__ == "__main__":
    main()
