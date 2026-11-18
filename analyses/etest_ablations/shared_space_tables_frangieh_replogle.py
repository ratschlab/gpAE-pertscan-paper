"""Tables of the shared-space ablation on Frangieh and Replogle essential (Extended Data Fig. 2b),
in the layout of the Shi table, from the outputs of shared_space.py --mode prep.

Reads <results>/pca/<dataset>/<partition>/{sam_fdr_df,arms_diagnostics,validation_exact_eigh,
dcor_check}.tsv and run_meta.json, the master tables (pertscan labels, the E-test at 50 PCs,
true-negative perturbations) and the E-test tables at 100 PCs. Writes into --results:
  summary_calls.tsv      dataset x partition (and 'all') x method: calls, in the pertscan labels, in
                         the E-test (BH, 50 PCs), true negatives called, true negatives, expected
                         true-negative calls (q R n0 / N per partition, summed)
  per_arm_<ds>.tsv       z and SAM q of every metric per perturbation, with the master's calls
  diagnostics.tsv        basis residuals, interlacing, exclusion sets, fast-against-exact angles
  exclusion_effect.tsv   100 PCs: own target kept against the exclusion set deleted
Refuses to write over an existing summary unless --force.

    python -m analyses.etest_ablations.shared_space_tables_frangieh_replogle --results spca \
        --master-dir master --etest-dir etest/allgene
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

RES = FIG2 = ALLG = None      # set by main()
DS = {"frangieh": ("Frangieh", "frangieh", ["IFNg", "coculture", "untreated"]),
      "replogle": ("Replogle", "k562", ["K562"])}
METRICS = [("energy_pca50", "energy, 50 PC, target kept"), ("l2_pca50", "L2, 50 PC, target kept"),
           ("energy_pca100", "energy, 100 PC, target kept"), ("l2_pca100",
                                                              "L2, 100 PC, target kept"),
           ("energy_pca100_tx", "energy, 100 PC, exclusion set deleted"),
           ("l2_pca100_tx", "L2, 100 PC, exclusion set deleted")]


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def main():
    global RES, FIG2, ALLG
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", required=True, help="outputs of shared_space.py (pca/<dataset>/)")
    ap.add_argument("--master-dir", required=True, help="folder of master_<dataset>.tsv")
    ap.add_argument("--etest-dir", required=True,
                    help="folder of etest_allgene_<dataset>_100pc.tsv")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(DS),
                    help="subset (e.g. a first look at frangieh)")
    ap.add_argument("--out-suffix", default="",
                    help="e.g. _frangieh_only for a partial look (never the final names)")
    a = ap.parse_args()
    RES, FIG2, ALLG = a.results, a.master_dir, a.etest_dir
    sfx = a.out_suffix
    if set(a.datasets) != set(DS) and not sfx:
        raise SystemExit(
                "a dataset subset needs --out-suffix (the final file names are for both datasets)")
    out_sum = os.path.join(RES, f"summary_calls{sfx}.tsv")
    if os.path.exists(out_sum) and not a.force:
        raise SystemExit(f"refusing to overwrite {out_sum} (use --force)")
    rows, diags, exc = [], [], []
    for ds, (name, mkey, parts) in DS.items():
        if ds not in a.datasets:
            continue
        m = pd.read_csv(os.path.join(FIG2, f"master_{mkey}.tsv"), sep="\t")
        e100 = pd.read_csv(os.path.join(ALLG, f"etest_allgene_{mkey}_100pc.tsv"), sep="\t")
        m = m.merge(e100[["partition", "arm",
                          "etest_call_bh"]].rename(columns={"etest_call_bh": "etest100_call_bh"}),
                    on=["partition", "arm"], how="left", validate="1:1")
        per = []
        for p in parts:
            d = os.path.join(RES, "pca", ds, slug(p))
            s = pd.read_csv(os.path.join(d, "sam_fdr_df.tsv"), sep="\t")
            # 'full_data' tag
            s = s.rename(columns={"cell_type": "partition",
                                  "perturbation": "arm"}).drop(columns="n_cells")
            assert set(s.partition) == {p}, (ds, p)
            per.append(s)
            dg = pd.read_csv(os.path.join(d, "arms_diagnostics.tsv"), sep="\t")
            va = pd.read_csv(os.path.join(d, "validation_exact_eigh.tsv"), sep="\t")
            dc = pd.read_csv(os.path.join(d, "dcor_check.tsv"), sep="\t")
            meta = json.load(open(os.path.join(d, "run_meta.json")))
            nex = dg.n_excluded if "n_excluded" in dg else pd.Series(0, index=dg.index)
            diags.append(dict(dataset=name, partition=p, arms=len(dg), arms_excluding_1=int((nex
                    == 1).sum()),
                              arms_excluding_2plus=int((nex >= 2).sum()), arms_excluding_0=int((nex
                                      == 0).sum()),
                              max_residual_rel=float(dg.residual_rel.max()),
                              all_interlace_ok=bool(dg.interlace_ok.dropna().astype(bool).all()),
                              all_rows_S_zero=bool(dg.get("rows_S_zero",
                                                          pd.Series([True])).dropna().astype(
                                                                  bool).all()),
                              median_target_share_top100=float(dg.target_share_top_k.median()),
                              max_target_share_top100=float(dg.target_share_top_k.max()),
                              validation_max_angle=float(va.max_angle_fast_vs_exact.max())
                              if len(va) else np.nan,
                              validation_max_rel_eig_diff=float(va.max_rel_eig_diff.max())
                              if len(va) else np.nan,
                              dcor_max_rel_diff=float(dc.rel_diff.max()),
                              seconds_merge=meta.get("seconds"),
                              n_cells=meta.get("n_cells")))
        s = pd.concat(per, ignore_index=True)
        mm = m.merge(s, on=["partition", "arm"], how="left", validate="1:1", indicator=True)
        assert (mm["_merge"]
                == "both").all(), f"{name}: arms differ between the label master and the run"
        assert len(s) == len(m), (name, len(s), len(m))
        mm = mm.drop(columns="_merge")
        null = mm.nontargeting.astype(str) == "True"
        keep_cols = ["dataset", "partition", "arm", "nontargeting", "n_cells", "pertscan_q",
                     "pertscan_call",
                     "etest_q_bh", "etest_call_bh", "etest100_call_bh", "category"]
        cols = keep_cols + [c for c in s.columns if c.startswith(("z_", "qval_", "null_mean_",
                "null_std_"))]
        mm[cols].to_csv(os.path.join(RES, f"per_arm_{ds}{sfx}.tsv"), sep="\t", index=False)
        methods = [("PertScan labels", mm.pertscan_q < .05), ("E-test BH, 50 PCs (target kept)",
                                                              mm.etest_call_bh.astype(bool)),
                   ("E-test BH, 100 PCs (target kept)", mm.etest100_call_bh.astype(bool))]
        methods += [(lab, mm[f"qval_{k}_sam"] < .05) for k, lab in METRICS]
        for p in parts + ["all"]:
            sel = (mm.partition == p) if p != "all" else pd.Series(True, index=mm.index)
            for lab, call in methods:
                c = call & sel
                R = int(c.sum())
                if p != "all":
                    N, n0 = int(sel.sum()), int((sel & null).sum())
                    expn = 0.05 * R * n0 / N
                else:
                    expn = sum(0.05 * int((call & (mm.partition == q)).sum()) * int(((mm.partition
                            == q) & null).sum())
                               / int((mm.partition == q).sum()) for q in parts)
                rows.append(dict(dataset=name, partition=p, method=lab, calls=R,
                                 in_pertscan_labels=int((c & (mm.pertscan_q < .05)).sum()),
                                 in_etest_bh_50=int((c & mm.etest_call_bh.astype(bool)).sum()),
                                 nontargeting_called=int((c & null).sum()),
                                 nontargeting=int((sel & null).sum()),
                                 expected_null_calls=round(expn, 2)))
        kept, tx = mm["qval_energy_pca100_sam"] < .05, mm["qval_energy_pca100_tx_sam"] < .05
        kl, tl = mm["qval_l2_pca100_sam"] < .05, mm["qval_l2_pca100_tx_sam"] < .05
        exc.append(dict(dataset=name, energy_kept=int(kept.sum()), energy_excluded=int(tx.sum()),
                        energy_lost=";".join(mm.loc[kept & ~tx, "arm"]),
                        energy_gained=";".join(mm.loc[~kept & tx, "arm"]),
                        l2_kept=int(kl.sum()), l2_excluded=int(tl.sum()),
                        l2_lost=";".join(mm.loc[kl & ~tl, "arm"]), l2_gained=";".join(mm.loc[~kl
                                & tl, "arm"]),
                        spearman_z_energy_kept_vs_excluded=float(mm["z_energy_pca100"].corr(mm[
                                "z_energy_pca100_tx"], method="spearman"))))
    pd.DataFrame(rows).to_csv(out_sum, sep="\t", index=False)
    pd.DataFrame(diags).to_csv(os.path.join(RES, f"diagnostics{sfx}.tsv"), sep="\t", index=False)
    pd.DataFrame(exc).to_csv(os.path.join(RES, f"exclusion_effect{sfx}.tsv"), sep="\t", index=False)
    s = pd.DataFrame(rows)
    print(s[s.partition == "all"].to_string(index=False))
    print(pd.DataFrame(diags).to_string(index=False))
    print(pd.DataFrame(exc).to_string(index=False))


if __name__ == "__main__":
    main()
