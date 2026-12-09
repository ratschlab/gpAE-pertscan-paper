"""Source data of Fig. 2c: the share of each call group's perturbations with independent support,
and the growth numbers of the text next to it.

Technical evidence is replication in data the call did not use. Two genome-wide signatures of a pair
(the Welch t of every gene, own target removed; in Replogle essential also the genes pertscan left
out) are measured on disjoint data: two disjoint sets of
the pair's guides, each against its own half of the controls (held-out guide: Shi, Frangieh;
`guide_split.py`), or the two held-out halves of its cells, each against its own controls (held-out
half of cells: Shi, Replogle essential; `half_agreement.py`). A pair replicates when the Pearson r
of its two signatures exceeds the 95th percentile of the not-detected pairs' r (so not-detected
pairs sit at 5% by construction). Biological evidence: the perturbed gene shares a protein complex
with a gene that both tests call in the same cell type (Shi, Replogle genome-wide; `complex_map.py`,
`genome_wide_complex_partners.py`), or the perturbation has a strong growth defect (gamma < -0.2) in
the independent growth screen (Replogle essential). Shares carry Wilson 95% intervals; groups with
fewer than 5 pairs are marked as not shown.

Reads only the files listed in inputs.tsv; writes fig2c_evidence.tsv and text_numbers.tsv into
--out-dir.

    python -m analyses.call_evidence.summarise --inputs <deposit root> --out-dir out
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from analyses.common.deposit import Inputs
from analyses.pertscan_vs_etest.calls import ALLGENE_KEY, MASTER_FILE, apply_allgene

HERE = Path(__file__).resolve().parent
DEP = "analyses/call_evidence"
MASTER = "analyses/pertscan_vs_etest/master"
ETEST_DIR = {"Shi": "scores/shi/etest", "Frangieh": "scores/frangieh/etest",
             "K562": "scores/replogle_essential/etest"}
GW_COMPLEX = f"{DEP}/replogle_genome_wide/fig2c_genome_wide_complex_pairs_ge76.tsv"
GW_AUC = f"{DEP}/replogle_genome_wide/growth_group_auc_check.tsv"
GW_SHARES = f"{DEP}/replogle_genome_wide/growth_shares_fig2c_style.tsv"
SHI_COMPLEX = f"{DEP}/complex/complex_partner_pairs_scripted.tsv"

DISPLAY = {"Shi": "Shi", "Frangieh": "Frangieh", "K562": "Replogle essential",
           "Replogle genome-wide": "Replogle genome-wide"}
GROUPS = [("PS_only", "PertScan only"), ("both", "both"), ("ET_only", "E-test only"),
          ("neither", "not detected"), ("control arm", "true-negative perturbations")]
CAT2GRP = {"both": "both", "PertScan-only": "PS_only", "E-test-only": "ET_only",
           "neither": "neither"}
MIN_N = 5                                  # groups with fewer pairs are not drawn
REPLICATION_PERCENTILE = 95                # of the not-detected pairs' r
GROWTH = "growth_strong_defect_gamma_lt_m0.2"
COMPLEX_SET = "mouse + human"              # the complex set of Fig. 2c ("mouse": sensitivity)
SHI_CT = {"L4-5 IT": "005 L4-5 IT CTX Glut", "Pvalb": "052 Pvalb Gaba",
          "TH": "151 TH Prkcd Grin2c Glut"}
BLOCKS = [("technical evidence",
           [("Shi", "held-out guide", f"{DEP}/pairs/guide_split_replication_splitctrl.tsv"),
            ("Frangieh", "held-out guide", f"{DEP}/pairs/guide_split_frangieh_splitctrl.tsv"),
            ("Shi", "held-out half of cells", f"{DEP}/pairs/half_agreement_shi.tsv"),
            ("K562", "held-out half of cells", f"{DEP}/pairs/half_agreement_k562.tsv")]),
          ("biological evidence",
           [("Shi", "complex partner called", "complex"),
            ("K562", "strong growth defect", "growth"),
            ("Replogle genome-wide", "complex partner called", "genome-wide complex")])]


def master_groups(inp, ds):
    """Pairs with at least 76 cells and their group: the call group of the all-gene E-test, or
    'control arm' for the true-negative perturbations."""
    m = pd.read_csv(inp.path(f"{MASTER}/{MASTER_FILE[ds]}"), sep="\t", low_memory=False)
    a = pd.read_csv(inp.path(f"{ETEST_DIR[ds]}/etest_allgene_{ALLGENE_KEY[ds]}_50pc.tsv"), sep="\t",
                    low_memory=False)
    m = apply_allgene(ds, m, a)
    m = m[m.retained_ge76.astype(bool)].copy()
    m["grp"] = np.where(m.nontargeting.astype(bool), "control arm", m.category.map(CAT2GRP))
    ct = m.partition_label if ds == "Shi" else m.partition
    return m.assign(ct=ct.astype(str), pert=m.arm.astype(str))


def replication_counts(inp, ds, rel, groups):
    """Replicated pairs per group: r_all above the 95th percentile of the not-detected pairs."""
    d = pd.read_csv(inp.path(rel), sep="\t", dtype={"cell_type": str, "perturbation": str})
    g = groups[ds].set_index(["ct", "pert"]).grp
    want = g.reindex(pd.MultiIndex.from_arrays([d.cell_type, d.perturbation])).to_numpy()
    assert (want == d.grp.to_numpy()).all(), f"{rel}: groups differ from the master table"
    d = d[d.status == "ok"]
    thr = np.percentile(d[d.grp == "neither"].r_all, REPLICATION_PERCENTILE)
    return {k: (int((q.r_all > thr).sum()), len(q)) for k, q in d.groupby("grp")}, thr


def complex_counts(inp, groups):
    """Shi: pairs with a complex partner that both tests call in the same cell type, per group."""
    d = pd.read_csv(inp.path(SHI_COMPLEX), sep="\t", dtype=str, keep_default_na=False)
    d = d[d.complex_set == COMPLEX_SET].copy()
    m = groups["Shi"]
    g = m.set_index(["ct", "pert"]).grp
    d["ct_full"] = d.cell_type.map(SHI_CT)
    want = g.reindex(pd.MultiIndex.from_arrays([d.ct_full, d.gene])).to_numpy()
    assert (want == d.group.to_numpy()).all(), "complex pairs: groups differ from the master table"
    both = set(zip(m[m.grp == "both"].ct, m[m.grp == "both"].pert))
    for r in d.itertuples(index=False):      # every listed partner is a call of both tests there
        for a in filter(None, r.anchor_partners.split(",")):
            assert (r.ct_full, a) in both and a != r.gene, (r.cell_type, r.gene, a)
    d["support"] = d.anchor_partners != ""
    return {k: (int(q.support.sum()), len(q)) for k, q in d.groupby("group")}


def genome_wide_complex_counts(inp):
    d = pd.read_csv(inp.path(GW_COMPLEX), sep="\t", dtype=str, keep_default_na=False)
    d["support"] = d.anchor_partners != ""
    return {k: (int(q.support.sum()), len(q)) for k, q in d.groupby("group")}


def growth_counts(groups):
    """Replogle essential: perturbations with a strong growth defect per group, among those with a
    growth measurement (true negatives excluded)."""
    m = groups["K562"]
    m = m[m[GROWTH].notna() & (m.grp != "control arm")]
    return {k: (int(q[GROWTH].astype(bool).sum()), len(q)) for k, q in m.groupby("grp")}


def evidence_table(inp):
    groups = {ds: master_groups(inp, ds) for ds in ("Shi", "Frangieh", "K562")}
    rec = []
    for block, rows in BLOCKS:
        for ds, measure, src in rows:
            thr = np.nan
            if src == "complex":
                cnt = complex_counts(inp, groups)
            elif src == "growth":
                cnt = growth_counts(groups)
            elif src == "genome-wide complex":
                cnt = genome_wide_complex_counts(inp)
            else:
                cnt, thr = replication_counts(inp, ds, src, groups)
            for key, label in GROUPS:
                if key not in cnt:
                    continue
                k, n = cnt[key]
                lo, hi = proportion_confint(k, n, method="wilson")
                rec.append(dict(block=block, dataset=DISPLAY[ds], measure=measure, group=label, k=k,
                                n=n, share=k / n, ci_low=lo, ci_high=hi, shown=n >= MIN_N,
                                threshold_r=thr))
    return pd.DataFrame(rec)


def text_numbers(t, inp):
    rows = []

    def add(quantity, value):
        rows.append(dict(item="Fig. 2c", quantity=quantity, value=value))

    tech = t[(t.block == "technical evidence") & t.shown]
    for group, lab in (("PertScan only", "pertscan-only calls"), ("both", "calls of both tests"),
                       ("true-negative perturbations", "true-negative perturbations")):
        s = tech[tech.group == group].share
        add(f"replicated {lab}, smallest share over the technical rows", s.min())
        add(f"replicated {lab}, largest share over the technical rows", s.max())
    for ds, measure in (("Shi", "complex partner called"), ("Replogle essential",
                                                            "strong growth defect")):
        s = t[(t.dataset == ds) & (t.measure == measure)].set_index("group").share
        for group in s.index:
            add(f"{ds}, {measure}: share of {group}", s[group])
    auc = pd.read_csv(inp.path(GW_AUC), sep="\t")
    auc = auc[(auc.endpoint == "companion") & (auc.null == "full")].set_index("comparison")
    for comp, lab in (("PS_only vs ND", "pertscan-only"), ("ET_only vs ND", "E-test-only")):
        r = auc.loc[comp]
        add(f"Replogle genome-wide: depletion AUC of {lab} calls against not-detected",
            r.AUC_depletion)
        add(f"Replogle genome-wide: depletion AUC of {lab} calls, 95% interval, lower", r.boot95_lo)
        add(f"Replogle genome-wide: depletion AUC of {lab} calls, 95% interval, upper", r.boot95_hi)
    sh = pd.read_csv(inp.path(GW_SHARES), sep="\t")
    sh = sh[sh.source.str.startswith("eLife companion") & (sh.grouping == "grp_full")
            & (sh.universe == "Replogle genome-wide gene arms >=40 cells")].set_index("group")
    for grp, lab in (("PS_only", "pertscan-only"), ("ET_only", "E-test-only")):
        r = sh.loc[grp]
        add(f"Replogle genome-wide: {lab} calls with a strong growth defect", int(r.strong))
        add(f"Replogle genome-wide: {lab} calls with a growth measurement", int(r.n))
    return pd.DataFrame(rows, dtype=object)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    os.makedirs(a.out_dir, exist_ok=True)
    t = evidence_table(inp)
    for name, df in (("fig2c_evidence.tsv", t), ("text_numbers.tsv", text_numbers(t, inp))):
        df.to_csv(os.path.join(a.out_dir, name), sep="\t", index=False)
        print(f"[summarise] {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
