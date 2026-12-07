"""Source-data tables of Fig. 1d, Fig. 2a, 2b and 2d, Extended Data Fig. 1e, the pertscan and E-test
calls of Extended Data Fig. 2b, Extended Data Fig. 2d, the call groups of Fig. 2c and Extended Data
Fig. 2c, the Wilcoxon labels of Supplementary Table 10 and the real screens of Supplementary
Note 1: pertscan against the scPerturb E-test on the five datasets.

Reads only the files listed in inputs.tsv: the master tables and two panel tables of
`build_tables.py`, the E-test tables on 50 and 100 PCs of all genes (`baselines/etest/`), the
annotated table of Replogle genome-wide (`annotate_genome_wide.py`) with its DEG counts, tiers and
true-negative calibration (`genome_wide_calls.py`), the Santinha pair table of
`build_santinha_pairs.py` and the held-out-half tables of `call_evidence`. Writes one table per
paper item into --out-dir, plus `text_numbers.tsv` with the numbers printed in the text.

    python -m analyses.pertscan_vs_etest.summarise --inputs <deposit root> --out-dir out
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from analyses.common.deposit import Inputs
from analyses.pertscan_vs_etest import build_tables as B
from analyses.pertscan_vs_etest import same_false_calls as SN1
from analyses.pertscan_vs_etest.calls import (ALLGENE_KEY, CATS, DATASETS, DISPLAY, GENOME_WIDE,
                                              MASTER_FILE, apply_allgene, deg_row,
                                              genome_wide_table)

HERE = Path(__file__).resolve().parent
DEP = "analyses/pertscan_vs_etest"
MASTER = f"{DEP}/master"
ETEST_DIR = {"Shi": "scores/shi/etest", "Santinha": "scores/santinha/etest",
             "Frangieh": "scores/frangieh/etest", "K562": "scores/replogle_essential/etest"}
GW_ANNOTATED = f"{DEP}/replogle_genome_wide/all_arms_rescored.tsv.gz"
GW_NTC = f"{DEP}/replogle_genome_wide/ntc_calibration.tsv"
GW_DEG = "labels/tables/replogle_genome_wide/deg_counts.tsv"
GW_TIERS = "labels/tables/replogle_genome_wide/tiers_detail.csv"
PANEL_D1 = f"{DEP}/panels/panel_d1_external_recall.tsv"
PANEL_D2 = f"{DEP}/panels/panel_d2_nontargeting.tsv"
SANTINHA_PAIRS = f"{DEP}/santinha/fig1e_santinha_pairs.tsv"

DS5 = DATASETS + [GENOME_WIDE]
VENN_ORDER = ["PertScan-only", "both", "E-test-only"]               # Fig. 2a, left to right
ROW_CATS = ["PertScan-only", "both", "E-test-only", "neither"]      # Fig. 2b, top to bottom
VIOLIN_MIN_N = 10                   # Fig. 2b: a group's density is drawn from 10 perturbations on
KDE_POINTS = 300                    # points of each density curve, over the group's range
SANTINHA_CELL_TYPES = ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"]
VALIDATED = ["Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l"]
# Extended Data Fig. 1e: the partitions drawn, in drawing order (master `partition` values)
ED1E_PARTITIONS = {"Shi": ["L4-5 IT CTX Glut", "Pvalb Gaba", "TH Prkcd Grin2c Glut"],
                   "Santinha": SANTINHA_CELL_TYPES,
                   "Frangieh": ["untreated", "IFNg", "coculture"], "K562": []}
# Extended Data Fig. 2d: the external positives of each dataset (rows of panel_d1)
RECALL_ENDPOINTS = [
    ("Santinha", "arrayed validation", "all 84 pairs"),
    ("Frangieh", "day-14 vs day-7 fitness", "all tested untreated gene arms in Suppl. Table 2a"),
    ("K562", "eLife 81856 day 8-20 growth; strong growth defect",
     "all tested arms with a matched gamma")]
SANTINHA_ENDPOINT = "arrayed validation (Dgcr8/Dgcr14/Ufd1l/Gnb1l x 3 cell types)"
# Fig. 2d: the rows of the Replogle genome-wide calibration table that give its two tests
GW_NTC_METHOD = {"PertScan": "PertScan full null", "E-test": "E-test (BH, target kept; rerun)"}
TRUE_NEGATIVE_DATASETS = ["Shi", "Frangieh", "K562", GENOME_WIDE]


def read(inp, rel, **kw):
    return pd.read_csv(inp.path(rel), sep="\t", **kw)


def allgene(inp, ds, n_pcs):
    return read(inp, f"{ETEST_DIR[ds]}/etest_allgene_{ALLGENE_KEY[ds]}_{n_pcs}pc.tsv",
                low_memory=False)


def load_masters(inp):
    """The four master tables as stored (`raw`) and with the all-gene 50-PC E-test (`main`)."""
    raw, main = {}, {}
    for ds in DATASETS:
        raw[ds] = read(inp, f"{MASTER}/{MASTER_FILE[ds]}", low_memory=False)
        main[ds] = apply_allgene(ds, raw[ds], allgene(inp, ds, 50))
    return raw, main


def genome_wide(inp):
    ann = pd.read_csv(inp.path(GW_ANNOTATED), sep="\t")
    return ann, genome_wide_table(ann, read(inp, GW_DEG))


def partition_of(ds, m):
    """The partition names of the label tables: Shi's cell types with their taxonomy numbers."""
    return (m.partition_label if ds == "Shi" else m.partition).astype(str)


# ----------------------------------------------------------------------------- Fig. 1d
def fig1d(inp):
    """The 84 Santinha pairs: cells, pertscan z and q (published labels), the E-test on 50 PCs of
    all genes, and the arrayed-validated pairs."""
    d = read(inp, SANTINHA_PAIRS)
    a = allgene(inp, "Santinha", 50)
    assert (a.pca_genes == "all").all() and (a.n_pcs == 50).all() and len(a) == 84
    a = a.rename(columns={"partition": "cell_type", "arm": "perturbation"})
    d = d.merge(a[["cell_type", "perturbation", "etest_edist", "etest_p", "etest_q_bh"]],
                on=["cell_type", "perturbation"], how="left", suffixes=("_hvg", ""))
    assert d.etest_q_bh.notna().all()
    assert len(d) == 84 and set(d.cell_type) == set(SANTINHA_CELL_TYPES)
    assert d.groupby("cell_type").size().eq(28).all()
    assert set(d.loc[d.validated, "perturbation"]) == set(VALIDATED) and d.validated.sum() == 12
    assert (d.pertscan_called == (d.pertscan_q < 0.05)).all()
    return pd.DataFrame(dict(
        cell_type=d.cell_type, perturbation=d.perturbation, validated=d.validated.astype(bool),
        n_cells=d.n_cells, pertscan_z=d.pertscan_z, pertscan_q=d.pertscan_q,
        pertscan_called=d.pertscan_q < 0.05, etest_edist=d.etest_edist, etest_p=d.etest_p,
        etest_q=d.etest_q_bh, etest_called=d.etest_q_bh < 0.05))


# ----------------------------------------------------------------------------- Fig. 2a
def calls_and_groups(main, gw):
    """Per dataset: perturbations tested, calls of each test and the size of each call group."""
    out = {}
    for ds in DS5:
        m = gw if ds == GENOME_WIDE else main[ds]
        vc = m.category.value_counts()
        out[ds] = dict(n_tested=len(m), pertscan=int(m.pertscan_call.astype(bool).sum()),
                       etest=int(m.etest_call_bh.astype(bool).sum()),
                       **{c: int(vc.get(c, 0)) for c in CATS})
        assert out[ds]["pertscan"] == out[ds]["both"] + out[ds]["PertScan-only"], ds
        assert out[ds]["etest"] == out[ds]["both"] + out[ds]["E-test-only"], ds
    return out


def fig2a(counts):
    """Each segment's share of the union of the two tests' calls, and each test's calls."""
    rows = []
    for ds in DS5:
        c = counts[ds]
        union = sum(c[k] for k in VENN_ORDER)
        for k in VENN_ORDER:
            rows.append(dict(dataset=DISPLAY[ds], category=k, n_perturbations=c[k],
                             share_of_union=c[k] / union, union=union, n_tested=c["n_tested"]))
        for k, n in (("all pertscan calls", c["pertscan"]), ("all E-test calls", c["etest"])):
            rows.append(dict(dataset=DISPLAY[ds], category=k, n_perturbations=n,
                             share_of_union=n / union, union=union, n_tested=c["n_tested"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Fig. 2b
def deg_values(main, gw):
    return {(ds, cat): (gw if ds == GENOME_WIDE else main[ds]).query("category == @cat").deg_n
            .to_numpy() for ds in DS5 for cat in ROW_CATS}


def fig2b(main, gw):
    """DEG counts per perturbation, their summary per dataset and call group, and the density
    curves of log(1 + DEGs) drawn for groups of at least 10 perturbations."""
    vals = deg_values(main, gw)
    summary, points, density = [], [], []
    for ds in DS5:
        m = gw if ds == GENOME_WIDE else main[ds]
        part = pd.Series("K562", index=m.index) if ds == GENOME_WIDE else partition_of(ds, m)
        for cat in ROW_CATS:
            sel = m.category == cat
            points.append(pd.DataFrame(dict(dataset=DISPLAY[ds], partition=part[sel],
                                            perturbation=m.arm[sel].astype(str), category=cat,
                                            deg_n=m.deg_n[sel])))
            v = vals[(ds, cat)]
            if not len(v):
                summary.append(dict(dataset=DISPLAY[ds], category=cat, n=0))
                continue
            z = np.log1p(np.asarray(v, float))
            violin = len(z) >= VIOLIN_MIN_N and np.ptp(z) > 0
            r = deg_row(v)
            summary.append(dict(dataset=DISPLAY[ds], category=cat, n=len(v), median=r["median"],
                                q25=r["q25"], q75=r["q75"], max=v.max(), mean=r["mean"],
                                n_ge1_deg=r["n_ge1_deg"], frac_ge1_deg=r["frac_ge1_deg"],
                                density_drawn=violin, median_drawn=len(v) >= 2))
            if violin:
                zz = np.linspace(z.min(), z.max(), KDE_POINTS)
                dens = gaussian_kde(z)(zz)
                density.append(pd.DataFrame(dict(dataset=DISPLAY[ds], category=cat, log1p_deg=zz,
                                                 deg=np.expm1(zz), density=dens,
                                                 density_scaled=dens / dens.max())))
    return (pd.DataFrame(summary), pd.concat(points, ignore_index=True),
            pd.concat(density, ignore_index=True))


# ----------------------------------------------------------------------------- call groups
def call_groups(main, gw):
    """Every tested pair of the five datasets with both tests' calls and its call group (the groups
    of Fig. 2a-2c and Extended Data Fig. 2c)."""
    parts = []
    for ds in DATASETS:
        m = main[ds]
        parts.append(pd.DataFrame(dict(
            dataset=DISPLAY[ds], partition=partition_of(ds, m), perturbation=m.arm.astype(str),
            n_cells=m.n_cells, at_least_76_cells=m.retained_ge76.astype(bool),
            true_negative=m.nontargeting.astype(bool), pertscan_q=m.pertscan_q,
            pertscan_called=m.pertscan_call.astype(bool), etest_q=m.etest_q_bh,
            etest_called=m.etest_call_bh.astype(bool), group=m.category, deg_n=m.deg_n)))
    parts.append(pd.DataFrame(dict(
        dataset=DISPLAY[GENOME_WIDE], partition="K562", perturbation=gw.arm.astype(str),
        n_cells=gw.n_cells, at_least_76_cells=gw.n_cells >= 76, true_negative=gw.nontargeting,
        pertscan_q=gw.pertscan_q, pertscan_called=gw.pertscan_call, etest_q=gw.etest_q_bh,
        etest_called=gw.etest_call_bh, group=gw.category, deg_n=gw.deg_n)))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- Fig. 2d
def null_with_genome_wide(inp):
    """The true-negative rows of panel_d2 plus Replogle genome-wide's, taken from its calibration
    table in the layout of panel_d2 (same R1 rule, same Clopper-Pearson intervals)."""
    d2 = read(inp, PANEL_D2)
    n = read(inp, GW_NTC)
    n = n[n.dataset == "Replogle genome-wide"].set_index("method")
    rows = []
    for test, thr in (("PertScan", "SAM q<.05"), ("E-test", "BH q<.05")):
        t = d2[(d2.dataset == "K562") & (d2.partition == "all") & (d2.test == test)
               & (d2.threshold == thr)].iloc[0].copy()
        r = n.loc[GW_NTC_METHOD[test]]
        t["dataset"], t["n_nontargeting"], t["n_called"], t["rate"] = (
            GENOME_WIDE, int(r.ntc_tested), int(r.ntc_called), r.rate)
        t["rate_ci95_low"], t["rate_ci95_high"] = r.cp95_lo, r.cp95_hi
        t["calls_R"], t["arms_m"] = r.calls_all_arms_R, r.arms_m
        t["expected_null_calls_pooled"] = t[
                "expected_null_calls_per_partition"] = r.R1_expected_calls
        t["obs_over_expected"] = r.obs_over_expected
        rows.append(t)
    return pd.concat([d2, pd.DataFrame(rows)], ignore_index=True)


def fig2d(inp):
    """Calls of true-negative perturbations with exact 95% intervals and the expected number under
    the null (the tick: expected calls / true negatives)."""
    d2 = null_with_genome_wide(inp)
    d2 = d2[d2.partition == "all"]
    rows = []
    for ds in TRUE_NEGATIVE_DATASETS:
        s = d2[d2.dataset == ds]
        ps = s[s.test == "PertScan"].iloc[0]
        et = s[(s.test == "E-test") & (s.threshold == "BH q<.05")].iloc[0]
        nnull = int(ps.n_nontargeting)
        for row in (ps, et):
            rows.append(dict(dataset=DISPLAY[ds], test=row.test, threshold=row.threshold,
                             n_null=nnull, n_called=int(row.n_called), rate=row.rate,
                             ci_low=row.rate_ci95_low, ci_high=row.rate_ci95_high,
                             expected_calls_per_partition=row.expected_null_calls_per_partition,
                             expected_rule=row.expected_rule,
                             expected_rate=row.expected_null_calls_per_partition / nnull,
                             obs_over_expected=row.obs_over_expected))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Extended Data Fig. 1e
def ed_fig1e(raw):
    """Cells per pair of ED and ND pairs: median, quartiles and n per partition and pooled."""
    rows = []
    for ds in DATASETS:
        m = raw[ds]
        groups = [(p, m[m.partition == p]) for p in ED1E_PARTITIONS[ds]] + [("pooled", m)]
        for part, g in groups:
            for call, sel in (("ED", g.pertscan_call.astype(bool)),
                              ("ND", ~g.pertscan_call.astype(bool))):
                x = g.loc[sel, "n_cells"].astype(float)
                rows.append(dict(dataset=DISPLAY[ds], partition=part, call=call, n=len(x),
                                 median=x.median(), q25=x.quantile(0.25), q75=x.quantile(0.75)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Extended Data Fig. 2b
def ed_fig2b(inp, raw, gw_ann):
    """Calls per dataset of pertscan and the E-test on 50 and 100 PCs of all genes, over every
    tested perturbation, and their calls of true-negative perturbations."""
    rows = []
    for ds in DATASETS:
        m = raw[ds]
        null = m.nontargeting.astype(str) == "True"
        rec = dict(dataset=DISPLAY[ds], n_perturbations=len(m), n_true_negatives=int(null.sum()),
                   pertscan=int(m.pertscan_call.sum()),
                   pertscan_true_negatives=int(m[null].pertscan_call.sum()))
        for n in (50, 100):
            e = allgene(inp, ds, n)
            en = e.nontargeting.astype(str) == "True"
            assert len(e) == len(m), (ds, n)
            rec[f"etest_{n}_pcs"] = int(e.etest_call_bh.sum())
            rec[f"etest_{n}_pcs_true_negatives"] = int(e[en].etest_call_bh.sum())
        rows.append(rec)
    g = gw_ann
    ntc = g.ntc.astype(str) == "True"
    ps, et = g.full_q < .05, g.E_q < .05
    rows.append(dict(dataset=DISPLAY[GENOME_WIDE], n_perturbations=len(g),
                     n_true_negatives=int(ntc.sum()), pertscan=int(ps.sum()),
                     pertscan_true_negatives=int((ps & ntc).sum()), etest_50_pcs=int(et.sum()),
                     etest_50_pcs_true_negatives=int((et & ntc).sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- Extended Data Fig. 2d
def santinha_recall(main):
    """Santinha's recall rows of panel_d1 with the E-test on 50 PCs of all genes: the recall block
    of build_tables.py on the all-gene master, with its own generator (default_rng(20261030)), as
    for the stored rows."""
    rows = B.recall_block("Santinha", SANTINHA_ENDPOINT, "all 84 pairs", main["Santinha"],
                          "validated_arrayed", np.random.default_rng(B.SEED))
    return pd.DataFrame(rows)


def ed_fig2d(inp, santinha_rows):
    """Recall of external positives by each test with exact 95% intervals, and pertscan minus the
    E-test with its paired stratified bootstrap interval."""
    d1 = read(inp, PANEL_D1)
    sel = ((d1.dataset == "Santinha") & (d1.endpoint == SANTINHA_ENDPOINT)
           & (d1.universe == "all 84 pairs")
           & ~d1.test.astype(str).str.startswith("PertScan, sensitivity"))
    assert sel.sum() == 5
    d1 = pd.concat([d1[~sel], santinha_rows.reindex(columns=d1.columns)], ignore_index=True)
    rows = []
    for ds, ep, uni in RECALL_ENDPOINTS:
        s = d1[(d1.dataset == ds) & d1.endpoint.str.startswith(ep) & (d1.universe == uni)]
        ps = s[s.test == "PertScan"].iloc[0]
        et = s[(s.test == "E-test") & (s.threshold == "BH q<.05")].iloc[0]
        df = s[s.test == "PertScan minus E-test (BH)"].iloc[0]
        assert int(ps.n_positive) == int(et.n_positive)
        npos = int(ps.n_positive)
        for row in (ps, et):
            rows.append(dict(dataset=DISPLAY[ds], test=row.test, threshold=row.threshold,
                             n_positive=npos, n_called_positive=int(row.n_called_positive),
                             recall=row.recall, ci_low=row.recall_ci95_low,
                             ci_high=row.recall_ci95_high, n_universe=int(row.n_universe)))
        rows.append(dict(dataset=DISPLAY[ds], test="PertScan minus E-test (BH), paired bootstrap",
                         threshold="", n_positive=npos, n_called_positive=np.nan, recall=df.recall,
                         ci_low=df.recall_ci95_low, ci_high=df.recall_ci95_high,
                         n_universe=int(df.n_universe)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Supplementary Table 10
def supp_table10_labels(inp, raw):
    """Labels that do not use pertscan, for the benchmark pairs (at least 76 cells): positive = at
    least one Wilcoxon DEG (own target removed; Replogle screens also the listed neighbours)."""
    parts = []
    for ds in ("Shi", "Frangieh", "K562"):
        m = raw[ds]
        m = m[m.retained_ge76.astype(bool)]
        parts.append(pd.DataFrame(dict(dataset=DISPLAY[ds], cell_type=partition_of(ds, m),
                                       perturbation=m.arm.astype(str), deg_n=m.deg_n.astype(int))))
    t = pd.read_csv(inp.path(GW_TIERS))
    assert len(t) == 8916
    parts.append(pd.DataFrame(dict(dataset=DISPLAY[GENOME_WIDE], cell_type=t.ct.astype(str),
                                   perturbation=t.pert.astype(str),
                                   deg_n=t.n_deg_excl_target_list.astype(int))))
    out = pd.concat(parts, ignore_index=True)
    out["positive"] = out.deg_n >= 1
    return out


# ----------------------------------------------------------------------------- text
def text_numbers(f1d, counts, f2b, f2d, e2b, e2d, s10, raw, inp):
    rows = []

    def add(item, quantity, value):
        rows.append(dict(item=item, quantity=quantity, value=value))

    v = f1d[f1d.validated]
    nv = f1d[~f1d.validated]
    add("Fig. 1d", "validated pairs called by pertscan (of 12)", int(v.pertscan_called.sum()))
    add("Fig. 1d", "validated pairs called by the E-test, 50 PCs (of 12)",
        int(v.etest_called.sum()))
    add("Fig. 1d", "non-validated pairs called by pertscan (of 72)", int(nv.pertscan_called.sum()))
    add("Fig. 1d", "non-validated pairs called by the E-test (of 72)", int(nv.etest_called.sum()))
    q = v.loc[~v.pertscan_called, "pertscan_q"]
    add("Fig. 1d", "pertscan q of the validated pairs not called, smallest", q.min())
    add("Fig. 1d", "pertscan q of the validated pairs not called, largest", q.max())
    s = raw["Santinha"]
    dg = s[s.arm == "Dgcr8"]
    add("Fig. 1d", "Dgcr8: Wilcoxon DEGs per cell type, fewest", int(dg.deg_n.min()))
    add("Fig. 1d", "Dgcr8: Wilcoxon DEGs per cell type, most", int(dg.deg_n.max()))
    dv = f1d[f1d.perturbation == "Dgcr8"].set_index("cell_type")
    add("Fig. 1d", "Dgcr8: cell types called by pertscan",
        ", ".join(dv.index[dv.pertscan_called]))
    add("Fig. 1d", "Dgcr8: cell types called by the E-test, 50 PCs",
        ", ".join(dv.index[dv.etest_called]) or "none")
    a100 = allgene(inp, "Santinha", 100)
    a100 = a100[(a100.arm == "Dgcr8") & a100.etest_call_bh.astype(bool)]
    add("Fig. 1d", "Dgcr8: cell types called by the E-test, 100 PCs",
        ", ".join(a100.partition.astype(str)) or "none")
    for ds in DS5:
        c = counts[ds]
        add("Fig. 2a", f"{DISPLAY[ds]}: perturbations tested", c["n_tested"])
        add("Fig. 2a", f"{DISPLAY[ds]}: pertscan calls", c["pertscan"])
        add("Fig. 2a", f"{DISPLAY[ds]}: E-test calls", c["etest"])
    for cat, lab in (("both", "both tests"), ("PertScan-only", "pertscan only"),
                     ("neither", "neither test")):
        med = f2b[f2b.category == cat]["median"]
        add("Fig. 2b", f"median DEGs of pairs called by {lab}, smallest over the five datasets",
            med.min())
        add("Fig. 2b", f"median DEGs of pairs called by {lab}, largest over the five datasets",
            med.max())
    for r in f2d.itertuples(index=False):
        add("Fig. 2d", f"{r.dataset}: true negatives called by {r.test} (of {r.n_null})",
            r.n_called)
        add("Fig. 2d", f"{r.dataset}: {r.test} calls over the expected number",
            r.obs_over_expected)
    for r in e2b.itertuples(index=False):
        if not np.isnan(r.etest_100_pcs):
            add("Extended Data Fig. 2b", f"{r.dataset}: E-test calls with 100 PCs",
                int(r.etest_100_pcs))
    for r in e2d.itertuples(index=False):
        if r.test.startswith("PertScan minus"):
            add("Extended Data Fig. 2d", f"{r.dataset}: recall, pertscan minus the E-test",
                r.recall)
            add("Extended Data Fig. 2d", f"{r.dataset}: 95% interval, lower", r.ci_low)
            add("Extended Data Fig. 2d", f"{r.dataset}: 95% interval, upper", r.ci_high)
        else:
            add("Extended Data Fig. 2d", f"{r.dataset}: {r.test} positives called (of "
                f"{r.n_positive}; {r.n_universe} tested)", r.n_called_positive)
    for ds, g in s10.groupby("dataset", sort=False):
        add("Supplementary Table 10", f"{ds}: positives (at least one DEG)", int(g.positive.sum()))
        add("Supplementary Table 10", f"{ds}: negatives (no DEG)", int((~g.positive).sum()))
        add("Supplementary Table 10", f"{ds}: chance", g.positive.mean())
    return pd.DataFrame(rows, dtype=object)


def write(df, out, name):
    df.to_csv(os.path.join(out, name), sep="\t", index=False)
    print(f"[summarise] {name}: {len(df)} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    os.makedirs(a.out_dir, exist_ok=True)
    raw, main_ = load_masters(inp)
    gw_ann, gw = genome_wide(inp)
    counts = calls_and_groups(main_, gw)
    f1d = fig1d(inp)
    f2b_summary, f2b_points, f2b_density = fig2b(main_, gw)
    f2d = fig2d(inp)
    e2b = ed_fig2b(inp, raw, gw_ann)
    s_rows = santinha_recall(main_)
    e2d = ed_fig2d(inp, s_rows)
    s10 = supp_table10_labels(inp, raw)
    scr = SN1.screens(inp, main_, gw_ann)
    sn1_same, sn1_gene = SN1.same_false_calls(scr), SN1.calls_without_gene(scr)
    text = pd.concat([text_numbers(f1d, counts, f2b_summary, f2d, e2b, e2d, s10, raw, inp),
                      SN1.text_rows(sn1_same, sn1_gene)], ignore_index=True)
    tables = {
        "fig1d_santinha_pairs.tsv": f1d,
        "fig2a_overlap.tsv": fig2a(counts),
        "fig2b_deg_summary.tsv": f2b_summary,
        "fig2b_deg_per_perturbation.tsv": f2b_points,
        "fig2b_deg_density.tsv": f2b_density,
        "fig2d_true_negatives.tsv": f2d,
        "call_groups.tsv": call_groups(main_, gw),
        "ed_fig1e_cells_per_pair.tsv": ed_fig1e(raw),
        "ed_fig2b_calls.tsv": e2b,
        "ed_fig2d_recall.tsv": e2d,
        "ed_fig2d_santinha_recall_rows.tsv": s_rows,
        "supp_table10_deg_labels.tsv": s10,
        "supp_note1_same_false_calls.tsv": sn1_same,
        "supp_note1_calls_without_gene.tsv": sn1_gene,
        "text_numbers.tsv": text,
    }
    for name, df in tables.items():
        write(df, a.out_dir, name)


if __name__ == "__main__":
    main()
