"""Supplementary Note 1: pertscan and the E-test at the same number of true-negative calls, and the
pertscan calls without a significant single gene.

Both use the four screens with true-negative perturbations (non-targeting elements tested as
perturbations): Shi, Frangieh, Replogle essential and Replogle genome-wide.

**Same number of true-negative calls.** For each screen, k is the number of true-negative calls
that the stricter test makes at q < 0.05. Each test ranks the screen's perturbations by its
q-value. Ties go to the larger pertscan z, or to the smaller E-test permutation p and then the
larger E-distance (the genome-wide table has no E-distance). A test's calls at level k are the
perturbations ranked before its (k+1)-th true negative. The table counts the calls on targeting
perturbations at this k and at every stricter level (0 to k - 1).

**Replication.** A pair replicates when the Pearson r of its signatures in the two held-out halves
of its cells exceeds the 95th percentile of the not-detected pairs' r. This is the rule of Fig. 2c,
applied to the held-out-half tables of `call_evidence` (Shi, Frangieh, Replogle essential). Pairs
that these tables do not hold are not scored.

**Calls without a significant single gene.** These are the pertscan calls on targeting
perturbations at q < 0.05 with no gene that passes the per-gene Wilcoxon test (BH q < 0.05, the
master table's `deg_n`). The table gives their replication, that of the calls with at least one
such gene and that of the true negatives.

`summarise.py` imports this module and writes `supp_note1_same_false_calls.tsv`,
`supp_note1_calls_without_gene.tsv` and the Supplementary Note 1 rows of `text_numbers.tsv`.
"""
import numpy as np
import pandas as pd

from analyses.pertscan_vs_etest.calls import ALPHA, DISPLAY, GENOME_WIDE

SCREENS = ["Shi", "Frangieh", "K562", GENOME_WIDE]
HALVES = "analyses/call_evidence/pairs"
HALF_AGREEMENT = {"Shi": f"{HALVES}/half_agreement_shi.tsv",
                  "Frangieh": f"{HALVES}/half_agreement_frangieh.tsv",
                  "K562": f"{HALVES}/half_agreement_k562.tsv"}
REPLICATION_PERCENTILE = 95        # of the not-detected pairs' r, as in Fig. 2c
MATCHED = "same as the stricter test at q < 0.05"
GROUP_ORDER = ["pertscan calls without a Wilcoxon DEG",
               "pertscan calls with at least one Wilcoxon DEG",
               "true-negative perturbations"]


def screen_table(ds, m):
    """One row per perturbation of a master table (after `calls.apply_allgene`)."""
    part = m.partition_label if ds == "Shi" else m.partition
    tn = m.nontargeting.astype(str).str.lower().isin(["true", "1"])
    return pd.DataFrame(dict(
        partition=part.astype(str).to_numpy(), arm=m.arm.astype(str).to_numpy(),
        true_negative=tn.to_numpy(), n_cells=m.n_cells.to_numpy(),
        pertscan_q=m.pertscan_q.to_numpy(), pertscan_z=m.pertscan_z.to_numpy(),
        etest_q=m.etest_q_bh.to_numpy(), etest_p=m.etest_p.to_numpy(),
        etest_edist=m.etest_edist.to_numpy(), deg_n=m.deg_n.to_numpy()))


def genome_wide_screen(ann):
    """Replogle genome-wide from the annotated table (pertscan `full_*`, E-test `E_*`)."""
    return pd.DataFrame(dict(
        partition="K562", arm=ann.arm.astype(str).to_numpy(),
        true_negative=ann.ntc.astype(str).eq("True").to_numpy(), n_cells=ann.n_cells.to_numpy(),
        pertscan_q=ann.full_q.to_numpy(), pertscan_z=ann.full_z.to_numpy(),
        etest_q=ann.E_q.to_numpy(), etest_p=ann.E_p.to_numpy(), etest_edist=np.nan,
        deg_n=np.nan))


def add_replication(inp, ds, d):
    """Adds `replicated` (1, 0, or NaN when not scored) from the held-out-half table of `ds`."""
    h = pd.read_csv(inp.path(HALF_AGREEMENT[ds]), sep="\t",
                    dtype={"cell_type": str, "perturbation": str})
    keys = pd.MultiIndex.from_arrays([d.partition, d.arm])
    hk = pd.MultiIndex.from_arrays([h.cell_type, h.perturbation])
    assert hk.is_unique and hk.isin(keys).all(), f"{ds}: held-out pairs missing from the master"
    ps, et = d.pertscan_q < ALPHA, d.etest_q < ALPHA
    grp = np.where(d.true_negative, "control arm",
                   np.select([ps & et, ps & ~et, ~ps & et], ["both", "PS_only", "ET_only"],
                             "neither"))
    want = pd.Series(grp, index=keys).reindex(hk).to_numpy()
    assert (want == h.grp.to_numpy()).all(), f"{ds}: held-out groups differ from the master"
    h = h[h.status == "ok"]
    thr = np.percentile(h[h.grp == "neither"].r_all, REPLICATION_PERCENTILE)
    rep = pd.Series((h.r_all > thr).astype(float).to_numpy(),
                    index=pd.MultiIndex.from_arrays([h.cell_type, h.perturbation]))
    return d.assign(replicated=rep.reindex(keys).to_numpy())


def screens(inp, main, gw_ann):
    """The four screens, with the held-out replication where it was measured."""
    out = {ds: screen_table(ds, main[ds]) for ds in SCREENS if ds != GENOME_WIDE}
    out[GENOME_WIDE] = genome_wide_screen(gw_ann).assign(replicated=np.nan)
    for ds in HALF_AGREEMENT:
        out[ds] = add_replication(inp, ds, out[ds])
    return out


def ranking(d, test):
    if test == "pertscan":
        return d.sort_values(["pertscan_q", "pertscan_z"], ascending=[True, False],
                             kind="mergesort")
    return d.sort_values(["etest_q", "etest_p", "etest_edist"], ascending=[True, True, False],
                         kind="mergesort", na_position="last")


def calls_at(d, test, k):
    """The perturbations that a test ranks before its (k+1)-th true negative."""
    o = ranking(d, test)
    stop = np.searchsorted(np.cumsum(o.true_negative.to_numpy()), k + 1)
    return o.iloc[:stop]


def replication(d, idx):
    x = d.loc[sorted(idx), "replicated"]
    return int((x == 1).sum()), int(x.notna().sum())


def same_false_calls(scr):
    """Calls on targeting perturbations at the stricter test's number k of true-negative calls
    at q < 0.05, and at every stricter level."""
    rows = []
    for ds in SCREENS:
        d = scr[ds]
        tn = d[d.true_negative]
        k_match = min(int((tn.pertscan_q < ALPHA).sum()), int((tn.etest_q < ALPHA).sum()))
        for k in range(k_match + 1):
            ps, et = calls_at(d, "pertscan", k), calls_at(d, "etest", k)
            P, E = set(ps.index[~ps.true_negative]), set(et.index[~et.true_negative])
            r = dict(dataset=DISPLAY[ds], k=k, level=MATCHED if k == k_match else "stricter",
                     pertscan_calls=len(P), etest_calls=len(E), ratio=len(P) / len(E),
                     pertscan_q_at_cut=ps.pertscan_q.max(), etest_q_at_cut=et.etest_q.max(),
                     pertscan_only=len(P - E), etest_only=len(E - P))
            for lab, s in (("pertscan_only", P - E), ("etest_only", E - P)):
                r[f"{lab}_replicated"], r[f"{lab}_scored"] = replication(d, s)
            rows.append(r)
    return pd.DataFrame(rows)


def calls_without_gene(scr):
    """Replication of the pertscan calls with and without a Wilcoxon DEG, and of the true
    negatives, on the three screens with held-out halves."""
    rows = []
    for ds in HALF_AGREEMENT:
        d = scr[ds]
        c = d[(d.pertscan_q < ALPHA) & ~d.true_negative]
        groups = dict(zip(GROUP_ORDER, (c[c.deg_n == 0], c[c.deg_n > 0], d[d.true_negative])))
        for lab, g in groups.items():
            rep, scored = replication(d, g.index)
            rows.append(dict(dataset=DISPLAY[ds], group=lab, n=len(g), pertscan_calls=len(c),
                             scored=scored, replicated=rep, share_replicated=rep / scored))
    return pd.DataFrame(rows)


def text_rows(same, without):
    """The Supplementary Note 1 rows of text_numbers.tsv."""
    rows = []

    def add(quantity, value):
        rows.append(dict(item="Supplementary Note 1", quantity=quantity, value=value))

    m = same[same.level == MATCHED]
    for r in m.itertuples(index=False):
        add(f"{r.dataset}: k, the true-negative calls of the stricter test at q < 0.05", r.k)
        add(f"{r.dataset}: pertscan calls at k", r.pertscan_calls)
        add(f"{r.dataset}: E-test calls at k", r.etest_calls)
        add(f"{r.dataset}: ratio of the calls at k", r.ratio)
    add("ratio of the calls at k, smallest over the four screens", m.ratio.min())
    add("ratio of the calls at k, largest over the four screens", m.ratio.max())
    s = m[m.pertscan_only_scored > 0]
    share = s.pertscan_only_replicated / s.pertscan_only_scored
    for r, v in zip(s.itertuples(index=False), share):
        add(f"{r.dataset}: pertscan-only calls at k replicated (of {r.pertscan_only_scored} "
            "scored)", r.pertscan_only_replicated)
    add("pertscan-only calls at k replicated, smallest share", share.min())
    add("pertscan-only calls at k replicated, largest share", share.max())
    tn = without[without.group == GROUP_ORDER[2]]
    add("true negatives replicated, smallest share", tn.share_replicated.min())
    add("true negatives replicated, largest share", tn.share_replicated.max())
    for r in without.itertuples(index=False):
        if r.group == GROUP_ORDER[0]:
            add(f"{r.dataset}: pertscan calls on targeting perturbations at q < 0.05",
                r.pertscan_calls)
            add(f"{r.dataset}: of these, without a Wilcoxon DEG", r.n)
        add(f"{r.dataset}: {r.group}, replicated (of {r.scored} scored)", r.replicated)
        add(f"{r.dataset}: {r.group}, share replicated", r.share_replicated)
    return pd.DataFrame(rows, dtype=object)
