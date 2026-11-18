"""Calls and call groups of pertscan and the scPerturb E-test: the rules shared by Fig. 2, Extended
Data Fig. 1e, 2b-2d and the call groups that Fig. 2c and Extended Data Fig. 2c use.

A pair (partition, perturbation) is called by pertscan when its SAM q < 0.05 and by the E-test when
its Benjamini-Hochberg q < 0.05 (within the partition). Its group is `both`, `PertScan-only`,
`E-test-only` or `neither`.

The master tables (one per dataset; `build_tables.py`) hold the E-test of the label runs. The
figures use the E-test on 50 PCs of all genes: `apply_allgene` puts the columns of that run into a
master table and recomputes the calls and groups. Only Santinha changes (its master E-test ran on
the 2,000 highly variable genes); for the other three datasets the two tables agree, which
`apply_allgene` asserts.

Replogle genome-wide has no master table: `genome_wide_table` builds its calls from the annotated
table (`annotate_genome_wide.py`) and its DEG counts.

Import it, for example:
    from analyses.pertscan_vs_etest.calls import apply_allgene, categories
"""
import numpy as np
import pandas as pd

ALPHA = 0.05
CATS = ["both", "PertScan-only", "E-test-only", "neither"]
# the datasets of the master tables, by their keys in the tables and file names
DATASETS = ["Shi", "Santinha", "Frangieh", "K562"]
MASTER_FILE = {"Shi": "master_shi.tsv", "Santinha": "master_santinha.tsv",
               "Frangieh": "master_frangieh.tsv", "K562": "master_k562.tsv"}
ALLGENE_KEY = {"Shi": "shi", "Santinha": "santinha", "Frangieh": "frangieh", "K562": "k562"}
DISPLAY = {"Shi": "Shi", "Santinha": "Santinha", "Frangieh": "Frangieh",
           "K562": "Replogle essential",
           "K562GW": "Replogle genome-wide"}
GENOME_WIDE = "K562GW"
# the only dataset whose E-test changes (asserted for the others)
ALLGENE_CHANGED = {"Santinha"}
ETEST_COLS = ["etest_edist", "etest_p", "etest_q_bh", "etest_q_holm", "etest_q_holm_sidak",
              "etest_call_bh", "etest_call_holm"]


def categories(m):
    """Call groups of a master table: `category` (E-test BH) and `category_holm` (E-test Holm)."""
    p = m.pertscan_q.to_numpy() < ALPHA
    out = {}
    for col, ecol in (("category", "etest_call_bh"), ("category_holm", "etest_call_holm")):
        e = m[ecol].to_numpy().astype(bool)
        out[col] = np.select([p & e, p & ~e, ~p & e], CATS[:3], CATS[3])
    return out


def apply_allgene(ds, m, allgene):
    """Master table with the E-test columns of the all-gene 50-PC table (joined on partition and
    arm), the E-test calls and the call groups recomputed."""
    key = ["partition", "arm"]
    j = m[key].merge(allgene[key + ETEST_COLS], on=key, how="left", validate="one_to_one")
    assert len(j) == len(m) and j.etest_p.notna().all(), f"{ds}: all-gene table misses master arms"
    assert (j[key].astype(str).to_numpy() == m[key].astype(str).to_numpy()).all()
    if ds not in ALLGENE_CHANGED:      # these were all-gene already: the tables must agree exactly
        assert np.allclose(j.etest_q_bh, m.etest_q_bh, rtol=0, atol=1e-12), ds
        assert (j.etest_call_bh.astype(bool).to_numpy()
                == m.etest_call_bh.astype(bool).to_numpy()).all(), ds
    m = m.copy()
    for c in ETEST_COLS:
        m[c] = j[c].to_numpy()
    for c in ("etest_call_bh", "etest_call_holm"):
        m[c] = m[c].astype(bool)
    cats = categories(m)
    m["category"], m["category_holm"] = cats["category"], cats["category_holm"]
    return m


def genome_wide_table(annotated, deg_counts):
    """Replogle genome-wide calls: pertscan full_q < 0.05, E-test (50 PCs, BH over all
    perturbations) E_q < 0.05, the group of each perturbation, the non-targeting elements tested as
    perturbations and the DEG count without the own target and the listed CRISPRi neighbours."""
    x = deg_counts[["arm", "n_deg_excl_target_list"]]
    m = annotated.merge(x, on="arm", validate="1:1")
    assert len(m) == 9771
    p, e = (m.full_q < ALPHA).to_numpy(), (m.E_q < ALPHA).to_numpy()
    return pd.DataFrame(dict(arm=m.arm, n_cells=m.n_cells, pertscan_q=m.full_q, pertscan_call=p,
                             etest_q_bh=m.E_q, etest_call_bh=e,
                             nontargeting=m.ntc.astype(str).eq("True"),
                             deg_n=m.n_deg_excl_target_list,
                             category=np.select([p & e, p & ~e, ~p & e], CATS[:3], CATS[3])))


def deg_row(x):
    """n, median, quartiles, mean and the number and share with at least one DEG."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return dict(n=0, median=np.nan, q25=np.nan, q75=np.nan, mean=np.nan, n_ge1_deg=0,
                    frac_ge1_deg=np.nan)
    return dict(n=len(x), median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                q75=float(np.quantile(x, .75)), mean=float(x.mean()), n_ge1_deg=int((x >= 1).sum()),
                frac_ge1_deg=float((x >= 1).mean()))
