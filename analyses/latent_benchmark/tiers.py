"""The tier contrasts of Fig. 4b and Extended Data Fig. 4b, and the Santinha tiers.

A tier scope is the tier's positives against all negatives; ALL is every pair. A positive pair's
tier counts its Wilcoxon DEGs (q < 0.05, own target counted): WEAK at most 5, MID 6 to 49, STRONG 50
or more (labels/tiers/). On Santinha the positives are the 12 arrayed-validated pairs, tiered by the
same rule (labels/tables/santinha/tiers.csv: 4 STRONG, 5 MID, 3 WEAK).

Contrasts: gpAE-NB - NB-VAE and gpAE-CRPS - CRPS, the difference of the five-seed mean AUPRCs, with
the two-level bootstrap CI of analyses/common/seed_pair_bootstrap.py. The bootstrap strata are the
benchmark's: the tiers (ND, WEAK, MID, STRONG) on the tiered datasets, validated or not on Santinha.
The scopes are masks on the same replicates, so the ALL, WEAK and MID rows equal those of the
benchmark's contrast table (scoring/benchmark_tables.py) and the STRONG rows come from the same
draws. On Santinha a replicate that draws no positive of a tier has no AUPRC there and is left out
(boot_n_nan).
"""
import pandas as pd

from analyses.common import seed_pair_bootstrap as SPB
from scoring.benchmark_tables import STATS

BACKBONE = [("gpAE-NB", "NB-VAE"), ("gpAE-CRPS", "CRPS")]
TIER_ORDER = ["STRONG", "MID", "WEAK"]


def santinha_tiers(ref, tier_table):
    """The Santinha label table with the tiers of its validated pairs (tiers.csv: ct, pert,
    tier)."""
    t = dict(zip(zip(tier_table.ct.astype(str), tier_table.pert.astype(str)), tier_table.tier))
    out = ref.copy()
    out["tier"] = [t[(c, p)] for c, p in zip(ref.cell_type, ref.perturbation)]
    if ((out["tier"] == "ND") != (out["y"] == 0)).any():
        raise ValueError("Santinha tiers: ND != not validated")
    return out


def contrasts(dataset, Z, ref_scopes, perseed, scopes, strata, bootstrap_key, B=SPB.B,
              pairs=BACKBONE):
    """Contrast rows (every statistic x scope x pair of methods) with two-level bootstrap CIs.

    ref_scopes  label table whose tier column defines the scopes
    perseed     per-seed AUPRC of every scope (scoring.benchmark_tables.per_seed_auprc)
    strata      one bootstrap stratum per pair (in the order of ref_scopes)"""
    r_pair, r_seed, _ = SPB.generators(bootstrap_key)
    methods = sorted({m for c in pairs for m in c})
    AP = SPB.pair_replicates(Z, ref_scopes, methods, scopes, strata, r_pair, B)
    K, nseed = SPB.seed_draws(r_seed, Z, B)
    psd = perseed.set_index(["stat", "scope", "method", "seed"])["auprc"]
    rows = []
    for st in STATS:
        for sc in scopes:
            for a, b in pairs:
                ps = {"a": {s: psd[(st, sc, a, s)] for s in Z[st][a]},
                      "b": {s: psd[(st, sc, b, s)] for s in Z[st][b]}}
                r = SPB.contrast(ps, st, sc, a, b, SPB.two_level(AP, K, nseed, st, sc, a, b))
                g = perseed[perseed.scope == sc]
                rows.append(dict(dataset=dataset, **r, n_boot=B, n_pos=int(g.n_pos.iloc[0]),
                                 n_neg=int(g.n_neg.iloc[0])))
    return pd.DataFrame(rows)
