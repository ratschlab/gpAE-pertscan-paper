"""The gpAE simulated screens of Fig. 3b,c and Supplementary Fig. 3a: screen names, the arm behind
each scored latent, and the AUPRC of planted against null perturbations.

Used by `analyses/sim_ladders` and `analyses/refinement`.

Screens. Series A (effect size, Fig. 3b) and B (cells per perturbation, Fig. 3c), seeds 0 to 4, and
series P (40% responding cells, Supplementary Fig. 3a), seeds 0 to 2. Every screen has 137
perturbations sharing one control arm: 20 planted, 117 null. A screen's tier table assigns each
planted perturbation its tier (series A and P: |log2 FC| of `L0.25` ... `L2.00`; series B: cells
`n0025` ... `n0400`) and every null perturbation `ND`.

AUPRC. Within a tier, that tier's planted perturbations are the positives and all 117 null
perturbations the negatives; `ALL_ED` pools the 20 planted perturbations, and for series B
`N100PLUS` pools those with at least 100 cells. The score is the permutation z of the scorer
(`scoring/`), and AUPRC is scikit-learn's average precision. A tier with fewer than 3 positives or
negatives gets no value.

Example:
    >>> from analyses.common.simulated_screens import SCREENS, arm_of, tier_auprc
    >>> arm_of("lean_lad_nbvae_L3_wboost_c100__ladA_s0_final", "ladA_s0")
    ('L3_100', 'NB')
"""
import io

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

# screen tag -> (series, seed, screen name in the deposit, tier file of the screen)
SCREENS = {}
for _k in range(5):
    SCREENS[f"ladA_s{_k}"] = ("A", _k, f"ladA_effect_seed{_k}", "pair_tiers_lambda.csv")
    SCREENS[f"ladB_s{_k}"] = ("B", _k, f"ladB_size_seed{_k}", "pair_tiers_size.csv")
LOW_PENETRANCE = {f"ladP_s{k}": ("P", k, f"ladP_pen040_seed{k}", "pair_tiers_lambda.csv")
                  for k in range(3)}
N_PERTURBATIONS, N_PLANTED, N_NULL = 137, 20, 117
N100 = ("n0100", "n0200", "n0400")           # series B tiers pooled into N100PLUS
BACKBONE = {"nb": "NB", "cr": "CRPS", "-": "scVI"}
_CODE = {"nb": "nbvae", "cr": "crps"}

# arm codes of the scored latents (model seed 42 throughout)
ARMS = {
    "L3_100": "gpAE, one training stage (the paper's recipe), weight cap 100, 54,000 steps",
    "R100_54k": "gpAE with refinement (three refined continuations), cap 100, final model, 54,000 "
    "steps",
    "R100_38k": "gpAE with refinement, cap 100, read at the start of the third continuation, "
    "38,000 steps",
    "R50on_38k": "gpAE with refinement, cap 50, sampling boosts on, 38,000 steps",
    "R50on_54k": "gpAE with refinement, cap 50, sampling boosts on, final model, 54,000 steps",
    "L3_50on": "gpAE, one training stage, cap 50, sampling boosts on, 54,000 steps",
    "R50off_38k": "gpAE with refinement, cap 50, sampling boosts off, 38,000 steps",
    "perpair_38k": "gpAE with refinement and per-pair weights, cap 50, boosts off, 38,000 steps",
    "wt1_38k": "the refinement loop with every gene weight 1, 38,000 steps",
    "unw_38k": "the unweighted backbone (NB-VAE or CRPS), one segment, 38,000 steps",
    "oracle_pp": "oracle: weight 1,000 on each perturbation's own 200 planted genes, 1 elsewhere",
    "oracle_glob": "oracle: weight 1,000 on the union of all planted genes, 1 elsewhere",
    "random": "random genes at the global oracle's weight mass",
    "scvi_matched": "scVI-NB, epochs matched to 38,000 x 512 cell updates",
    "scvi_default": "scVI-NB, the library's default epochs",
    "unw_54k": "the unweighted backbone, one segment, 54,000 steps",
    "L3_50off": "gpAE, one training stage, cap 50, sampling boosts off, 54,000 steps",
}


def arm_of(method, tag):
    """(arm code, backbone) of a scored latent: method = its name in the per-pair table, tag = the
    screen. Raises KeyError for an unknown name."""
    m = method
    if m.startswith("sim_s200_scvi"):
        return ("scvi_matched" if "matched" in m else "scvi_default"), BACKBONE["-"]
    for bb, b in _CODE.items():
        if f"_{b}_" not in m:
            continue
        table = {
            f"lad_{b}_w__{tag}_iter": "R50off_38k", f"lad_{b}_uniform__{tag}_iter": "wt1_38k",
            f"lad_{b}_percat__{tag}_iter": "perpair_38k", f"lad_{b}_w_unw__{tag}": "unw_38k",
            f"lad_{b}_w_worclpp__{tag}": "oracle_pp", f"lad_{b}_w_worcl__{tag}": "oracle_glob",
            f"lad_{b}_w_wrand__{tag}": "random", f"lean_lad_{b}_wboost__{tag}_iter": "R50on_38k",
            f"lean_lad_{b}_wboost__{tag}_final": "R50on_54k",
            f"lean_lad_{b}_L3_wboost__{tag}_final": "L3_50on",
            f"lean_lad_{b}_wboost_c100__{tag}_iter": "R100_38k",
            f"lean_lad_{b}_wboost_c100__{tag}_final": "R100_54k",
            f"lean_lad_{b}_L3_wboost_c100__{tag}_final": "L3_100",
            f"lp_lad_{b}_unw54k__{tag}": "unw_54k",
            f"lean_lad_{b}_L3_noboost__{tag}_final": "L3_50off",
        }
        if m in table:
            return table[m], BACKBONE[bb]
    raise KeyError(f"unknown method {method!r} on {tag}")


def tier_order(tiers):
    """The tiers of a screen's tier table in column order (sorted), then ALL_ED."""
    return sorted(t for t in tiers.tier.unique() if t != "ND") + ["ALL_ED"]


def tier_auprc(df, tiers, order):
    """{tier: (auprc, auroc, n_pos, n_neg)} for one scored latent.

    df     the latent's rows of a per-pair table (columns cell_type, perturbation, in_eval, z)
    tiers  the screen's tier table (columns pair_key = '<cell type>|<perturbation>', tier)
    order  the tiers to score (ALL_ED = every planted perturbation)
    """
    d = df[df["in_eval"]].copy()
    d["pair_key"] = d["cell_type"].astype(str) + "|" + d["perturbation"].astype(str)
    d = d.merge(tiers[["pair_key", "tier"]], on="pair_key", how="inner")
    d = d[np.isfinite(d["z"])]
    neg = d[d.tier == "ND"]
    out = {}
    for tier in order:
        pos = d[d.tier != "ND"] if tier == "ALL_ED" else d[d.tier == tier]
        if len(pos) < 3 or len(neg) < 3:
            out[tier] = (np.nan, np.nan, len(pos), len(neg))
            continue
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        s = np.r_[pos["z"].to_numpy(), neg["z"].to_numpy()]
        out[tier] = (average_precision_score(y, s), roc_auc_score(y, s), len(pos), len(neg))
    return out


def screen_auprc(per_pair, tiers, tag, series):
    """One row per scored latent and tier of one screen: arm, backbone, AUPRC, AUROC, positives,
    negatives and chance (= positives / (positives + negatives)). Series B adds N100PLUS."""
    order = tier_order(tiers)
    t100 = tiers.copy()
    t100["tier"] = [("N100PLUS" if t in N100 else t) for t in t100.tier]
    rows = []
    for m, g in per_pair.groupby("method"):
        arm, bb = arm_of(m, tag)
        res = tier_auprc(g, tiers, order)
        if series == "B":
            res["N100PLUS"] = tier_auprc(g, t100, ["N100PLUS"])["N100PLUS"]
        for tier, (ap, roc, npos, nneg) in res.items():
            rows.append(dict(screen_tag=tag, method=m, arm_code=arm, backbone=bb, tier=tier,
                             n_pos=npos, n_neg=nneg, ap=ap, auroc=roc, chance=npos / (npos + nneg)))
    return pd.DataFrame(rows)


def as_stored(x, digits=10):
    """Values as a table written with '%.<digits>g' gives them back when pandas reads it: the
    per-screen AUPRC tables that the figures were built from stored 10 significant digits."""
    buf = io.StringIO()
    pd.DataFrame({"v": np.asarray(x, dtype=float)}).to_csv(buf, index=False,
                                                          float_format=f"%.{digits}g")
    buf.seek(0)
    return pd.read_csv(buf).v.to_numpy(dtype=float)
