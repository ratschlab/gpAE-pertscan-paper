#!/usr/bin/env python3
"""DE evidence ratio of gpAE-Welch, Welch and Wilcoxon: the source data of Fig. 5a and Extended Data
Fig. 5a and the main text's "17 of 18" and "1 of 12".

The DE evidence ratio of a test is the mean S_K over ED pairs divided by that over ND pairs, with
S_K the mean -log10 p of a pair's K smallest gene p-values (Methods; Santinha: its 12
arrayed-validated pairs against the other 72). gpAE-Welch is gpAE-NB's pseudo-posterior-weighted
Welch test (five training seeds); Welch and Wilcoxon do not depend on the seed.

Fig. 5a, per dataset and K = 10, 50, 100: gpAE-Welch's gain over Welch in the pooled DE evidence
ratio (five-seed mean and seed x pair 95% CI of five_seeds.py; the CIs of K = 100 from its run with
--ks-ci 100), Wilcoxon's gain over Welch (from the seed-42 per-pair tables, with a pair bootstrap
within cell type: B = 2,000, one numpy default_rng(20261031) for Shi, Santinha, Frangieh and
Replogle essential in turn) and, as x, the Mixscape knockout fraction of the dataset's strong
perturbations (analyses/penetrance/).
Extended Data Fig. 5a, per dataset, cell type (Frangieh: condition; Replogle essential: one) and K:
the DE evidence ratios of Welch, Wilcoxon and gpAE-Welch (five-seed mean; gpAE-NB drawn, gpAE-CRPS
not) and the highest of the three drawn tests. The main text counts where gpAE-Welch is highest: 17
of 18 on Shi and Santinha, 1 of 12 on Frangieh and Replogle essential.

Inputs (inputs.tsv): the two five-seed tables of five_seeds.py, the seed-42 per-pair tables, and
for the x axis the per-pair penetrance table of analyses/penetrance/ and
labels/tables/santinha/tiers.csv. Outputs (--out-dir): fig5a.tsv, ed_fig5a.tsv, text_numbers.tsv.

Example (from the repository root):
    python -m analyses.rank_ratio.summarise --inputs <deposit root> --out-dir rank_ratio_out
"""
import argparse
import os

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs
from analyses.penetrance.summarise import strong_tier_table

FOLDER = os.path.dirname(os.path.abspath(__file__))
FIVE_SEEDS = "analyses/rank_ratio/five_seed_rank_ratios.csv"
FIVE_SEEDS_K100 = "analyses/rank_ratio/five_seed_rank_ratios_k100_ci.csv"
PER_PAIR_42 = "analyses/rank_ratio/per_seed/seed42/{}"
PENETRANCE = "analyses/penetrance/per_pair_penetrance_weighting.csv"
SANTINHA_TIERS = "labels/tables/santinha/tiers.csv"

KS = [10, 50, 100]
# dataset key -> (dataset, label set of the paper, seed-42 per-pair table), in the order of the
# random stream of the Wilcoxon bootstrap
DATASETS = {"shiD": ("Shi", "ED/ND", "per_pair_shiD_EDND.csv"),
            "santinha": ("Santinha", "validated", "per_pair_santinha_validated.csv"),
            "frangiehD": ("Frangieh", "ED/ND", "per_pair_frangiehD_EDND.csv"),
            "k562": ("Replogle essential", "ED/ND", "per_pair_k562_EDND.csv")}
# pooled scope per dataset (the row "all" pools the cell types; Replogle essential has one)
POOLED = {"shiD": "all", "santinha": "all", "frangiehD": "all", "k562": "K562"}
FIG5A_ORDER = ["shiD", "santinha", "frangiehD", "k562"]
DRAWN = ["Welch", "Wilcoxon", "gpAE-Welch (gpAE-NB)"]
B_WILCOXON, SEED_WILCOXON = 2000, 20261031


def paper_labels(m):
    """rows of the five-seed table with the paper's label set of each dataset"""
    return m[m.labels == m.dataset.map({k: v[1] for k, v in DATASETS.items()})]


# ------------------------------------------------------------------- Extended Data Fig. 5a
def partition_table(m):
    """per dataset x partition x K: Welch, Wilcoxon (seed-independent) and the five-seed mean of
    gpAE-Welch (gpAE-NB, gpAE-CRPS), and the highest of the three drawn tests"""
    m = paper_labels(m[m.metric == "ratio"])
    part = m[(m.scope_kind == "cell type") | ((m.dataset == "k562") & (m.scope == "K562"))]
    rows = []
    for (ds, sc, K), g in part[part.backbone != "-"].groupby(["dataset", "scope", "K"]):
        r = dict(dataset=DATASETS[ds][0], partition=sc, K=K)
        r["Welch"] = g[g.ref == "Welch"].ref_value.iloc[0]
        r["Wilcoxon"] = g[g.ref == "Wilcoxon"].ref_value.iloc[0]
        for bb in ("gpAE-NB", "gpAE-CRPS"):
            gg = g[(g.backbone == bb) & (g.ref == "Welch")].iloc[0]
            r[f"gpAE-Welch ({bb})"] = gg.gpae_mean
            r[f"{bb} n_seeds"] = gg.n_seeds
        vals = [r[c] for c in DRAWN]
        r["highest"] = DRAWN[int(np.argmax(vals))]
        r["gpae_welch_highest"] = bool(r["gpAE-Welch (gpAE-NB)"] == max(vals))
        rows.append(r)
    return pd.DataFrame(rows)


def highest_counts(t):
    """the main text's counts: combinations (partition x K) where gpAE-Welch is highest"""
    rows = []
    for names, label in ((("Shi", "Santinha"), "Shi and Santinha"),
                         (("Frangieh", "Replogle essential"), "Frangieh and Replogle essential")):
        s = t[t.dataset.isin(names)]
        rows += [dict(item="Main text; Extended Data Fig. 5a",
                      quantity=f"cell-type x K combinations where gpAE-Welch (gpAE-NB) has the "
                               f"highest DE evidence ratio of the three tests, {label}",
                      value=int(s.gpae_welch_highest.sum())),
                 dict(item="Main text; Extended Data Fig. 5a",
                      quantity=f"cell-type x K combinations, {label}", value=len(s))]
    return pd.DataFrame(rows, dtype=object)


# ------------------------------------------------------------------------------- Fig. 5a
def ratio(pp, col):
    return pp.loc[pp.pos, col].mean() / pp.loc[~pp.pos, col].mean()


def wilcoxon_minus_welch(per_pair, m, B=B_WILCOXON, seed=SEED_WILCOXON):
    """Wilcoxon minus Welch in the pooled DE evidence ratio per dataset and K, with a pair bootstrap
    (ED and ND pairs resampled separately within each cell type). per_pair: {key: seed-42 table}.
    The point estimate must equal minus the five-seed table's test part (Welch - Wilcoxon)."""
    m = paper_labels(m[m.metric == "ratio"])
    rng = np.random.default_rng(seed)
    rows = []
    for ds in DATASETS:
        pp = per_pair[ds].copy()
        pp["pos"] = pp.pos.astype(bool)
        groups = [(np.where((pp.ct == c) & pp.pos)[0], np.where((pp.ct == c) & ~pp.pos)[0])
                  for c in sorted(pp.ct.unique())]
        bs = {K: np.empty(B) for K in KS}
        for b in range(B):
            idx = np.concatenate([
                np.concatenate([p[rng.integers(0, len(p), len(p))] if len(p) else p,
                                n[rng.integers(0, len(n), len(n))] if len(n) else n])
                for p, n in groups])
            d = pp.iloc[idx]
            for K in KS:
                bs[K][b] = ratio(d, f"Wilcoxon_top{K}") - ratio(d, f"Welch_top{K}")
        for K in KS:
            est = ratio(pp, f"Wilcoxon_top{K}") - ratio(pp, f"Welch_top{K}")
            st = m[(m.dataset == ds) & (m.K == K) & (m.backbone == "-")
                   & (m.scope_kind == "pooled") & (m.scope == POOLED[ds])]
            stored = -float(st["mean"].iloc[0])          # stored test part = Welch - Wilcoxon
            if abs(est - stored) >= 1e-9:
                raise ValueError(f"{ds} K {K}: Wilcoxon - Welch {est} != five-seed table {stored}")
            rows.append(dict(key=ds, K=K, mean=est, ci_lo=np.percentile(bs[K], 2.5),
                             ci_hi=np.percentile(bs[K], 97.5)))
    return pd.DataFrame(rows)


def gpae_minus_welch(m, m100, bb="gpAE-NB"):
    """gpAE-Welch minus Welch in the pooled DE evidence ratio per dataset and K: five-seed mean and
    seed x pair CI (K = 10, 50 from the first run, K = 100 from the second)"""
    rows = []
    for ds in FIG5A_ORDER:
        lab, scope = DATASETS[ds][1], POOLED[ds]
        for K in KS:
            def sel(t):
                return t[(t.dataset == ds) & (t.labels == lab) & (t.scope == scope) & (t.K == K)
                         & (t.metric == "ratio") & (t.backbone == bb) & (t.ref == "Welch")]
            a = sel(m)
            assert len(a) == 1, (ds, K, len(a))
            a = a.iloc[0]
            lo, hi = a.ci_lo, a.ci_hi
            if K == 100:
                b = sel(m100)
                assert len(b) == 1, (ds, K, len(b))
                b = b.iloc[0]
                if abs(a["mean"] - b["mean"]) >= 1e-12:
                    raise ValueError(f"{ds} K 100: the two five-seed runs differ in the mean")
                lo, hi = b.ci_lo, b.ci_hi
            rows.append(dict(key=ds, K=K, mean=a["mean"], ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def fig5a_table(gpae, wilc, x):
    """the drawn points: per dataset and K, x and the two gains with their CIs"""
    rows = []
    for _, a in gpae.iterrows():
        b = wilc[(wilc.key == a.key) & (wilc.K == a.K)].iloc[0]
        name = DATASETS[a.key][0]
        rows.append(dict(dataset=name, K=a.K, x_responder=x[name], gpae_welch_gain=a["mean"],
                         gpae_lo=a.ci_lo, gpae_hi=a.ci_hi, wilcoxon_gain=b["mean"],
                         wilcoxon_lo=b.ci_lo, wilcoxon_hi=b.ci_hi))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    m = pd.read_csv(inp.path(FIVE_SEEDS))
    m100 = pd.read_csv(inp.path(FIVE_SEEDS_K100))
    per_pair = {ds: pd.read_csv(inp.path(PER_PAIR_42.format(v[2]))) for ds, v in DATASETS.items()}
    pen = strong_tier_table(pd.read_csv(inp.path(PENETRANCE), low_memory=False),
                            pd.read_csv(inp.path(SANTINHA_TIERS)))
    x = dict(zip(pen.dataset, pen.mixscape_ko))
    ed5a = partition_table(m)
    fig5a = fig5a_table(gpae_minus_welch(m, m100), wilcoxon_minus_welch(per_pair, m), x)
    os.makedirs(a.out_dir, exist_ok=True)
    fig5a.to_csv(os.path.join(a.out_dir, "fig5a.tsv"), sep="\t", index=False)
    ed5a.to_csv(os.path.join(a.out_dir, "ed_fig5a.tsv"), sep="\t", index=False)
    tn = highest_counts(ed5a)
    tn.to_csv(os.path.join(a.out_dir, "text_numbers.tsv"), sep="\t", index=False)
    print(fig5a.round(4).to_string(index=False))
    print(tn.to_string(index=False))
    print(f"[rank_ratio] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
