#!/usr/bin/env python3
"""DE evidence ratio of gpAE-Welch, Welch and Wilcoxon: the source data of Fig. 5a and Extended Data
Fig. 5a and the main text's "17 of 18" and "1 of 12".

The DE evidence ratio of a test is the mean S_K over ED pairs divided by that over ND pairs, with
S_K the mean -log10 p of a pair's K smallest gene p-values (Methods; Santinha: its 12
arrayed-validated pairs against the other 72). gpAE-Welch is gpAE-NB's pseudo-posterior-weighted
Welch test (five training seeds); Welch and Wilcoxon do not depend on the seed.

Fig. 5a, per dataset, test and K = 10, 50, 100: the pooled DE evidence ratio (gpAE-Welch: mean of
the five seeds) with a 95% CI from a seed x pair bootstrap. Each draw resamples the pairs with
replacement (ED and ND pairs separately within each cell type, the same pairs for the three tests)
and, for gpAE-Welch, the five seeds; B = 2,000, one numpy default_rng(20261123) for Santinha, Shi,
Replogle essential and Frangieh in turn. responder_fraction is the share of cells of the dataset's
strong perturbations that Mixscape classifies as responders (analyses/penetrance/). The panel draws
the rows with shown = True (K = 50): the datasets from left to right by responder_fraction, which is
printed below each name, and per test the ratio as a point with its CI as a bar.
Extended Data Fig. 5a, per dataset, cell type (Frangieh: condition; Replogle essential: one) and K:
the DE evidence ratios of Welch, Wilcoxon and gpAE-Welch (five-seed mean; gpAE-NB drawn, gpAE-CRPS
not) and the highest of the three drawn tests. The main text counts where gpAE-Welch is highest: 17
of 18 on Shi and Santinha, 1 of 12 on Frangieh and Replogle essential.

Inputs (inputs.tsv): the five-seed table of five_seeds.py, the per-pair tables of the five seeds,
and for responder_fraction the per-pair penetrance table of analyses/penetrance/ and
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
PER_PAIR = "analyses/rank_ratio/per_seed/seed{}/{}"
PENETRANCE = "analyses/penetrance/per_pair_penetrance_weighting.csv"
SANTINHA_TIERS = "labels/tables/santinha/tiers.csv"

KS = [10, 50, 100]
SEEDS = [42, 1, 2, 3, 4]
# dataset key -> (dataset, label set of the paper, per-pair table)
DATASETS = {"shiD": ("Shi", "ED/ND", "per_pair_shiD_EDND.csv"),
            "santinha": ("Santinha", "validated", "per_pair_santinha_validated.csv"),
            "frangiehD": ("Frangieh", "ED/ND", "per_pair_frangiehD_EDND.csv"),
            "k562": ("Replogle essential", "ED/ND", "per_pair_k562_EDND.csv")}
# pooled scope per dataset (the row "all" pools the cell types; Replogle essential has one)
POOLED = {"shiD": "all", "santinha": "all", "frangiehD": "all", "k562": "K562"}
DRAWN = ["Welch", "Wilcoxon", "gpAE-Welch (gpAE-NB)"]
# Fig. 5a: the tests (legend order) and their per-pair columns, the K drawn, and the order in which
# the datasets draw from the bootstrap's random stream
FIG5A_TESTS = {"gpAE-Welch": "gpAE-NB_top{}", "Welch": "Welch_top{}", "Wilcoxon": "Wilcoxon_top{}"}
K_SHOWN = 50
FIG5A_STREAM = ["santinha", "shiD", "k562", "frangiehD"]
B_FIG5A, SEED_FIG5A = 2000, 20261123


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
def ratio(v, pos):
    return v[pos].mean() / v[~pos].mean()


def fig5a_table(per_seed, m, resp, B=B_FIG5A, seed=SEED_FIG5A):
    """per dataset, test and K: the pooled DE evidence ratio (gpAE-Welch: five-seed mean) and its
    seed x pair bootstrap 95% CI. per_seed: {key: {seed: per-pair table}}; resp: {dataset:
    responder fraction}. The point estimates must equal the five-seed table."""
    m = paper_labels(m[m.metric == "ratio"])
    rng = np.random.default_rng(seed)
    rows = []
    for ds in FIG5A_STREAM:
        per = per_seed[ds]
        base = per[SEEDS[0]]
        for s, d in per.items():   # the same pairs in every seed; Welch and Wilcoxon do not depend on it
            if not (d[["ct", "pert", "pos"]].values == base[["ct", "pert", "pos"]].values).all():
                raise ValueError(f"{ds} seed {s}: the pairs differ from seed {SEEDS[0]}")
            for K in KS:
                for t in ("Welch", "Wilcoxon"):
                    c = FIG5A_TESTS[t].format(K)
                    if not np.allclose(d[c].values, base[c].values, rtol=0, atol=1e-12):
                        raise ValueError(f"{ds} seed {s}: {c} differs from seed {SEEDS[0]}")
        pos = base.pos.astype(bool).values
        groups = [np.where((base.ct.values == c) & (pos == p))[0]
                  for c in sorted(base.ct.unique()) for p in (True, False)]
        groups = [g for g in groups if len(g)]
        draws = [(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]),
                  rng.integers(0, len(SEEDS), len(SEEDS))) for _ in range(B)]
        name = DATASETS[ds][0]
        for K in KS:
            vals = {t: base[FIG5A_TESTS[t].format(K)].values for t in ("Welch", "Wilcoxon")}
            gp = np.array([per[s][FIG5A_TESTS["gpAE-Welch"].format(K)].values for s in SEEDS])
            seed_vals = np.array([ratio(g, pos) for g in gp])
            est = {"gpAE-Welch": seed_vals.mean(), "Welch": ratio(vals["Welch"], pos),
                   "Wilcoxon": ratio(vals["Wilcoxon"], pos)}
            st = m[(m.dataset == ds) & (m.K == K) & (m.scope_kind == "pooled") & (m.scope == POOLED[ds])
                   & (m.backbone == "gpAE-NB")].set_index("ref")
            stored = {"gpAE-Welch": st.loc["Welch", "gpae_mean"], "Welch": st.loc["Welch", "ref_value"],
                      "Wilcoxon": st.loc["Wilcoxon", "ref_value"]}
            for t in FIG5A_TESTS:
                if abs(est[t] - stored[t]) >= 1e-9:
                    raise ValueError(f"{name} K {K}: {t} {est[t]} != five-seed table {stored[t]}")
            bs = {t: np.empty(B) for t in FIG5A_TESTS}
            for b, (idx, sd) in enumerate(draws):
                p = pos[idx]
                bs["Welch"][b] = ratio(vals["Welch"][idx], p)
                bs["Wilcoxon"][b] = ratio(vals["Wilcoxon"][idx], p)
                bs["gpAE-Welch"][b] = np.mean([ratio(gp[s, idx], p) for s in sd])
            for t in FIG5A_TESTS:
                r = dict(dataset=name, responder_fraction=resp[name], K=K, test=t, value=est[t],
                         ci_lo=np.percentile(bs[t], 2.5), ci_hi=np.percentile(bs[t], 97.5),
                         n_pos=int(pos.sum()), n_neg=int((~pos).sum()), shown=K == K_SHOWN)
                if t == "gpAE-Welch":
                    r.update({f"seed{s}": v for s, v in zip(SEEDS, seed_vals)})
                rows.append(r)
    return pd.DataFrame(rows).sort_values("responder_fraction", kind="stable")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root (the paths of inputs.tsv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true", help="check sizes and md5s first")
    a = ap.parse_args()
    inp = Inputs(FOLDER, a.inputs, check=a.check_md5)
    m = pd.read_csv(inp.path(FIVE_SEEDS))
    per_seed = {ds: {s: pd.read_csv(inp.path(PER_PAIR.format(s, v[2]))) for s in SEEDS}
                for ds, v in DATASETS.items()}
    pen = strong_tier_table(pd.read_csv(inp.path(PENETRANCE), low_memory=False),
                            pd.read_csv(inp.path(SANTINHA_TIERS)))
    resp = dict(zip(pen.dataset, pen.mixscape_ko))
    ed5a = partition_table(m)
    fig5a = fig5a_table(per_seed, m, resp)
    os.makedirs(a.out_dir, exist_ok=True)
    fig5a.to_csv(os.path.join(a.out_dir, "fig5a.tsv"), sep="\t", index=False)
    ed5a.to_csv(os.path.join(a.out_dir, "ed_fig5a.tsv"), sep="\t", index=False)
    tn = highest_counts(ed5a)
    tn.to_csv(os.path.join(a.out_dir, "text_numbers.tsv"), sep="\t", index=False)
    print(fig5a[fig5a.shown].drop(columns=["shown"] + [f"seed{s}" for s in SEEDS])
          .round(3).to_string(index=False))
    print(tn.to_string(index=False))
    print(f"[rank_ratio] wrote {a.out_dir}")


if __name__ == "__main__":
    main()
