"""The splits of the held-out pilot screens: one role per mouse and split (Shi; reads cell
metadata only).

Every cell gets one role per split, given by its mouse (obs `source`):
  V         held out: never used to rank, only to test whether a top-ranked perturbation replicates;
  P1a, P1b  the two halves of the pilot with a quarter of the mice (shallow, P1 = P1a + P1b), each a
            pilot with an eighth of the mice (eighth_a, eighth_b);
  P2x       the quarter that the pilot with half of the mice (deep, P1 + P2x) adds.
The 74 mice are split in half within batch (a mouse's batch is the batch holding most of its cells).
Of 5,000 random batch-stratified splits drawn with the split's seed (1, 2, 3), the one with the
smallest imbalance is kept: the largest deviation from one half over six shares (cells and control
cells of each of the three cell types). A coin flip makes one half V. The other half is split the
same way into P1 and P2x, and P1 again into P1a and P1b, with a seed of its own (1001, 1002, 1003)
and a coin flip for which half is P1a. Control cells follow their mouse. Held-out mice share guides
with the pilot: the design holds out animals, not reagents.

The universe of perturbations is the 6,043 tested pairs of the master table (pertscan_vs_etest),
250 of them true negatives (Safe_target).

Writes into --out (the files summarise.py reads from the deposit's splits/ folder):
  shi_universe.tsv               partition, arm, tn
  shi_mouse_roles.tsv            split, source (mouse), batch, role (V, P1a, P1b, P2x) and role_1215,
                                 the role before P1 was halved (V, P1, P2x)
  shi_split_summary.tsv          per split and cell type: the imbalances, mice, cells and controls
                                 of V, P1 and P2x
  shi_split_summary_eighth.tsv   the same for V, P1a, P1b and P2x, with the imbalance of P1a and P1b
  shi_pair_cells_by_role.tsv.gz  cells of each pair per split and role (V, P1a, P1b, P2x)

    python -m analyses.heldout_pilot.make_splits --h5ad shi_label_input.h5ad \\
        --master <deposit root>/analyses/pertscan_vs_etest/master/master_shi.tsv --out splits
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

SHI_SEEDS = (1, 2, 3)
EIGHTH_SEEDS = (1001, 1002, 1003)     # per split: the halving of P1 into P1a and P1b
ROLES = ["V", "P1a", "P1b", "P2x"]
N_CAND = 5000
OBS_COLS = ["predicted_group", "gene_target", "source", "batch"]


def best_half(units, rng, n_cand=N_CAND):
    """units: DataFrame indexed by mouse with column 'batch' and share columns. Returns (A, B, imbalance)."""
    cols = [c for c in units.columns if c != "batch"]
    tot = units[cols].sum()
    best = None
    for _ in range(n_cand):
        a = []
        for _, g in units.groupby("batch", sort=True):
            ids = rng.permutation(g.index.values)
            k = len(ids) // 2 + (rng.random() < 0.5 if len(ids) % 2 else 0)
            a.extend(ids[:k])
        a = np.array(sorted(a))
        sh = units.loc[a, cols].sum() / tot
        imb = float((sh - 0.5).abs().max())
        if best is None or imb < best[2]:
            best = (a, np.array(sorted(set(units.index) - set(a))), imb)
    return best


def shi_splits(obs, master):
    uni = set(zip(master.partition_label, master.arm))
    o = obs[["obs_name", "predicted_group", "gene_target", "source", "batch"]].copy()
    keep = o.gene_target.eq("Non_target") | pd.Series(list(zip(o.predicted_group, o.gene_target))).isin(uni).values
    o = o[keep].reset_index(drop=True)
    o["is_ctrl"] = o.gene_target.eq("Non_target")
    cts = sorted(o.predicted_group.unique())
    per = pd.concat([o.groupby(["source", "predicted_group"]).size().unstack(fill_value=0).add_prefix("cells|"),
                     o[o.is_ctrl].groupby(["source", "predicted_group"]).size().unstack(fill_value=0).add_prefix("ctrl|")],
                    axis=1).fillna(0)
    per["batch"] = o.groupby("source").batch.agg(lambda s: s.value_counts().index[0])
    rows, summ, summ8 = [], [], []
    for seed, seed8 in zip(SHI_SEEDS, EIGHTH_SEEDS):
        rng = np.random.default_rng(seed)
        a, b, imb1 = best_half(per, rng)
        v, p = (a, b) if rng.random() < 0.5 else (b, a)
        a2, b2, imb2 = best_half(per.loc[p], rng)
        p1, p2 = (a2, b2) if rng.random() < 0.5 else (b2, a2)
        role = pd.Series("V", index=per.index)
        role[p1] = "P1"
        role[p2] = "P2x"
        # the pilots with an eighth of the mice: P1 halved within batch in the same way
        rng8 = np.random.default_rng(seed8)
        h1, h2, imb3 = best_half(per.loc[role.index[role == "P1"]], rng8)
        p1a, p1b = (h1, h2) if rng8.random() < 0.5 else (h2, h1)
        role8 = role.copy()
        role8[p1a] = "P1a"
        role8[p1b] = "P1b"
        rows.append(pd.DataFrame({"split": f"s{seed}", "source": per.index, "batch": per.batch.values,
                                  "role": role8.values, "role_1215": role.values}))
        r = o.source.map(role)
        r8 = o.source.map(role8)
        for ct in cts:
            m = o.predicted_group.eq(ct)
            d = {"split": f"s{seed}", "cell_type": ct, "imbalance_V_vs_P": round(imb1, 4), "imbalance_P1_vs_P2x": round(imb2, 4)}
            for rr in ("V", "P1", "P2x"):
                d[f"mice_{rr}"] = int((role == rr).sum())
                d[f"cells_{rr}"] = int((m & r.eq(rr) & ~o.is_ctrl).sum())
                d[f"ctrl_{rr}"] = int((m & r.eq(rr) & o.is_ctrl).sum())
            summ.append(d)
            d = {"split": f"s{seed}", "cell_type": ct, "imbalance_P1a_vs_P1b": round(imb3, 4)}
            for rr in ROLES:
                d[f"mice_{rr}"] = int((role8 == rr).sum())
                d[f"cells_{rr}"] = int((m & r8.eq(rr) & ~o.is_ctrl).sum())
                d[f"ctrl_{rr}"] = int((m & r8.eq(rr) & o.is_ctrl).sum())
            summ8.append(d)
    mouse_roles = pd.concat(rows, ignore_index=True).sort_values(["split", "source"])
    return mouse_roles, pd.DataFrame(summ), pd.DataFrame(summ8), o


def shi_pair_counts(o, mouse_roles):
    out = []
    for s, g in mouse_roles.groupby("split"):
        role = o.source.map(dict(zip(g.source, g.role)))
        t = o[~o.is_ctrl].assign(role=role[~o.is_ctrl].values).groupby(["predicted_group", "gene_target", "role"]).size()
        t = t.unstack(fill_value=0).reindex(columns=ROLES, fill_value=0).reset_index()
        t.insert(0, "split", s)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def universe_of(master):
    """The experiment's perturbations, the tested pairs of the master table: partition, arm, tn."""
    return pd.DataFrame({"partition": master.partition_label.astype(str), "arm": master.arm.astype(str),
                         "tn": master.nontargeting.astype(str).eq("True")})


def read_obs(h5ad):
    """obs_name and OBS_COLS of an h5ad as strings, missing values kept missing; X is never read."""
    with h5py.File(h5ad, "r") as f:
        obs = read_elem(f["obs"])
    o = obs[OBS_COLS].apply(lambda c: c.astype(str).where(c.notna()))
    o.insert(0, "obs_name", obs.index.astype(str))
    return o.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the Shi label input (only its cell metadata is read)")
    ap.add_argument("--master", required=True, help="master_shi.tsv of pertscan_vs_etest")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(args.master, sep="\t", low_memory=False)
    mouse_roles, summ, summ8, o = shi_splits(read_obs(args.h5ad), master)
    pc = shi_pair_counts(o, mouse_roles)
    universe_of(master).to_csv(out / "shi_universe.tsv", sep="\t", index=False)
    mouse_roles.to_csv(out / "shi_mouse_roles.tsv", sep="\t", index=False)
    summ.to_csv(out / "shi_split_summary.tsv", sep="\t", index=False)
    summ8.to_csv(out / "shi_split_summary_eighth.tsv", sep="\t", index=False)
    pc.to_csv(out / "shi_pair_cells_by_role.tsv.gz", sep="\t", index=False)
    print(summ8.to_string())


if __name__ == "__main__":
    main()
