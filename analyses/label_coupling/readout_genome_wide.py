"""Label-coupling readout of Replogle genome-wide: AUPRC on the label half and on the independent
half, per method and seed, and the table of Supplementary Table 8.

pertscan labels the pairs on half A of the 50/50 split (3,045 calls among 8,916 pairs). Every
full-data latent of gpAE-NB, NB-VAE, gpAE-CRPS and CRPS (one per seed) is restricted to the cells
of half A (the label half) and of half B (the independent half) and scored against the half-A
labels. Per method and seed, the AUPRC of z on each half, and over seeds:
  drop        AUPRC(label half) - AUPRC(independent half), mean over seeds
  extra drop  drop(gpAE) - drop(its unweighted counterpart)
  lead        AUPRC(independent half) of gpAE minus that of its counterpart
CIs: two-level bootstrap (pairs resampled within label, seeds per method; each pair draw shared by
both halves and both methods), B 1,000, one seeded generator through statistics, tiers, contrasts
and draws in this order. Tier rows: one tier's positives against all negatives, by
n_deg_excl_target_list of the tier table (WEAK <= 5, MID 6 to 49, STRONG >= 50).
Checks (stop on failure): the same pairs and labels in every file and method; the vectorised
AUPRC equals scikit-learn's and the scorer's roc_summary.csv; with --main, the anchor rows (the
full-data gpAE-NB latent scored in the half-B configs) equal the benchmark's seed-42 gpAE-NB z.

Inputs: --scores, the scorer's output folder of the label-coupling configs (method names
<family>_h<A|B>); --tiers, labels/tables/replogle_genome_wide/tiers_detail.csv; --main (optional),
the scorer's output folder of the benchmark's seed-42 config. Outputs in --out-dir:
auprc_per_seed.tsv and table.tsv.

Example:
  python -m analyses.label_coupling.readout_genome_wide --scores scores \\
      --tiers labels/tables/replogle_genome_wide/tiers_detail.csv --out-dir readout/genome_wide
"""
import argparse
import os
import re
import sys
import glob

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

NAME = {"gpae_nb": "gpAE-NB", "nbvae": "NB-VAE", "gpae_crps": "gpAE-CRPS", "crps": "CRPS"}
CON = [("gpae_nb", "nbvae"), ("gpae_crps", "crps")]
TIERS = [("all", None), ("WEAK (<=5 DEGs)", lambda n: n <= 5),
         ("MID (6-49)", lambda n: (n >= 6) & (n <= 49)), ("STRONG (>=50)", lambda n: n >= 50)]
CONFIG = "replogle_genome_wide_label_coupling_half_"
RX = re.compile(r"^" + CONFIG + r"([ab])_seed(\d+)_cal_(l2|energy|silhouette)$")
MAIN = "replogle_genome_wide_benchmark_seed42_cal_{stat}/metrics/per_pert_z.csv"
N_PAIRS, N_POS = 8916, 3045
SEED = 20261105


def ap(y, s):
    """scikit-learn's average_precision_score (ties grouped by score), vectorised."""
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    s = s[o]
    last = np.r_[np.diff(s) != 0, True]
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    return float(np.sum(np.diff(np.r_[0.0, tp / y.sum()]) * (tp / (tp + fp))))


def die(msg):
    sys.exit(f"FATAL: {msg}")


def load(scores):
    """{(stat, half, seed, family): z}, anchors, pair keys and labels; checked."""
    files = {}
    for d in sorted(glob.glob(f"{scores}/{CONFIG}*")):
        m = RX.match(os.path.basename(d))
        if m and os.path.exists(f"{d}/metrics/per_pert_z.csv"):
            files[(m.group(3), m.group(1).upper(), int(m.group(2)))] = f"{d}/metrics"
    if not files:
        die(f"no score folders under {scores}")
    keys = y = None
    Z, anchors = {}, {}
    for (stat, half, seed), d in files.items():
        t = pd.read_csv(f"{d}/per_pert_z.csv")
        if not t["in_eval"].astype(bool).all():
            die(f"{d}: rows with in_eval False")
        for meth, g in t.groupby("method", sort=False):
            g = g.sort_values(["cell_type", "perturbation"])
            k = list(zip(g["cell_type"].astype(str), g["perturbation"].astype(str)))
            lab = g["is_tp"].astype(bool).to_numpy()
            if keys is None:
                keys, y = k, lab.astype(float)
                if len(keys) != N_PAIRS or int(y.sum()) != N_POS:
                    die(f"{len(keys)} pairs / {int(y.sum())} positives")
            if k != keys or not np.array_equal(lab, y.astype(bool)):
                die(f"{d} {meth}: pairs or labels differ")
            z = g["z"].to_numpy(float)
            if not np.isfinite(z).all():
                die(f"{d} {meth}: non-finite z")
            if meth.startswith("anchor_"):
                anchors[(stat, half, seed, meth)] = z
                continue
            mm = re.match(r"^(gpae_nb|nbvae|gpae_crps|crps)_h([AB])$", meth)
            if not mm or mm.group(2) != half:
                die(f"{d}: unexpected method {meth}")
            Z[(stat, half, seed, mm.group(1))] = z
        rs = f"{d}/roc_summary.csv"
        if os.path.exists(rs):   # the scorer's own AUPRC must equal ours
            for _, r in pd.read_csv(rs).iterrows():
                if r["score"] != "z":
                    continue
                zz = (anchors.get((stat, half, seed, r["method"]))
                      if r["method"].startswith("anchor_")
                      else Z.get((stat, half, seed, re.sub(r"_h[AB]$", "", r["method"]))))
                if zz is not None and abs(ap(y, zz) - r["auprc"]) > 1e-9:
                    die(f"{d} {r['method']}: AUPRC != roc_summary")
    z0 = next(iter(Z.values()))
    if abs(ap(y, z0) - average_precision_score(y, z0)) > 1e-12:
        die("vectorised AP != sklearn")
    return Z, anchors, keys, y


def check_anchors(anchors, keys, main):
    """the full-data gpAE-NB latent scored in a half-B config == the benchmark's seed-42 z"""
    log = []
    for (stat, half, seed, meth), z in anchors.items():
        f = os.path.join(main, MAIN.format(stat=stat))
        if not os.path.exists(f):
            log.append(f"{stat}: benchmark scores not present, anchor not checked")
            continue
        t = pd.read_csv(f)
        t = t[t["method"] == "nbvae_L3_final"].sort_values(["cell_type", "perturbation"])
        if list(zip(t["cell_type"].astype(str), t["perturbation"].astype(str))) != keys:
            die(f"anchor {stat}: pairs differ")
        dz = float(np.max(np.abs(t["z"].to_numpy(float) - z)))
        if dz > 1e-9:
            die(f"anchor {stat}: max |dz| {dz:.3g} vs the benchmark's seed-42 gpAE-NB z")
        log.append(f"{stat}: anchor ({meth}, half {half}, seed {seed}) max |dz| = {dz:.2g}")
    return log


def readout(Z, keys, y, ndeg, B):
    rng = np.random.default_rng(SEED)
    perseed, table, warn = [], [], []
    for stat in ("l2", "energy", "silhouette"):
        seeds = sorted({s for (st, h, s, f) in Z if st == stat})
        seeds = [s for s in seeds if all((stat, h, s, f) in Z for h in "AB" for f in NAME)]
        if not seeds:
            continue
        M = {(h, f): np.stack([Z[(stat, h, s, f)] for s in seeds]) for h in "AB" for f in NAME}
        ns = len(seeds)
        for tname, tf in TIERS:
            cols = (np.arange(len(keys)) if tf is None
                    else np.where((y == 0) | ((y == 1) & tf(ndeg)))[0])
            pos, neg = cols[y[cols] == 1], cols[y[cols] == 0]
            A = {hf: np.array([ap(y[cols], M[hf][r, cols]) for r in range(ns)]) for hf in M}
            for (h, f), v in A.items():
                for s, x in zip(seeds, v):
                    perseed.append((stat, tname, f"half {h}", NAME[f], s, x, len(pos), len(cols)))
            for g, b in CON:
                obs = dict(gA=A[("A", g)].mean(), gB=A[("B", g)].mean(), bA=A[("A", b)].mean(),
                           bB=A[("B", b)].mean())
                ext_o = (obs["gA"] - obs["gB"]) - (obs["bA"] - obs["bB"])
                lead_o = obs["gB"] - obs["bB"]
                ext, lead = np.empty(B), np.empty(B)
                for i in range(B):
                    c = np.r_[pos[rng.integers(0, len(pos), len(pos))],
                              neg[rng.integers(0, len(neg), len(neg))]]
                    rg, rb = rng.integers(0, ns, ns), rng.integers(0, ns, ns)
                    v = {hf: np.array([ap(y[c], M[hf][r, c]) for r in range(ns)])
                         for hf in [("A", g), ("B", g), ("A", b), ("B", b)]}
                    gA, gB = v[("A", g)][rg].mean(), v[("B", g)][rg].mean()
                    bA, bB = v[("A", b)][rb].mean(), v[("B", b)][rb].mean()
                    ext[i] = (gA - gB) - (bA - bB)
                    lead[i] = gB - bB
                elo, ehi = np.percentile(ext, [2.5, 97.5])
                llo, lhi = np.percentile(lead, [2.5, 97.5])
                for nm, o, lo, hi in (("extra drop", ext_o, elo, ehi), ("lead", lead_o, llo, lhi)):
                    if not (lo - 1e-9 <= o <= hi + 1e-9):
                        warn.append(f"{stat} {tname} {NAME[g]} vs {NAME[b]} {nm}: {o:+.4f} outside "
                                    f"[{lo:+.4f}, {hi:+.4f}]")
                table.append(dict(
                    statistic=stat, dataset="Replogle genome-wide", tier=tname,
                    comparison=f"{NAME[g]} vs {NAME[b]}", n_seeds=ns,
                    seeds=",".join(map(str, seeds)),
                    label_half_positives=len(pos), n_pairs=len(cols),
                    gpAE_auprc_label_half=obs["gA"], gpAE_auprc_independent_half=obs["gB"],
                    gpAE_drop=obs["gA"] - obs["gB"], backbone_auprc_label_half=obs["bA"],
                    backbone_auprc_independent_half=obs["bB"], backbone_drop=obs["bA"] - obs["bB"],
                    extra_drop_gpAE=ext_o, extra_drop_lo=elo, extra_drop_hi=ehi,
                    lead_independent_half=lead_o, lead_lo=llo, lead_hi=lhi))
            print(f"{stat} {tname}: done ({ns} seed(s))", flush=True)
    return perseed, table, warn


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scores", required=True, help="folder of the scorer's output folders")
    p.add_argument("--tiers", required=True, help="tier table with n_deg_excl_target_list")
    p.add_argument("--main", help="the scorer's output folder of the benchmark's seed-42 config, "
                                  "for the anchor check")
    p.add_argument("--B", type=int, default=1000)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    if os.path.exists(a.out_dir):
        die(f"{a.out_dir} exists")
    Z, anchors, keys, y = load(a.scores)
    for line in (check_anchors(anchors, keys, a.main) if a.main else []):
        print(line)
    tt = pd.read_csv(a.tiers)
    tn = dict(zip(zip(tt["ct"].astype(str), tt["pert"].astype(str)), tt["n_deg_excl_target_list"]))
    if any(k not in tn for k in keys):
        die("pairs missing from the tier table")
    ndeg = np.array([tn[k] for k in keys])
    perseed, table, warn = readout(Z, keys, y, ndeg, a.B)
    os.makedirs(a.out_dir)
    pd.DataFrame(perseed, columns=["statistic", "tier", "half", "method", "seed", "auprc", "n_pos",
                                   "n_pairs"]).to_csv(f"{a.out_dir}/auprc_per_seed.tsv", sep="\t",
                                                      index=False)
    pd.DataFrame(table).to_csv(f"{a.out_dir}/table.tsv", sep="\t", index=False)
    for w in warn:
        print("WARNING", w)


if __name__ == "__main__":
    main()
