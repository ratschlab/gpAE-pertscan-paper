"""Source data of Fig. 2e, Extended Data Fig. 2e and Supplementary Table 15: the held-out pilot
screens in Shi.

Each of three splits holds out half of the mice (V) and runs pilots on part of the other half
(make_splits.py): an eighth of the mice (P1a, depth "eighth_a", and P1b, "eighth_b", so two pilots
per split), a quarter (P1a + P1b, "shallow") or half (P1a + P1b + P2x, "deep"). Six rankings order
a pilot's evaluable perturbations (>= 10 pilot and >= 10 held-out cells): pertscan (q, then -z), the
E-test on 50 or 100 PCs (q, then p, then -edist_z), the pilot's Wilcoxon DEG count (-count, then
the smallest gene p) and TRADE's transcriptome-wide impact (run_trade.R), by the impact's z-score
(-z, then -impact; "TRADE") or by the impact (-impact, then -z; "TRADE_TI"). z is the impact over
its jackknife standard error and is missing with fewer than three pilot mice or a standard error of
0; those perturbations are ranked last. The held-out cells of every evaluable perturbation are tested
once per readout, whichever ranking lists it (run_replication.py, run_etest.py): on the pilot's gene
signature (sig) and along the pilot's mean shift in the E-test's 50- or 100-PC space (pc50, pc100),
against the held-out controls (_nt) or the held-out cells of the true-negative perturbations (_tn).
A perturbation replicates when that one-sided permutation test (labels shuffled within mouse) gives
p < 0.05.

The lists of each ranking are its top N targeting perturbations (N = 10 ... 500), its own calls
(q < 0.05, or at least one DEG; for TRADE, BH q < 0.05 of the one-sided p of z over the pilot's
perturbations of a cell type, p = 1 where z is missing), the targeting perturbations it ranks
above its k-th true negative (k = 1 ... 11) and those within a target-decoy FDR of 10% or 20% (true
negatives as decoys).
Replicated perturbations are counted per list and pilot and averaged over the pilots of a size
(six with an eighth of the mice, three with a quarter or half). Uncertainty comes from one two-level
bootstrap (2,000 draws) shared by all pilots, which resamples the target genes (a gene's
perturbations in the three cell types together, lists recomputed) and the held-out mice (Poisson
weights on the per-mouse moments of the permutation test, through its normal approximation).
pertscan is ahead of another ranking at a given N when the 95% interval of the difference excludes
0 in its favor on the gene signature and on the PC readout. The differences against TRADE add the
pilots' draws exactly (float64, a bound within 1e-9 of 0 is 0); the others add float32 quotients,
which can move a bound of exactly 0 by about 2e-6. With an eighth of the mice, each
interval is also given widened by the variation between the two pilots of a split (*_wide,
verdict_with_pilot_variance). The reference is the held-out controls unless the true negatives
replicate more often than 10% against them (rule 1), and it is the controls at every pilot size.
A pilot's follow-ups are the number of its top-ranked targeting perturbations needed to obtain 50
or 100 replicated ones (L_50, L_100).

Reads only the files listed in inputs.tsv (the per-pair tables of run_pertscan.py, run_etest.py,
run_replication.py and run_trade.R, the per-mouse moments and the split files) and writes into
--out-dir:
  lists.tsv, calibration.tsv, rule1_reference.tsv, bootstrap_topN.tsv, verdicts.tsv, follow_ups.tsv
      the analysis tables (4 significant digits). Tables per pilot give its depth (eighth_a,
      eighth_b, shallow, deep), tables per pilot size the size (eighth, shallow, deep);
  fig2e.tsv, ed_fig2e.tsv, fig2e_median_cells.tsv, supp_table_15.tsv, text_numbers.tsv
      the paper's items, computed from the analysis tables as written. fig2e.tsv carries each
      ranking's own 95% interval (ci95_*) and the drawn difference-adjusted bands (cmp95_*): each
      curve carries half of the interval of the paired difference pertscan - E-test (50 PCs),
      centered on its own point, so the two bands separate where that interval excludes 0.
      fig2e_median_cells.tsv gives the median pilot cells per evaluable perturbation and cell type
      at each pilot size and in the full screen (the column labels of Fig. 2e and Extended Data
      Fig. 2e).

    python -m analyses.heldout_pilot.summarise --inputs <deposit root> --out-dir out
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from analyses.common.deposit import Inputs
from analyses.heldout_pilot.pilot_common import DEPTHS as ROLES_OF      # pilot depth -> its roles
from analyses.heldout_pilot.pilot_common import PARTITIONS

HERE = Path(__file__).resolve().parent
DEP = "analyses/heldout_pilot"
PAIRS = f"{DEP}/pairs"
SPLIT_DIR = f"{DEP}/splits"

ALPHA = 0.05
N_MIN = 10
N_BOOT = 2000
BOOT_SEED = 20261215
N_GRID = [10, 25, 50, 75, 100, 150, 200, 300, 400, 500]
N_MAIN = [50, 100, 200]
K_GRID = list(range(11))
FDR_LEVELS = [0.10, 0.20]
L_GRID = [50, 100]          # follow-ups: replicated perturbations to obtain
RANK = {  # test -> (columns, ascending)
    "pertscan": (["ps_q", "ps_z"], [True, False]),
    "E50": (["q_50", "p_50", "edist_z_50"], [True, True, False]),
    "E100": (["q_100", "p_100", "edist_z_100"], [True, True, False]),
    "DEG": (["pilot_deg_n", "pilot_deg_minp"], [False, True]),
    "TRADE": (["trade_z", "trade_ti"], [False, False]),
    "TRADE_TI": (["trade_ti", "trade_z"], [False, False]),
}
OWN = {"pertscan": lambda g: g.ps_q < .05, "E50": lambda g: g.q_50 < .05, "E100": lambda g: g.q_100 < .05,
       "DEG": lambda g: g.pilot_deg_n >= 1, "TRADE": lambda g: g.trade_q < .05, "TRADE_TI": lambda g: g.trade_q < .05}
TRADE = ("TRADE", "TRADE_TI")      # rank values missing by design (no z); differences from exact sums
COMPARATORS = ("E50", "E100", "DEG", "TRADE_TI", "TRADE")       # pertscan minus each
READ = {"sig_nt": "rep_sig_p", "sig_tn": "rep_sig_tn_p", "pc50_nt": "rep_pc50_nt_p", "pc50_tn": "rep_pc50_tn_p",
        "pc100_nt": "rep_pc100_nt_p", "pc100_tn": "rep_pc100_tn_p", "sigW_nt": "rep_sigW_p", "all_nt": "rep_all_p",
        "pc50kt_nt": "rep_pc50_kt_nt_p", "pc100kt_nt": "rep_pc100_kt_nt_p"}
BOOT_READ = ["sig_nt", "sig_tn", "pc50_nt", "pc50_tn", "pc100_nt", "pc100_tn"]
KEY = ["partition", "arm"]
Z95 = norm.ppf(1 - ALPHA)          # the bootstrap's one-sided test
Z975 = norm.ppf(1 - ALPHA / 2)     # the between-pilot widening (two-sided)
ROLES = ["V", "P1a", "P1b", "P2x"]
SPLITS = ["s1", "s2", "s3"]
SIZES = {"eighth": ("eighth_a", "eighth_b"), "shallow": ("shallow",), "deep": ("deep",)}   # size -> its pilots
SIZE_OF = {p: size for size, pilots in SIZES.items() for p in pilots}
PILOTS = {size: [(s, p) for s in SPLITS for p in pilots] for size, pilots in SIZES.items()}   # in this order

# the paper's items
FIG_READOUTS = [("sig_nt", "gene signature"), ("pc50_nt", "PC space")]
FIG2_TESTS = [("E50", "E-test"), ("pertscan", "pertscan")]      # Fig. 2e calls the 50-PC E-test "E-test"
ED2_TESTS = [("TRADE", "TRADE, z-score"), ("TRADE_TI", "TRADE, impact"), ("DEG", "DEG count"),
             ("E100", "E-test, 100 PCs"), ("E50", "E-test, 50 PCs"), ("pertscan", "pertscan")]
ST_SETTINGS = [("shi", "eighth", "Shi, an eighth of the mice"), ("shi", "shallow", "Shi, a quarter of the mice"),
               ("shi", "deep", "Shi, half of the mice")]
ST_COMPS = [("E50", "E-test, 50 PCs"), ("E100", "E-test, 100 PCs"), ("DEG", "DEG count")]
ST_RANKINGS = [("pertscan", "pertscan"), ("E50", "E-test, 50 PCs"), ("E100", "E-test, 100 PCs"), ("DEG", "DEG count")]
ST_READOUTS = ["sig_nt", "pc50_nt", "pc100_nt"]
ST_TRADE = [("TRADE_TI", "TRADE, impact"), ("TRADE", "TRADE, z-score")]
N_TRADE = [50, 100, 200, 300, 400, 500]       # part e


# ------------------------------------------------------------------------------------------- inputs

def cat(paths):
    return pd.concat([pd.read_csv(f, sep="\t") for f in paths], ignore_index=True)


def listed(inp, path):
    """The listed input at a path inside the deposit root."""
    return inp.path(Path(path).relative_to(inp.root).as_posix())


def load(inp):
    key = ["dataset", "split", "depth", "partition", "arm"]
    ps = cat(inp.glob(f"{PAIRS}/pertscan/*/*/*/*/pertscan_pairs.tsv")).rename(
        columns={"z_l2": "ps_z", "qval_l2_sam": "ps_q"})
    et = cat(inp.glob(f"{PAIRS}/etest/*/*/*/*/etest_pairs.tsv"))
    rp = cat(inp.glob(f"{PAIRS}/replication/*/*/*/*/replication_pairs.tsv"))
    for name, t in (("pertscan", ps), ("etest", et), ("replication", rp)):
        if t.duplicated(key).any():
            raise SystemExit(f"duplicate pairs in {name}")
    # outer merges sort the pairs by key: a pilot's pairs by cell type and target, the order that breaks ties
    d = ps.merge(et, on=key, how="outer", indicator="m1", suffixes=("", "_et"))
    d = d.merge(rp, on=key, how="outer", indicator="m2", suffixes=("", "_rp"))
    bad = d[(d.m1 != "both") | (d.m2 != "both")]
    if len(bad):
        raise SystemExit(f"{len(bad)} pairs not in all three tables:\n{bad[key + ['m1', 'm2']].head()}")
    same = ["tn", "n_pilot", "n_val"]
    for c in same:
        for suf in ("_et", "_rp"):
            if (d[c].astype(str) != d[c + suf].astype(str)).any():
                raise SystemExit(f"{c} differs between the pertscan and the {suf[1:]} tables")
    d = d.drop(columns=["m1", "m2"] + [c + suf for c in same for suf in ("_et", "_rp")])
    if set(d.depth) - set(SIZE_OF):
        raise SystemExit(f"unknown pilot depths {sorted(set(d.depth) - set(SIZE_OF))}")
    d["tn"] = d["tn"].astype(str).eq("True")
    tr = load_trade(inp, key)
    kd, kt = set(map(tuple, d[key].values)), set(map(tuple, tr[key].values))
    if kd != kt:
        raise SystemExit(f"{len(kd - kt)} pairs without a TRADE row, {len(kt - kd)} TRADE rows of other pairs")
    d = d.merge(tr, on=key, how="left", validate="one_to_one", suffixes=("", "_tr"))     # keeps the order
    for c in ("tn", "n_pilot", "n_val"):
        if (d[c] != d[c + "_tr"]).any():
            raise SystemExit(f"{c} differs between the pertscan and the TRADE tables")
    d = d.drop(columns=[c + "_tr" for c in ("tn", "n_pilot", "n_val")])
    for r, col in READ.items():
        d[r] = d[col] < ALPHA
    d["nodeg"] = d.pilot_deg_n == 0
    return d


def load_trade(inp, key):
    """TRADE per pair (run_trade.R, merge_trade.py): the transcriptome-wide impact (trade_ti), its z-score over the
    jackknife standard error (trade_z), the one-sided p of z (trade_p) and the BH q of p over the pilot's pairs of a
    cell type (trade_q, with p = 1 where z is missing)."""
    t = cat(inp.glob(f"{PAIRS}/trade/*/*/*/*/trade_pairs.tsv"))
    if t.duplicated(key).any():
        raise SystemExit("duplicate pairs in trade")
    t = t.rename(columns={"ti": "trade_ti", "z": "trade_z", "p": "trade_p", "status": "trade_status",
                          "status_jk": "trade_status_jk"})
    t["tn"] = t["tn"].astype(str).str.upper().eq("TRUE")
    t["trade_q"] = np.nan
    for _, g in t.groupby(["split", "depth", "partition"]):
        t.loc[g.index, "trade_q"] = multipletests(g.trade_p.fillna(1.0).values, method="fdr_bh")[1]
    return t[key + ["tn", "n_pilot", "n_val", "trade_ti", "trade_z", "trade_p", "trade_q", "trade_status",
                    "trade_status_jk"]]


def load_strata(inp):
    """(dataset, split, depth, readout) -> {(partition, arm): (D, V, mice)}: the per-mouse moments of the
    held-out tests."""
    out = {}
    for f in inp.glob(f"{PAIRS}/replication/shi/*/*/*/replication_strata.npz"):
        split = f.parts[-4]
        z = np.load(f, allow_pickle=False)
        part = pd.read_csv(listed(inp, f.with_name("replication_pairs.tsv")), sep="\t",
                           usecols=["partition"]).partition.iloc[0]
        mice = z["strata"]
        for depth in sorted(k[:-len("_arms")] for k in z.files if k.endswith("_arms")):   # the file's pilots
            arms = z[f"{depth}_arms"]
            for r in ("sig_nt", "sig_tn"):
                Dm, Vm = z[f"{depth}_{r}_D"], z[f"{depth}_{r}_V"]
                out.setdefault(("shi", split, depth, r), {}).update({(part, a): (Dm[i], Vm[i], mice) for i, a in enumerate(arms)})
    for f in inp.glob(f"{PAIRS}/etest/shi/*/*/*/etest_strata.npz"):
        split, depth = f.parts[-4], f.parts[-3]
        z = np.load(f, allow_pickle=False)
        part = pd.read_csv(listed(inp, f.with_name("etest_pairs.tsv")), sep="\t",
                           usecols=["partition"]).partition.iloc[0]
        for k in (50, 100):
            for ref in ("nt", "tn"):
                Dm, Vm = z[f"pc{k}_{ref}_D"], z[f"pc{k}_{ref}_V"]
                out.setdefault(("shi", split, depth, f"pc{k}_{ref}"), {}).update(
                    {(part, a): (Dm[i], Vm[i], z["strata"]) for i, a in enumerate(z["arms"])})
    return out


def tests_in(d):
    return [t for t in RANK if all(c in d.columns for c in RANK[t][0]) and d[RANK[t][0][0]].notna().any()]


def check_inputs(d, strata):
    """Stops on an incomplete grid, missing mouse moments or NaN primary readouts; reports the rest."""
    issues, notes = [], []
    want = len(SPLITS) * len(SIZE_OF) * len(PARTITIONS)
    for ds, g in d.groupby("dataset"):
        n = g.groupby(["split", "depth", "partition"]).ngroups
        if n != want:
            issues.append(f"{ds}: {n} of {want} (split, depth, partition) groups")
        for (split, depth), gg in g.groupby(["split", "depth"]):
            for t in tests_in(d):
                miss = int(gg[RANK[t][0][0]].isna().sum())
                if miss and t not in TRADE:
                    issues.append(f"{ds} {split} {depth}: {miss} pairs without a {t} rank value")
            if gg.trade_ti.isna().any() or (gg.trade_status != "ok").any():
                issues.append(f"{ds} {split} {depth}: TRADE did not fit every pair")
            for r in BOOT_READ:
                S = strata.get((ds, split, depth, r), {})
                gt = gg[~gg.tn]   # the bootstrap uses targeting pairs only
                lost = sum((p_, a_) not in S for p_, a_ in zip(gt.partition, gt.arm))
                if lost:
                    issues.append(f"{ds} {split} {depth} {r}: {lost} pairs without mouse moments")
    for r, col in READ.items():
        miss = int(d[col].isna().sum())
        if miss:
            (issues if r in BOOT_READ else notes).append(f"readout {r}: {miss} pairs with NaN p (counted as not replicated)")
    notes.append(f"TRADE: {int(d.trade_z.isna().sum())} pairs without a z-score (ranked last by the z-score)")
    for m in notes:
        print("NOTE:", m)
    if issues:
        raise SystemExit("incomplete inputs:\n  " + "\n  ".join(issues))


def check_splits(d, inp):
    """The per-pair tables agree with the split files: each (split, pilot depth, cell type) holds
    exactly the universe's pairs with >= 10 pilot and >= 10 held-out cells by the split files' cell
    counts, with those counts and the universe's true-negative flags. The quarter's mice are the two
    eighths' (shi_split_summary.tsv and shi_split_summary_eighth.tsv)."""
    u = pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_universe.tsv"), sep="\t", dtype=str)
    u["tn"] = u.tn.eq("True")
    pc = pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_pair_cells_by_role.tsv.gz"), sep="\t",
                     dtype={"predicted_group": str, "gene_target": str})
    pc = pc.rename(columns={"predicted_group": "partition", "gene_target": "arm"})
    for split in SPLITS:
        x = u.merge(pc[pc.split == split], on=KEY, how="left").fillna({r: 0 for r in ROLES})
        for depth, roles in ROLES_OF.items():
            e = x[KEY + ["tn"]].copy()
            e["n_pilot"] = x[list(roles)].sum(axis=1).astype(int)
            e["n_val"] = x.V.astype(int)
            e = e[(e.n_pilot >= N_MIN) & (e.n_val >= N_MIN)]
            got = d[(d.split == split) & (d.depth == depth)][KEY + ["tn", "n_pilot", "n_val"]]
            m = e.merge(got, on=KEY, how="outer", suffixes=("_split", ""), indicator=True)
            bad = ((m._merge != "both") | (m.tn_split != m.tn) | (m.n_pilot_split != m.n_pilot)
                   | (m.n_val_split != m.n_val))
            if bad.any():
                raise SystemExit(f"{split} {depth}: {int(bad.sum())} pairs disagree with the split files")
    s4 = pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_split_summary.tsv"), sep="\t")
    s8 = pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_split_summary_eighth.tsv"), sep="\t")
    m = s4.merge(s8, on=["split", "cell_type"], suffixes=("", "_8"), validate="one_to_one")
    for what in ("mice", "cells", "ctrl"):
        if len(m) != 9 or (m[f"{what}_P1"] != m[f"{what}_P1a"] + m[f"{what}_P1b"]).any() or any(
                (m[f"{what}_{r}"] != m[f"{what}_{r}_8"]).any() for r in ("V", "P2x")):
            raise SystemExit(f"the two split summaries disagree ({what})")


# ------------------------------------------------------------------------------------------- lists

def ranked(g, t):
    cols, asc = RANK[t]
    return g.sort_values(cols, ascending=asc, kind="mergesort", na_position="last")


def summarize(t, chance):
    r = dict(n=len(t), nodeg=int(t.nodeg.sum()), rep_nodeg_sig_nt=int((t.sig_nt & t.nodeg).sum()),
             rep_nodeg_sig_tn=int((t.sig_tn & t.nodeg).sum()))
    for c in READ:
        r[c] = int(t[c].sum())
        r[f"{c}_excess"] = r[c] - len(t) * chance[c]
    return r


def lists_for(g, tests):
    out, tg = {}, g[~g.tn]
    ratio = len(tg) / max(1, int(g.tn.sum()))
    for t in tests:
        sel = g[OWN[t](g)]
        out[("own calls", t)] = sel[~sel.tn]
        out[("own calls: true negatives", t)] = sel[sel.tn]
        o = ranked(g, t)
        cum_tn = np.cumsum(o.tn.values)
        for k in K_GRID:
            pre = o.iloc[:np.searchsorted(cum_tn, k + 1)]
            out[(f"above TN #{k + 1}", t)] = pre[~pre.tn]
        L = np.cumsum(~o.tn.values)
        fdr = (cum_tn + 1) * ratio / np.maximum(L, 1)
        for a in FDR_LEVELS:
            okk = np.where(fdr <= a)[0]
            pre = o.iloc[:okk.max() + 1] if len(okk) else o.iloc[:0]
            out[(f"target-decoy <= {a:.0%}", t)] = pre[~pre.tn]
        ot = ranked(tg, t)
        for n in N_GRID:
            out[(f"N={n}", t)] = ot.iloc[:n]
    return out


# ------------------------------------------------------------------------------------------- bootstrap

def bootstrap(d, tests, strata, n_boot, seed=BOOT_SEED):
    """Two-level bootstrap of the replicated targeting pairs in each test's top N, drawn once for all
    pilots: the target genes of every pilot (a multinomial draw over the genes, lists recomputed) and
    the held-out mice (Poisson weights; normal approximation of the within-mouse permutation test).
    Returns, per (split, pilot depth, test, N, readout): the count in each draw, the exact count (exact
    p) and the normal-approximation count."""
    g = d[(d.dataset == "shi") & ~d.tn]
    genes = sorted(g.arm.unique())
    gid = {a: i for i, a in enumerate(genes)}
    rng = np.random.default_rng(seed)
    C = rng.multinomial(len(genes), np.full(len(genes), 1.0 / len(genes)), size=n_boot).astype(np.float32)
    mice_all = sorted({m for k, v in strata.items() if k[0] == "shi" for (_, _, ms) in v.values() for m in ms})
    mid = {m: i for i, m in enumerate(mice_all)}
    Wm = rng.poisson(1.0, size=(n_boot, len(mice_all))).astype(np.float32)
    res = {}
    for (s, depth), gs in g.groupby(["split", "depth"]):
        gs = gs.reset_index(drop=True)
        mult = C[:, gs.arm.map(gid).values]
        fl_b, fl_n = {}, {}
        for r in BOOT_READ:
            S = strata[("shi", s, depth, r)]
            Dm = np.zeros((len(gs), len(mice_all)), np.float32)
            Vm = np.zeros((len(gs), len(mice_all)), np.float32)
            for i, (p, a) in enumerate(zip(gs.partition, gs.arm)):
                Dr, Vr, ms = S[(p, a)]
                ix = [mid[m] for m in ms]
                Dm[i, ix], Vm[i, ix] = Dr, Vr
            with np.errstate(all="ignore"):   # Apple's Accelerate sets spurious flags in float32 matmul
                num, den = Wm @ Dm.T, Wm @ Vm.T
            with np.errstate(invalid="ignore", divide="ignore"):
                fl_b[r] = np.where(den > 0, num / np.sqrt(den), 0) > Z95
            fl_n[r] = Dm.sum(1) / np.sqrt(np.maximum(Vm.sum(1), 1e-30)) > Z95
        for t in tests:
            o = ranked(gs, t).index.values
            Mo = mult[:, o]
            cs = np.cumsum(Mo, axis=1)
            for n in N_GRID:
                taken = np.clip(n - (cs - Mo), 0, Mo)
                for r in BOOT_READ:
                    res[(s, depth, t, n, r)] = ((taken * fl_b[r][:, o]).sum(1), int(gs[r].values[o][:n].sum()),
                                                int(fl_n[r][o][:n].sum()))
    return res


def size_means(res, size, tests, n_boot):
    """Mean over the pilots of one size (in PILOTS order): draws, exact point estimate, normal approximation."""
    pilots = PILOTS[size]
    draws, point, napprox = {}, {}, {}
    for t in tests:
        for n in N_GRID:
            for r in BOOT_READ:
                dr, pt, na = np.zeros(n_boot), 0.0, 0.0
                for (s, depth) in pilots:
                    x, p_, q_ = res[(s, depth, t, n, r)]
                    dr += x / len(pilots)
                    pt += p_ / len(pilots)
                    na += q_ / len(pilots)
                draws[(t, n, r)], point[(t, n, r)], napprox[(t, n, r)] = dr, pt, na
    return draws, point, napprox


def exact_sums(res, size, tests):
    """The pilots' draws and exact counts summed exactly (float64; the draws are integers)."""
    sums, counts = {}, {}
    for t in tests:
        for n in N_GRID:
            for r in BOOT_READ:
                sums[(t, n, r)] = np.sum([res[(s, depth, t, n, r)][0].astype(np.float64) for s, depth in PILOTS[size]],
                                         axis=0)
                counts[(t, n, r)] = int(sum(res[(s, depth, t, n, r)][1] for s, depth in PILOTS[size]))
    return sums, counts


def snap(x):
    """Exact bounds are multiples of 0.025 / k (k <= 6 pilots), so anything within 1e-9 of 0 is 0."""
    return 0.0 if abs(x) < 1e-9 else float(x)


def between_pilots(res, c, n, r):
    """With an eighth of the mice: the variance of one pilot's difference pertscan - c, from the two pilots
    of each split (mean over the splits of (X_a - X_b)^2 / 2, exact counts)."""
    x = {s: [res[(s, p, "pertscan", n, r)][1] - res[(s, p, c, n, r)][1] for p in SIZES["eighth"]] for s in SPLITS}
    return float(np.mean([(a - b) ** 2 / 2 for a, b in x.values()]))


def lead(e, lo, hi):
    """+1 if pertscan leads (point estimate > 0 and the 95% interval excludes 0), -1 if the comparator leads, else 0."""
    if e > 0 and lo > 0:
        return 1
    if e < 0 and hi < 0:
        return -1
    return 0


def verdict_of(c, s, p):
    """The verdict from the signature and PC leads s, p (+1 pertscan, -1 comparator, 0 none), symmetric."""
    name = "DEG ranking" if c == "DEG" else c
    if s == p:
        return {1: "pertscan ahead", -1: f"{name} ahead", 0: "no difference"}[s]
    if s * p == -1:
        return (f"split: {'pertscan' if s == 1 else name} ahead on the signature, "
                f"{'pertscan' if p == 1 else name} ahead on the PC readout")
    who = "pertscan" if (s or p) == 1 else name
    return f"{who} ahead on the {'signature' if s else 'PC'} readout only"


def follow_ups(d, ref_of, tests):
    """Per pilot and ranking: the number of its top-ranked targeting perturbations needed to obtain L
    replicated ones (NaN if its list never gets there)."""
    rows = []
    for s in SPLITS:
        for depth in SIZE_OF:
            g = d[(d.dataset == "shi") & (d.split == s) & (d.depth == depth) & ~d.tn]
            ref = ref_of[("shi", SIZE_OF[depth])]
            for t in tests:
                o = ranked(g, t)
                for r in (f"sig_{ref}", f"pc50_{ref}", f"pc100_{ref}"):
                    cs = np.cumsum(o[r].values)
                    row = dict(dataset="shi", split=s, depth=depth, test=t, readout=r, n_targeting=len(g))
                    for L in L_GRID:
                        row[f"L_{L}"] = int(np.searchsorted(cs, L) + 1) if cs[-1] >= L else np.nan
                    rows.append(row)
    return pd.DataFrame(rows)


def analysis_tables(d, strata, n_boot):
    """calibration, rule 1, lists, bootstrap, verdicts and follow-ups."""
    tests = tests_in(d)
    pilots = [(ds, s, depth) for ds in sorted(d.dataset.unique()) for s in SPLITS for depth in SIZE_OF]
    group = {k: g for k, g in d.groupby(["dataset", "split", "depth"])}
    calib = []
    for k in pilots:
        g = group[k]
        for flag, gg in (("targeting", g[~g.tn]), ("true negative", g[g.tn])):
            calib.append(dict(dataset=k[0], split=k[1], depth=k[2], arms=flag, n=len(gg),
                              median_pilot_cells=gg.n_pilot.median(), median_val_cells=gg.n_val.median(),
                              nodeg_rate=gg.nodeg.mean(), absent_gene_share=gg.sig_absent_frac.mean(),
                              absent_gene_share_welch=gg.sigW_absent_frac.mean(), **{f"{c}_rate": gg[c].mean() for c in READ}))
    K = pd.DataFrame(calib)
    # rule 1 and the chance rates per pilot size: the rate over the size's pilots
    tn = K[K.arms == "true negative"].assign(size=lambda x: x.depth.map(SIZE_OF))
    rule1 = tn.groupby(["dataset", "size"], sort=False).sig_nt_rate.mean().rename("tn_rate_sig_nt").reset_index()
    rule1 = rule1.rename(columns={"size": "depth"})
    rule1["primary_reference"] = np.where(rule1.tn_rate_sig_nt > 0.10, "tn", "nt")
    ref_of = {(r.dataset, r.depth): r.primary_reference for r in rule1.itertuples()}
    chance_of = {(ds, size): {c: g.loc[g.tn, c].mean() for c in READ}
                 for (ds, size), g in d.groupby([d.dataset, d.depth.map(SIZE_OF)])}
    rows = []
    for k in pilots:
        g = group[k]
        chance = chance_of[(k[0], SIZE_OF[k[2]])]
        tests_g = [t for t in tests if t in TRADE or g[RANK[t][0][0]].notna().all()]
        for (setting, t), sel in lists_for(g, tests_g).items():
            rows.append(dict(dataset=k[0], split=k[1], depth=k[2], setting=setting, test=t, **summarize(sel, chance)))
    R = pd.DataFrame(rows)
    res = bootstrap(d, tests, strata, n_boot)
    brow, vrow = [], []
    for size in SIZES:
        draws, point, napprox = size_means(res, size, tests, n_boot)
        sums, counts = exact_sums(res, size, tests)
        k = len(PILOTS[size])
        ref = ref_of[("shi", size)]
        for (t, n, r), v in draws.items():
            lo, hi = np.percentile(v, [2.5, 97.5])
            brow.append(dict(dataset="shi", depth=size, N=n, readout=r, test=t, estimate=point[(t, n, r)],
                             normal_approx=napprox[(t, n, r)], lo=lo, hi=hi))
        for n in N_GRID:
            for c in [c for c in COMPARATORS if c in tests]:
                res_ = {}
                for r in BOOT_READ:
                    if c in TRADE:       # exact sums of the pilots' draws
                        lo, hi = np.percentile(sums[("pertscan", n, r)] / k - sums[(c, n, r)] / k, [2.5, 97.5])
                        e = (counts[("pertscan", n, r)] - counts[(c, n, r)]) / k
                        e, lo, hi = snap(e), snap(lo), snap(hi)
                    else:
                        lo, hi = np.percentile(draws[("pertscan", n, r)] - draws[(c, n, r)], [2.5, 97.5])
                        e = point[("pertscan", n, r)] - point[(c, n, r)]
                    wide = (np.nan, np.nan)
                    if size == "eighth":
                        # the between-pilot term added in quadrature to each end's distance from the estimate
                        add = Z975 ** 2 * between_pilots(res, c, n, r) / len(PILOTS[size])
                        wide = (e - np.sqrt((e - lo) ** 2 + add), e + np.sqrt((hi - e) ** 2 + add))
                        if c in TRADE:
                            wide = (snap(wide[0]), snap(wide[1]))
                    res_[r] = (e, lo, hi, *wide)
                pc = f"pc{50 if c != 'E100' else 100}_{ref}"
                sg = f"sig_{ref}"
                verdict = verdict_of(c, lead(*res_[sg][:3]), lead(*res_[pc][:3]))
                wide_verdict = (verdict_of(c, lead(res_[sg][0], *res_[sg][3:]), lead(res_[pc][0], *res_[pc][3:]))
                                if size == "eighth" else "")
                vrow.append(dict(dataset="shi", depth=size, N=n, comparator=c, reference=ref, sig_diff=res_[sg][0],
                                 sig_lo=res_[sg][1], sig_hi=res_[sg][2], pc_readout=pc, pc_diff=res_[pc][0],
                                 pc_lo=res_[pc][1], pc_hi=res_[pc][2], verdict=verdict, sig_lo_wide=res_[sg][3],
                                 sig_hi_wide=res_[sg][4], pc_lo_wide=res_[pc][3], pc_hi_wide=res_[pc][4],
                                 verdict_with_pilot_variance=wide_verdict,
                                 **{f"diff_{r}": res_[r][0] for r in BOOT_READ}))
    return {"calibration": K, "rule1_reference": rule1, "lists": R, "bootstrap_topN": pd.DataFrame(brow),
            "verdicts": pd.DataFrame(vrow), "follow_ups": follow_ups(d, ref_of, tests)}


# ------------------------------------------------------------------------------------------- the paper's items

def tn_count(cnt):
    """calibration.tsv prints the rates with 4 significant digits: recover each split's count."""
    assert ((cnt - cnt.round()).abs() < 0.05).all(), list(cnt)
    return cnt.round()


def mice_ranges(summary):
    """Mice per pilot size, held out and in all, as "fewest-most" over the splits (and the two pilots of a
    split with an eighth of the mice), from shi_split_summary_eighth.tsv."""
    m = summary.drop_duplicates("split").set_index("split").loc[SPLITS]
    counts = {"eighth": pd.concat([m.mice_P1a, m.mice_P1b]), "shallow": m.mice_P1a + m.mice_P1b,
              "deep": m.mice_P1a + m.mice_P1b + m.mice_P2x, "held out": m.mice_V,
              "all": m.mice_V + m.mice_P1a + m.mice_P1b + m.mice_P2x}
    out = {k: (f"{v.min()}\u2013{v.max()}" if v.min() != v.max() else str(v.min())) for k, v in counts.items()}
    assert out["all"].isdigit(), out
    return out


def curves(A, tests, mice):
    """Fig. 2e and Extended Data Fig. 2e: 100 x replicated / N, pooled over the pilots of a size (= the
    mean of the pilots' shares), N = 10 ... 500, each ranking's own 95% interval, and the true-negative
    perturbations' replication rate pooled over the pilots (the dotted line). The per-pilot strings run
    over the pilots in PILOTS order (s1, s2, s3; with an eighth of the mice s1 a, s1 b, s2 a ...)."""
    lists = A["lists"]
    lists = lists[(lists.dataset == "shi") & lists.setting.str.startswith("N=")].copy()
    lists["N"] = lists.setting.str[2:].astype(int)
    cal = A["calibration"]
    tn = cal[(cal.dataset == "shi") & (cal.arms == "true negative")].set_index(["split", "depth"])
    boot = A["bootstrap_topN"]
    boot = boot[boot.dataset == "shi"].set_index(["depth", "readout", "test", "N"])
    rec = []
    for size, pilots in PILOTS.items():
        t = tn[tn.index.isin(pilots)]
        assert sorted(t.index) == sorted(pilots), (size, list(t.index))
        t = t.loc[pilots]
        for rd, rlab in FIG_READOUTS:
            chance = 100 * tn_count(t[f"{rd}_rate"] * t.n).sum() / t.n.sum()
            for te, lab in tests:
                for n in N_GRID:
                    s = lists[(lists.test == te) & (lists.N == n)].set_index(["split", "depth"])
                    s = s[s.index.isin(pilots)]
                    assert sorted(s.index) == sorted(pilots), (size, te, n)
                    s = s.loc[pilots]
                    assert (s.n == n).all(), (size, te, n, list(s.n))
                    b = boot.loc[(size, rd, te, n)]          # the table prints 4 significant digits
                    m = s[rd].mean()
                    assert abs(b.estimate - m) < 0.051, (size, rd, te, n, b.estimate, m)
                    rec.append(dict(dataset="Shi", pilot=size, pilot_mice=mice[size], readout=rd, readout_label=rlab,
                                    test=te, test_label=lab, N=n, n_pilots=len(pilots),
                                    replicated_per_split="/".join(str(int(v)) for v in s[rd]),
                                    replicated_mean=m, share_pct=100 * s[rd].sum() / s.n.sum(),
                                    ci95_lo_pct=100 * b.lo / n, ci95_hi_pct=100 * b.hi / n,
                                    true_negative_pct=chance,
                                    true_negative_n_per_split="/".join(str(int(v)) for v in t.n)))
    return comparison_bands(pd.DataFrame(rec), A["verdicts"])


def median_cells(inp, cal, mice):
    """Median pilot cells per evaluable perturbation and cell type (>= 10 pilot and >= 10 held-out cells;
    targeting and true-negative pairs) pooled over the pilots of a size, from the per-role cell counts
    (the evaluable counts checked against calibration.tsv); and the full screen: all 74 mice (the same
    in every split) over the universe's pairs."""
    pc = pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_pair_cells_by_role.tsv.gz"), sep="\t")
    cal = cal[cal.dataset == "shi"]
    rows = []
    for size, pilots in PILOTS.items():
        vals = []
        for s, depth in pilots:
            q = pc[pc.split == s]
            k = q[list(ROLES_OF[depth])].sum(axis=1)
            ev = k[(k >= N_MIN) & (q.V >= N_MIN)]
            assert len(ev) == int(cal[(cal.split == s) & (cal.depth == depth)].n.sum()), (s, depth, len(ev))
            vals.append(ev)
        v = pd.concat(vals)
        rows.append(dict(pilot=size, pilot_mice=mice[size], n_pilots=len(pilots), n_pairs=len(v),
                         median_pilot_cells=float(v.median())))
    per_split = pc.assign(t=pc[ROLES].sum(axis=1)).pivot_table(index=["predicted_group", "gene_target"],
                                                                columns="split", values="t")
    n_universe = len(pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_universe.tsv"), sep="\t", usecols=["arm"]))
    assert len(per_split) == n_universe and (per_split.nunique(axis=1) == 1).all(), len(per_split)
    rows.append(dict(pilot="full screen", pilot_mice=mice["all"], n_pilots=1, n_pairs=len(per_split),
                     median_pilot_cells=float(per_split["s1"].median())))
    return pd.DataFrame(rows)


def comparison_bands(T, v):
    """Difference-adjusted 95% bands of pertscan and the 50-PC E-test: each curve carries half of the
    bootstrap interval of the paired difference (control reference), centered on its own point, so the two
    bands separate exactly where the difference's interval excludes 0. Other rankings get no band."""
    v = v[(v.dataset == "shi") & (v.reference == "nt") & (v.comparator == "E50")].set_index(["depth", "N"])
    T["cmp95_lo_pct"], T["cmp95_hi_pct"] = float("nan"), float("nan")
    cols = {"sig_nt": ("sig_diff", "sig_lo", "sig_hi"), "pc50_nt": ("pc_diff", "pc_lo", "pc_hi")}
    for (dep, rd, n), g in T.groupby(["pilot", "readout", "N"]):
        if not {"pertscan", "E50"} <= set(g.test):
            continue
        r = v.loc[(dep, n)]
        assert rd != "pc50_nt" or r.pc_readout == "pc50_nt"
        d, lo, hi = (r[c] for c in cols[rd])
        ip, ie = g.index[g.test == "pertscan"][0], g.index[g.test == "E50"][0]
        p, e = T.at[ip, "replicated_mean"], T.at[ie, "replicated_mean"]
        assert abs((p - e) - d) < 0.11, (dep, rd, n, p, e, d)          # verdicts.tsv prints 4 significant digits

        def pct(x):
            return min(max(100 * x / n, 0.0), 100.0)

        T.at[ip, "cmp95_lo_pct"], T.at[ip, "cmp95_hi_pct"] = pct(p + (lo - d) / 2), pct(p + (hi - d) / 2)
        T.at[ie, "cmp95_lo_pct"], T.at[ie, "cmp95_hi_pct"] = pct(e - (hi - d) / 2), pct(e - (lo - d) / 2)
        apart = T.at[ip, "cmp95_lo_pct"] > T.at[ie, "cmp95_hi_pct"] + 1e-9
        assert apart == (lo > 1e-9), (dep, rd, n, lo, apart)            # apart <=> the interval excludes 0
    return T


def supp_table_15(A):
    """(a) the differences pertscan - each other ranking at N = 50, 100, 200 with their 95% intervals and
    the verdict (control reference); (b) replicated perturbations among each ranking's top N on the three
    readouts, and the expected number (N x the true negatives' rate); (c) each ranking's calls in the pilot
    and the share of them that replicated on the gene signature; (d) the follow-ups needed to obtain 50 or
    100 replicated perturbations (gene signature / PC space, 50 PCs), with TRADE's two rankings as the last
    columns; (e) TRADE's impact and z-score rankings at
    N = 50 ... 500: their replicated perturbations among the top N (column replicated) and pertscan minus each, with
    the 95% intervals and the verdict. Means over the pilots of a size. Also returns the numbers its caption
    states."""
    v_all = A["verdicts"][A["verdicts"].reference == "nt"]
    v = v_all[v_all.N.isin(N_MAIN)]
    cal = A["calibration"]
    cal = cal[cal.arms == "true negative"]
    lists = A["lists"]
    own = lists[lists.setting == "own calls"]
    b_all = lists[lists.setting.str.startswith("N=")].copy()
    b_all["N"] = b_all.setting.str[2:].astype(int)
    b = b_all[b_all.N.isin(N_MAIN)]
    fu = A["follow_ups"]
    rec = []
    cap = {"tn_shift_sig": 0.0, "tn_shift_pc": 0.0, "wide_lo_min": np.inf, "trade_wide_lo_min": np.inf}
    for ds, size, lab in ST_SETTINGS:
        pil = list(SIZES[size])
        for n in N_MAIN:
            for comp, clab in ST_COMPS:
                r = v[(v.dataset == ds) & (v.depth == size) & (v.N == n) & (v.comparator == comp)]
                assert len(r) == 1, (ds, size, n, comp)
                r = r.iloc[0]
                assert r.pc_readout == ("pc100_nt" if comp == "E100" else "pc50_nt"), (comp, r.pc_readout)
                bs = r.sig_lo > 0 or r.sig_hi < 0
                bp = r.pc_lo > 0 or r.pc_hi < 0
                ahead = (r.sig_lo > 0) and (r.pc_lo > 0) and (r.pc_diff > 0)
                assert (r.verdict == "pertscan ahead") == ahead, (ds, size, n, comp, r.verdict)
                if size == "eighth":
                    cap["wide_lo_min"] = min(cap["wide_lo_min"], r.sig_lo_wide, r.pc_lo_wide)
                pcr = r.pc_readout.replace("_nt", "")
                cap["tn_shift_sig"] = max(cap["tn_shift_sig"], abs(r.diff_sig_tn - r.diff_sig_nt))
                cap["tn_shift_pc"] = max(cap["tn_shift_pc"], abs(r[f"diff_{pcr}_tn"] - r[f"diff_{pcr}_nt"]))
                for rd, d, lo, hi, bo in (("gene signature", r.sig_diff, r.sig_lo, r.sig_hi, bs),
                                          (f"PC space, {pcr[2:]} PCs", r.pc_diff, r.pc_lo, r.pc_hi, bp)):
                    rec.append(dict(part="a", dataset=ds, pilot=size, setting=lab, N=n, readout=rd, column=clab,
                                    value=d, lo=lo, hi=hi, bold=bo, verdict=r.verdict))
            for te, tlab in ST_RANKINGS:
                for rd in ST_READOUTS:
                    q = b[(b.dataset == ds) & b.depth.isin(pil) & (b.N == n) & (b.test == te)]
                    assert len(q) == len(PILOTS[size]) and (q.n == n).all(), (ds, size, n, rd, te)
                    rec.append(dict(part="b", dataset=ds, pilot=size, setting=lab, N=n, readout=rd, column=tlab,
                                    value=q[rd].mean(), lo=np.nan, hi=np.nan, bold=False, verdict=""))
            t = cal[(cal.dataset == ds) & cal.depth.isin(pil)]
            assert len(t) == len(PILOTS[size]), (ds, size)
            for rd in ST_READOUTS:
                rate = tn_count(t[f"{rd}_rate"] * t.n).sum() / t.n.sum()
                rec.append(dict(part="b", dataset=ds, pilot=size, setting=lab, N=n, readout=rd, column="expected",
                                value=n * rate, lo=np.nan, hi=np.nan, bold=False, verdict=""))
        o = own[(own.dataset == ds) & own.depth.isin(pil)]
        for te, tlab in ST_RANKINGS:
            q = o[o.test == te]
            assert len(q) == len(PILOTS[size]), (ds, size, te)
            rec.append(dict(part="c", dataset=ds, pilot=size, setting=lab, N=np.nan, readout="gene signature",
                            column=tlab, value=q.n.mean(), lo=np.nan, hi=np.nan, bold=False, verdict="",
                            replicated_share=q.sig_nt.sum() / q.n.sum()))
        k = fu[(fu.dataset == ds) & fu.depth.isin(pil)]
        for L in L_GRID:
            for te, tlab in ST_RANKINGS + ST_TRADE:
                for rd in ("sig_nt", "pc50_nt"):
                    q = k[(k.test == te) & (k.readout == rd)]
                    assert len(q) == len(PILOTS[size]) and q[f"L_{L}"].notna().all(), (size, te, rd, L)
                    rec.append(dict(part="d", dataset=ds, pilot=size, setting=lab, N=L, readout=rd, column=tlab,
                                    value=q[f"L_{L}"].mean(), lo=np.nan, hi=np.nan, bold=False, verdict=""))
        for rd in ("sig_nt", "pc50_nt"):     # pilots in which pertscan needed fewer follow-ups than the E-test
            x = k[k.readout == rd].pivot_table(index=["split", "depth"], columns="test", values="L_100")
            cap[f"fewer_{size}_{rd}"] = (int((x.pertscan < x.E50).sum()), len(x))
    for ds, size, lab in ST_SETTINGS:                      # (e) TRADE
        pil = list(SIZES[size])
        for n in N_TRADE:
            for rd, col, rlab in (("sig", "sig_nt", "gene signature"), ("pc", "pc50_nt", "PC space, 50 PCs")):
                for comp, clab in ST_TRADE:
                    r = v_all[(v_all.dataset == ds) & (v_all.depth == size) & (v_all.N == n)
                              & (v_all.comparator == comp)]
                    assert len(r) == 1, (ds, size, n, comp)
                    r = r.iloc[0]
                    assert r.pc_readout == "pc50_nt", (comp, r.pc_readout)
                    ahead = (r.sig_lo > 0) and (r.pc_lo > 0) and (r.pc_diff > 0)
                    assert (r.verdict == "pertscan ahead") == ahead, (ds, size, n, comp, r.verdict)
                    q = b_all[(b_all.dataset == ds) & b_all.depth.isin(pil) & (b_all.N == n) & (b_all.test == comp)]
                    assert len(q) == len(PILOTS[size]) and (q.n == n).all(), (ds, size, n, comp)
                    if size == "eighth":
                        cap["trade_wide_lo_min"] = min(cap["trade_wide_lo_min"], r[f"{rd}_lo_wide"])
                    lo, hi = r[f"{rd}_lo"], r[f"{rd}_hi"]
                    rec.append(dict(part="e", dataset=ds, pilot=size, setting=lab, N=n, readout=rlab, column=clab,
                                    value=r[f"{rd}_diff"], lo=lo, hi=hi, bold=lo > 0 or hi < 0, verdict=r.verdict,
                                    replicated=q[col].mean()))
            for comp, clab in ST_TRADE:
                w = v_all[(v_all.dataset == ds) & (v_all.depth == size) & v_all.N.isin(N_TRADE)
                          & (v_all.comparator == comp)].set_index("N").loc[N_TRADE]
                cap[f"trade_verdicts_{size}_{comp}"] = " / ".join(w.verdict)
    return pd.DataFrame(rec), cap


def text_numbers(fig, med, st, cap, mice):
    rows = []

    def add(item, quantity, value):          # numbers with 6 significant digits, as the other items
        rows.append(dict(item=item, quantity=quantity,
                         value=f"{value:.6g}" if isinstance(value, (float, np.floating)) else value))

    m = med.set_index("pilot").median_pilot_cells
    for size, lab in (("eighth", "an eighth"), ("shallow", "a quarter"), ("deep", "half")):
        add("Results", f"{lab} of the mice: median pilot cells per perturbation and cell type", m[size])
    add("Results", "all 74 mice: median cells per perturbation and cell type", m["full screen"])
    for size, lab in (("shallow", "a quarter"), ("eighth", "an eighth")):
        q = fig[(fig.pilot == size) & (fig.readout == "sig_nt") & (fig.N == 100)].set_index("test")
        add("Results", f"{lab} of the mice: replicated among pertscan's top 100, gene signature (mean of the pilots)",
            q.loc["pertscan", "replicated_mean"])
        add("Results", f"{lab} of the mice: replicated among the E-test's (50 PCs) top 100, gene signature",
            q.loc["E50", "replicated_mean"])
        add("Results", f"{lab} of the mice: expected by chance among 100 (100 x the true negatives' rate)",
            q.loc["pertscan", "true_negative_pct"])
    d = st[(st.part == "d") & (st.N == 100) & (st.readout == "sig_nt")].set_index(["pilot", "column"]).value
    for size, lab in (("eighth", "an eighth"), ("shallow", "a quarter")):
        ps, et = d[(size, "pertscan")], d[(size, "E-test, 50 PCs")]
        add("Results, Discussion", f"{lab} of the mice: follow-ups to obtain 100 replicated, gene signature, "
            "pertscan (mean of the pilots)", ps)
        add("Results, Discussion", f"{lab} of the mice: the same for the E-test (50 PCs)", et)
        add("Discussion", f"{lab} of the mice: ratio pertscan / E-test (50 PCs) of these follow-ups", ps / et)
    for col, clab in (("DEG count", "the DEG count"), ("TRADE, impact", "TRADE's impact")):
        add("Results", f"an eighth of the mice: follow-ups to obtain 100 replicated, gene signature, {clab} (mean of the "
            "pilots)", d[("eighth", col)])
    n100 = st[(st.part == "b") & (st.pilot == "eighth") & (st.N == 100) & (st.readout == "sig_nt")]
    add("Results", "an eighth of the mice: replicated among the DEG count's top 100, gene signature (mean of the pilots)",
        n100.set_index("column").value["DEG count"])
    for size, lab in (("held out", "held out"), ("eighth", "pilot, an eighth"), ("shallow", "pilot, a quarter"),
                      ("deep", "pilot, half"), ("all", "in all")):
        add("Methods", f"mice {lab} (fewest-most over the splits and pilots)", mice[size])
    add("Supplementary Table 15", "largest change of a difference with the true-negative reference, gene signature",
        cap["tn_shift_sig"])
    add("Supplementary Table 15", "largest change of a difference with the true-negative reference, PC space",
        cap["tn_shift_pc"])
    add("Supplementary Table 15", "an eighth of the mice: lowest lower end of the intervals widened by the "
        "variation between the pilots (N = 50, 100, 200; both readouts)", cap["wide_lo_min"])
    for size, lab in (("eighth", "an eighth"), ("shallow", "a quarter"), ("deep", "half")):
        for rd, rlab in (("sig_nt", "gene signature"), ("pc50_nt", "PC space, 50 PCs")):
            k, n = cap[f"fewer_{size}_{rd}"]
            add("Supplementary Table 15", f"{lab} of the mice: pilots in which pertscan needed fewer follow-ups than "
                f"the E-test (50 PCs) to obtain 100 replicated, {rlab}", f"{k} of {n}")
    e = st[(st.part == "e") & (st.pilot == "eighth") & (st.N == 100) & (st.readout == "gene signature")]
    e = e.set_index("column").replicated
    add("Results", "an eighth of the mice: replicated among TRADE's top 100 by the impact, gene signature (mean of "
        "the pilots)", e["TRADE, impact"])
    add("Results", "an eighth of the mice: replicated among TRADE's top 100 by the z-score, gene signature",
        e["TRADE, z-score"])
    add("Supplementary Table 15", "(e) an eighth of the mice: lowest lower end of the intervals against TRADE widened "
        "by the variation between the pilots (N = 50 ... 500; both readouts)", cap["trade_wide_lo_min"])
    for size, lab in (("eighth", "an eighth"), ("shallow", "a quarter"), ("deep", "half")):
        for comp, clab in (("TRADE_TI", "impact"), ("TRADE", "z-score")):
            add("Results, Supplementary Table 15", f"(e) {lab} of the mice: verdict against TRADE's {clab} ranking at "
                f"N = {', '.join(map(str, N_TRADE))}", cap[f"trade_verdicts_{size}_{comp}"])
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(inp)
    strata = load_strata(inp)
    check_inputs(d, strata)
    check_splits(d, inp)
    for name, t in analysis_tables(d, strata, N_BOOT).items():
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.4g")
    # the paper's items come from the tables as written, as the paper's did
    A = {name: pd.read_csv(out / f"{name}.tsv", sep="\t")
         for name in ("lists", "calibration", "bootstrap_topN", "verdicts", "follow_ups")}
    mice = mice_ranges(pd.read_csv(inp.path(f"{SPLIT_DIR}/shi_split_summary_eighth.tsv"), sep="\t"))
    fig = curves(A, FIG2_TESTS, mice)
    ed = curves(A, ED2_TESTS, mice).drop(columns=["ci95_lo_pct", "ci95_hi_pct", "cmp95_lo_pct", "cmp95_hi_pct"])
    med = median_cells(inp, A["calibration"], mice)
    st, cap = supp_table_15(A)
    for name, t in (("fig2e", fig), ("ed_fig2e", ed), ("fig2e_median_cells", med), ("supp_table_15", st),
                    ("text_numbers", text_numbers(fig, med, st, cap, mice))):
        t.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.6g")
        print(f"[summarise] {name}.tsv: {len(t)} rows")


if __name__ == "__main__":
    main()
