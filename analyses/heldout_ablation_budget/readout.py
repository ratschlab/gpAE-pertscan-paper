"""Readout of the held-out-half, weight-ablation and training-budget runs (seed 42): AUPRC of every
run per statistic and tier, and paired bootstrap contrasts between runs.

Every run is scored like the benchmark (scoring/). For each dataset and statistic (l2, energy,
silhouette), every row (a run, or one half of a held-out run) gives the AUPRC of its z against the
benchmark's labels, over all pairs ("pooled") and per tier (the tier's positives against all
negatives). Contrasts are differences of AUPRC between two rows on the same pairs, with a 95% CI
from 2,000 label-stratified resamples of the pairs (one seeded set per mask, shared by every
contrast); the gap contrasts compare the held-out gap of gpAE with that of its unweighted backbone.

Rows (--rows, a TSV): dataset (a code), dataset_name, row, path (the scorer's per_pert_z.csv,
relative to --scores-root, with {stat} for the statistic), method (the latent's name in that file).
A row listed twice is read from the first file that holds it. Tier tables (--tiers CODE=FILE):
columns ct, pert, ed, tier; Santinha's ed is the arrayed validation. Checks (in GUARDS.txt): every
row scores the same pairs, with finite z and labels equal to the tier table's (not on Santinha);
the halves of a held-out run hold floor(n/2) and ceil(n/2) of the full data's pair and control
cells. Outputs in --out-dir: long.csv, contrasts.csv, GUARDS.txt.

Examples, on the rows of readout_rows.tsv without dataset W, then on the W rows alone:
  python -m analyses.heldout_ablation_budget.readout --rows rows_first.tsv \\
      --scores-root <deposit root> --tiers H=labels/tables/shi/tiers.csv \\
      --tiers S=labels/tables/santinha/tiers.csv --tiers F=labels/tables/frangieh/tiers.csv \\
      --tiers K=labels/tables/replogle_essential/tiers.csv --out-dir readout/first_datasets
  python -m analyses.heldout_ablation_budget.readout --rows rows_genome_wide.tsv \\
      --scores-root <deposit root> --tiers W=labels/tables/replogle_genome_wide/tiers_detail.csv \\
      --out-dir readout/genome_wide
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

B_BOOT, SEED = 2000, 20261003
STATS = ("l2", "energy", "silhouette")
TIERS = ("WEAK", "MID", "STRONG")
COLS = ("pooled",) + TIERS


def ap(y, s):
    """average precision == scikit-learn's average_precision_score (ties grouped by score)"""
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    if y.sum() == 0:
        return float("nan")
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


class Boot:
    """per mask one set of B label-stratified resamples, shared by every contrast"""

    def __init__(self, y, masks):
        self.y, self.masks, self.idx = y, masks, {}

    def draws(self, mask_name):
        if mask_name not in self.idx:
            rng = np.random.default_rng([SEED, list(self.masks).index(mask_name)])
            m = self.masks[mask_name]
            pos, neg = np.where(m & self.y)[0], np.where(m & ~self.y)[0]
            self.idx[mask_name] = [np.concatenate([rng.choice(pos, len(pos)),
                                                   rng.choice(neg, len(neg))])
                                   for _ in range(B_BOOT)]
        return self.idx[mask_name]

    def diff(self, za, zb, mask_name):
        d = np.array([ap(self.y[i], za[i]) - ap(self.y[i], zb[i]) for i in self.draws(mask_name)])
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    def diff2(self, za1, zb1, za2, zb2, mask_name):
        """difference of two paired differences on the same resampled pairs:
        (a1 - b1) - (a2 - b2)"""
        d = np.array([(ap(self.y[i], za1[i]) - ap(self.y[i], zb1[i]))
                      - (ap(self.y[i], za2[i]) - ap(self.y[i], zb2[i]))
                      for i in self.draws(mask_name)])
        return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def keyed(g):
    g = g.copy()
    g["pk"] = g.cell_type.astype(str) + "|" + g.perturbation.astype(str)
    return g.set_index("pk").sort_index()


def contrast_list():
    """(item, name, row a, row b): the contrasts of the readout, in its order"""
    pairs = []
    for bb in ("NB", "CRPS"):
        bk = "NB-VAE" if bb == "NB" else "CRPS"
        g = f"gpAE-{bb}"
        pairs += [("HO", f"{g}: held-out half B - training half A", f"{g} half B", f"{g} half A"),
                  ("HO", f"{g}: training half A - full data", f"{g} half A", g),
                  ("HO", f"{g}: held-out half B - full data", f"{g} half B", g),
                  ("WA", f"{g}: B1 - wtr (which genes are weighted)", f"{g} B1", f"{g} wtr"),
                  ("WA", f"{g}: gpAE (boosts on) - B1 (boosts)", g, f"{g} B1"),
                  ("WA", f"{g}: B1 - {bk} (weights, boosts off)", f"{g} B1", bk),
                  ("WA", f"{g}: ref twin (boosts on) - B1 (boosts; same GPU)", f"{g} ref twin",
                   f"{g} B1"),
                  ("WA", f"{g}: ref twin - registered run (same seed, RTX 3090 vs H200)",
                   f"{g} ref twin", g)]
    pairs += [("W1", "gpAE-CRPS wt1 - CRPS (loop machinery)", "gpAE-CRPS wt1", "CRPS"),
              ("BG", "scVI-NB matched - scVI-NB auto (budget)", "scVI-NB matched", "scVI-NB auto"),
              ("BG", "scVI-NB ES - scVI-NB auto (early stopping)", "scVI-NB ES", "scVI-NB auto"),
              ("BG", "gpAE-NB - scVI-NB matched", "gpAE-NB", "scVI-NB matched"),
              ("BG", "gpAE-NB - scVI-NB ES", "gpAE-NB", "scVI-NB ES"),
              ("BG", "gpAE-NB - scVI-NB auto", "gpAE-NB", "scVI-NB auto"),
              ("BG", "scVI-NB matched - scVI-NB auto twin (budget; same GPU)", "scVI-NB matched",
               "scVI-NB auto twin"),
              ("BG", "scVI-NB ES - scVI-NB auto twin (early stopping; same GPU)", "scVI-NB ES",
               "scVI-NB auto twin"),
              ("BG", "scVI-NB auto twin - scVI-NB auto (same seed, RTX 3090 vs H200)",
               "scVI-NB auto twin", "scVI-NB auto"),
              ("BG", "gpAE-NB ref twin - scVI-NB matched (same GPU)", "gpAE-NB ref twin",
               "scVI-NB matched"),
              ("BG", "gpAE-NB ref twin - scVI-NB ES (same GPU)", "gpAE-NB ref twin", "scVI-NB ES"),
              ("BG", "gpAE-NB ref twin - scVI-NB auto twin (same GPU)", "gpAE-NB ref twin",
               "scVI-NB auto twin")]
    pairs += [("HOU", f"{nm}: held-out half B - training half A", f"{nm} half B", f"{nm} half A")
              for nm in ("NB-VAE", "CRPS")]
    return pairs


def tier_table(path):
    T = pd.read_csv(path)
    T["pk"] = T.ct.astype(str) + "|" + T.pert.astype(str)
    T = T.set_index("pk").sort_index()
    T["ed"] = T.ed.astype(str).str.lower().map({"true": True, "false": False})
    return T


class Rows:
    """the per-pair z of every row of a dataset, read from the scorer's files"""

    def __init__(self, table, root):
        self.table, self.root, self.cache = table, root, {}

    def load(self, path, stat, method):
        p = os.path.join(self.root, path.format(stat=stat))
        if not os.path.exists(p):
            return None
        if p not in self.cache:
            self.cache[p] = pd.read_csv(p)
        z = self.cache[p]
        g = z[z.method == method]
        return keyed(g) if len(g) else None

    def get(self, d, stat):
        out = {}
        for r in self.table[self.table.dataset == d].itertuples(index=False):
            if r.row in out:
                continue                     # an earlier candidate held it
            h = self.load(r.path, stat, r.method)
            if h is not None:
                out[r.row] = h
        return out


def metrics(h, y, t):
    s = h.z.astype(float).values
    r = {"pooled": ap(y, s)}
    n = {"pooled": int(y.sum())}
    for k in TIERS:
        pos = (t == k) & y
        r[k] = (ap(np.r_[np.ones(pos.sum()), np.zeros((~y).sum())], np.r_[s[pos], s[~y]])
                if pos.any() else float("nan"))
        n[k] = int(pos.sum())
    return r, n


def run(table, root, tiers, datasets, labels_checked):
    R = Rows(table, root)
    fail, long, con = [], [], []
    names = dict(zip(table.dataset, table.dataset_name))
    for d in datasets:
        T = tiers[d]
        for stat in STATS:
            Rw = R.get(d, stat)
            if not Rw:
                continue
            ref_name = "gpAE-NB" if "gpAE-NB" in Rw else next(iter(Rw))
            idx = Rw[ref_name].index
            for name, h in Rw.items():
                if not h.index.equals(idx):
                    fail.append(f"Q {d}/{stat}/{name}: pair set differs ({len(h)} vs {len(idx)})")
                if d in labels_checked and \
                        not h.is_tp.astype(bool).equals(T.ed.reindex(h.index).astype(bool)):
                    fail.append(f"Q {d}/{stat}/{name}: scorer is_tp != tier ed")
                if not np.isfinite(h.z.astype(float)).all():
                    fail.append(f"Q {d}/{stat}/{name}: non-finite z")
            # halves: A = floor(n/2), B = ceil(n/2) of the full data's pair and control counts
            full = Rw.get("gpAE-NB")
            for bb in ("gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS"):
                for hh, fn in (("A", np.floor), ("B", np.ceil)):
                    h = Rw.get(f"{bb} half {hh}")
                    if h is None or full is None:
                        continue
                    want = fn(full.n_pert_cells.values / 2).astype(int)
                    wc = fn(full.n_ctrl_cells.values / 2).astype(int)
                    if not (np.array_equal(h.n_pert_cells.values, want)
                            and np.array_equal(h.n_ctrl_cells.values, wc)):
                        fail.append(f"Q {d}/{stat}/{bb} half {hh}: cell counts are not the 50/50 "
                                    f"split of the full data")
            y = T.ed.reindex(idx).astype(bool).values
            t = T.tier.reindex(idx).values
            for name, h in Rw.items():
                r, n = metrics(h.reindex(idx), y, t)
                for c in COLS:
                    long.append({"dataset": d, "dataset_name": names[d], "stat": stat, "row": name,
                                 "column": c, "auprc": r[c], "n_pos": n[c],
                                 "n_neg": int((~y).sum())})
            piv = pd.DataFrame({name: h.reindex(idx).z.astype(float).values
                                for name, h in Rw.items()}, index=idx)
            masks = {"pooled": np.ones(len(y), bool), **{k: (t == k) | ~y for k in TIERS}}
            boot = Boot(y, masks)
            for g_, b_ in (("gpAE-NB", "NB-VAE"), ("gpAE-CRPS", "CRPS")):
                cols = [f"{g_} half B", f"{g_} half A", f"{b_} half B", f"{b_} half A"]
                if not all(c in piv for c in cols):
                    continue
                for mk in COLS:
                    msk = masks[mk]
                    if (msk & y).sum() == 0:
                        continue
                    v = [ap(y[msk], piv[c].values[msk]) for c in cols]
                    dl = (v[0] - v[1]) - (v[2] - v[3])
                    lo, hi = boot.diff2(*[piv[c].values for c in cols], mk)
                    con.append({"dataset": d, "dataset_name": names[d], "stat": stat, "item": "HOU",
                                "contrast": f"gap {g_} - gap {b_} (held-out - training)",
                                "a": f"{g_} gap", "b": f"{b_} gap", "mask": mk, "delta": dl,
                                "lo": lo, "hi": hi, "excludes0": bool(lo > 0 or hi < 0)})
            for item, cname, a, b in contrast_list():
                if a not in piv or b not in piv:
                    continue
                for mk in COLS:
                    msk = masks[mk]
                    if (msk & y).sum() == 0:
                        continue
                    dl = ap(y[msk], piv[a].values[msk]) - ap(y[msk], piv[b].values[msk])
                    lo, hi = boot.diff(piv[a].values, piv[b].values, mk)
                    con.append({"dataset": d, "dataset_name": names[d], "stat": stat, "item": item,
                                "contrast": cname, "a": a, "b": b, "mask": mk, "delta": dl,
                                "lo": lo, "hi": hi, "excludes0": bool(lo > 0 or hi < 0)})
    return fail, pd.DataFrame(long), pd.DataFrame(con)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True, help="TSV: dataset, dataset_name, row, path, method")
    p.add_argument("--scores-root", required=True, help="root of the rows' paths")
    p.add_argument("--tiers", action="append", required=True, metavar="CODE=FILE")
    p.add_argument("--datasets", nargs="+", help="dataset codes in order (default: as in --rows)")
    p.add_argument("--no-label-check", nargs="*", default=["S"],
                   help="datasets whose scorer labels are not the tier table's ed (Santinha)")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    if os.path.exists(a.out_dir):
        sys.exit(f"{a.out_dir} exists")
    table = pd.read_csv(a.rows, sep="\t")
    tiers = {k: tier_table(v) for k, v in (x.split("=", 1) for x in a.tiers)}
    datasets = a.datasets or list(dict.fromkeys(table.dataset))
    fail, L, C = run(table, a.scores_root, tiers, datasets,
                     [d for d in datasets if d not in a.no_label_check])
    os.makedirs(a.out_dir)
    L.to_csv(f"{a.out_dir}/long.csv", index=False)
    C.to_csv(f"{a.out_dir}/contrasts.csv", index=False)
    g = ["PASS" if not fail else f"FAIL ({len(fail)})"] + [f"FAIL {f}" for f in fail]
    open(f"{a.out_dir}/GUARDS.txt", "w").write("\n".join(g) + "\n")
    print(f"{len(L)} AUPRC rows, {len(C)} contrast rows; checks {g[0]}")
    sys.exit(0 if not fail else 1)


if __name__ == "__main__":
    main()
