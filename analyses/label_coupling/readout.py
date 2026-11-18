"""Label-coupling readout of Shi (also run for Frangieh and Replogle essential): AUPRC of every
method's per-pair z on the cells of half A and of half B, against labels made on half A.

pertscan labels the pairs on the cells of half A (the label half) of the 50/50 split. Every
full-data latent is scored on the cells of half B (the independent half) and of half A, against
the half-A labels. Three views per method:
  newB    half-B cells, half-A labels: no scored cell made the labels
  labA    half-A cells, half-A labels: the coupled reference, same labels and power
  paperB  half-B cells, the full-data labels of the benchmark
Per view and method: AUPRC per seed (average precision, ties grouped as scikit-learn groups them),
its mean, minimum and maximum. Per contrast (a minus b) and view: the difference of the seed means
with a two-level bootstrap CI (pairs resampled within label, seeds resampled per method; B draws).
newB and labA share each draw of pairs and seeds, which gives the CI of the inflation
labA - newB (the extra drop of a over b). One seeded generator runs through the datasets,
statistics, contrasts and draws in this order, so the CIs depend on which datasets and families
are present.

Inputs: --scores-dir holds the scorer's per-pair z, half<A|B>_<dataset>_<group>/<stat>/
per_pert_z.csv; method names <family>_s<seed>_h<A|B> (rows named anchor_* are checks and are
left out). --paper-labels <dataset>=<tier table> (columns ct, pert, ed: the benchmark's labels).
Outputs in --out-dir: auprc.tsv and contrasts.tsv.

Example (Shi):
  python -m analyses.label_coupling.readout --scores-dir scores --dataset shi \\
      --paper-labels shi=labels/tables/shi/tiers.csv --out-dir readout/shi
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

SEED = 20261105
CONTRASTS = [("gpae_nb", "scvi_nb"), ("gpae_nb", "nb_vae"), ("gpae_nb", "pca"),
             ("gpae_crps", "crps"), ("gpae_crps", "scvi_nb"), ("gpae_nb_b1", "nb_vae"),
             ("gpae_nb_b1", "scvi_nb"), ("gpae_nb_b1", "gpae_nb_ref"), ("gpae_crps_b1", "crps"),
             ("gpae_crps_b1", "gpae_crps_ref")]


def ap(y, s):
    """scikit-learn's average_precision_score (ties grouped by score), vectorised."""
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    s = s[o]
    last = np.r_[np.diff(s) != 0, True]
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    prec = tp / (tp + fp)
    rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def paper_labels(path):
    t = pd.read_csv(path)
    ed = t["ed"].astype(str).str.lower().isin({"true", "1"})
    return {(str(c), str(p)): bool(v) for c, p, v in zip(t["ct"], t["pert"], ed)}


def load(scores_dir, ds, stat, half):
    files = sorted(glob.glob(f"{scores_dir}/half{half}_{ds}_*/{stat}/per_pert_z.csv"))
    fr = [pd.read_csv(f) for f in files]
    if not fr:
        return None
    d = pd.concat(fr, ignore_index=True)
    d = d[d["in_eval"].astype(bool) & ~d["method"].str.startswith("anchor_")].copy()
    d["family"] = d["method"].str.replace(r"_s\d+_h[AB]$", "", regex=True)
    d["seed"] = d["method"].str.extract(r"_s(\d+)_h[AB]$")[0]
    d["key"] = list(zip(d["cell_type"].astype(str), d["perturbation"].astype(str)))
    return d


def zmat(d, fam, keys):
    """seeds x pairs matrix of z for one family, columns ordered as keys."""
    g = d[d["family"] == fam]
    if g.empty:
        return None
    w = g.pivot_table(index="seed", columns="key", values="z", aggfunc="first")
    return w.reindex(columns=pd.Index(keys, tupleize_cols=False)).to_numpy()


def mean_ap(Z, y, cols, rows):
    return np.mean([ap(y[cols], Z[r, cols]) for r in rows])


def analyse(scores_dir, ds, stat, lab, rng, B):
    dB, dA = load(scores_dir, ds, stat, "B"), load(scores_dir, ds, stat, "A")
    if dB is None:
        return [], []
    pairs = dB.drop_duplicates("key")[["key", "is_tp"]]
    keys = list(pairs["key"])
    yA = pairs["is_tp"].astype(bool).to_numpy().astype(float)
    pp = np.array([lab.get(k) for k in keys], dtype=object)
    okP = np.array([v is not None for v in pp])
    yP = np.array([bool(v) if v is not None else False for v in pp], float)
    views = {"newB": (dB, yA, np.arange(len(keys)))}
    if dA is not None:
        views["labA"] = (dA, yA, np.arange(len(keys)))
    views["paperB"] = (dB, yP, np.where(okP)[0])
    fams = sorted(set(dB["family"]))
    rows = []
    Z0 = zmat(dB, fams[0], keys)
    r0 = ~np.isnan(Z0[0])
    if abs(ap(yA[r0], Z0[0][r0]) - average_precision_score(yA[r0], Z0[0][r0])) >= 1e-12:
        raise AssertionError("vectorised AUPRC differs from scikit-learn's")
    for v, (d, y, cols) in views.items():
        for f in fams:
            Z = zmat(d, f, keys)
            if Z is None:
                continue
            aps = [ap(y[cols], Z[r, cols]) for r in range(Z.shape[0])]
            rows.append((ds, stat, v, f, np.mean(aps), np.min(aps), np.max(aps), len(aps),
                         int(y[cols].sum()), len(cols)))
    dl = []
    for a, b in CONTRASTS:
        mats = {}
        for v, (d, y, cols) in views.items():
            Za, Zb = zmat(d, a, keys), zmat(d, b, keys)
            if Za is None or Zb is None:
                continue
            mats[v] = (Za, Zb, y, cols)
        if not mats:
            continue
        obs = {v: mean_ap(Za, y, cols, range(len(Za))) - mean_ap(Zb, y, cols, range(len(Zb)))
               for v, (Za, Zb, y, cols) in mats.items()}
        draws = {v: [] for v in mats}
        infl = []
        na, nb = len(next(iter(mats.values()))[0]), len(next(iter(mats.values()))[1])
        for _ in range(B):
            ra, rb = rng.integers(0, na, na), rng.integers(0, nb, nb)
            dd = {}
            for v, (Za, Zb, y, cols) in mats.items():
                pos, neg = cols[y[cols] == 1], cols[y[cols] == 0]
                c = (np.r_[pos[rng.integers(0, len(pos), len(pos))],
                           neg[rng.integers(0, len(neg), len(neg))]] if v == "paperB" else None)
                if v != "paperB":
                    if "c_shared" not in dd:
                        dd["c_shared"] = np.r_[pos[rng.integers(0, len(pos), len(pos))],
                                               neg[rng.integers(0, len(neg), len(neg))]]
                    c = dd["c_shared"]
                dd[v] = mean_ap(Za, y, c, ra) - mean_ap(Zb, y, c, rb)
                draws[v].append(dd[v])
            if "labA" in dd and "newB" in dd:
                infl.append(dd["labA"] - dd["newB"])
        for v in mats:
            lo, hi = np.percentile(draws[v], [2.5, 97.5])
            if not (lo - 1e-9 <= obs[v] <= hi + 1e-9):
                print(f"WARNING {ds} {stat} {v} {a}-{b}: estimate {obs[v]:+.3f} outside CI "
                      f"[{lo:+.3f}, {hi:+.3f}]")
            dl.append((ds, stat, v, f"{a} - {b}", obs[v], lo, hi))
        if infl:
            lo, hi = np.percentile(infl, [2.5, 97.5])
            dl.append((ds, stat, "inflation (labA - newB)", f"{a} - {b}", obs["labA"] - obs["newB"],
                       lo, hi))
    return rows, dl


def main():
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap_.add_argument("--scores-dir", required=True)
    ap_.add_argument("--dataset", nargs="+", required=True,
                     help="dataset names of the score folders, in the order the readout runs them")
    ap_.add_argument("--paper-labels", action="append", required=True, metavar="DATASET=FILE",
                     help="the benchmark's label table of a dataset (columns ct, pert, ed)")
    ap_.add_argument("--B", type=int, default=1000)
    ap_.add_argument("--out-dir", required=True)
    a = ap_.parse_args()
    labels = dict(x.split("=", 1) for x in a.paper_labels)
    rng = np.random.default_rng(SEED)
    R, Dl = [], []
    for ds in a.dataset:
        lab = paper_labels(labels[ds])
        for stat in ("l2", "energy", "silhouette"):
            r, d = analyse(a.scores_dir, ds, stat, lab, rng, a.B)
            R += r
            Dl += d
    A = pd.DataFrame(R, columns=["dataset", "stat", "view", "method", "ap_mean", "ap_min", "ap_max",
                                 "n_seeds", "n_pos", "n_pairs"])
    Dt = pd.DataFrame(Dl, columns=["dataset", "stat", "view", "contrast", "delta", "lo", "hi"])
    os.makedirs(a.out_dir, exist_ok=True)
    A.to_csv(os.path.join(a.out_dir, "auprc.tsv"), sep="\t", index=False)
    Dt.to_csv(os.path.join(a.out_dir, "contrasts.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    main()
