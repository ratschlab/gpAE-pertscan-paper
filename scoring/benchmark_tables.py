"""AUPRC tables of the five-seed latent benchmark, one dataset at a time.

From the per-pair permutation-calibrated z of every method x seed x statistic (l2, energy,
silhouette) of one dataset, writes into a new --out-dir:
- ``auprc_per_seed.tsv``: AUPRC (scikit-learn's average_precision_score of z) per statistic,
  scope, method and seed. Scope ALL = every pair; a tier scope (WEAK, MID, STRONG) = the
  positives of that tier and all negatives (Santinha: one scope, the arrayed-validated pairs as
  positives, plus a descriptive EDND scope with the ED/ND labels).
- ``auprc_summary.tsv``: mean, s.d. (ddof 1), min and max over seeds; the role of the row (main,
  fixed_reference = PCA, supplementary = ContrastiveVI+); rank and best among the main rows.
- ``contrasts.tsv``: differences of five-seed means (DECLARED and EXTRA below), each with a
  two-level bootstrap 95% CI (pairs resampled within label strata, one draw shared by every
  method, seed, statistic and scope; seeds resampled per method), the pair-only and seed-only
  CIs, a perturbation-cluster bootstrap CI, the exact permutation p of the 5 + 5 seed-level
  AUPRCs, cross-seed wins and, with --control-null, the sign under the held-out control null.
- ``control_null_per_seed.tsv`` (with --control-null) and ``run.json``.

The inputs are checked first: every (statistic, method, seed) must hold exactly the reference
pairs and labels, the same cell counts and finite z, every method the expected seeds, and no two
seeds of a method the same z or T_obs. Scores come from --scores STAT=FILE (long tables: method,
seed, cell_type, perturbation, n_pert_cells, n_ctrl_cells, is_tp, in_eval, T_obs, z) or from
--latents scoring/latents.tsv with --scores-dir (per_pert_z.csv of the manifest's benchmark rows).

Example (from the repository root):
  python -m scoring.benchmark_tables --dataset shi --latents scoring/latents.tsv \\
      --scores-dir scores --out-dir tables/shi
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STATS = ("l2", "energy", "silhouette")
SEEDS = (1, 2, 3, 4, 42)
CHUNK = 1000

# rows of the tables; PCA is a fixed reference (one fit) and ContrastiveVI+ a supplementary row,
# neither eligible for "best"
ROW_ORDER = ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "MSE-AE", "scVI-NB", "scVI-ZINB",
             "ContrastiveVI"]
FIXED_REFS = ["PCA"]
SUPPLEMENTARY = ["ContrastiveVI+"]
# method names of the score files: the display names, and one alternative spelling
NAME_MAP = {**{m: m for m in ROW_ORDER + FIXED_REFS + SUPPLEMENTARY},
            "contrastiveVI+": "ContrastiveVI+"}

# contrasts (A, B) = A - B. DECLARED: the main contrasts; PRIMARY: the pre-declared primary family
# (pooled l2 of these two on Shi, Replogle essential and Frangieh). EXTRA: descriptive only.
DECLARED = [("gpAE-NB", "NB-VAE"), ("gpAE-NB", "scVI-NB"), ("gpAE-CRPS", "CRPS"),
            ("gpAE-CRPS", "scVI-NB")]
PRIMARY = [("gpAE-NB", "NB-VAE"), ("gpAE-NB", "scVI-NB")]
EXTRA = [("gpAE-NB", "scVI-ZINB"), ("gpAE-NB", "MSE-AE"), ("gpAE-NB", "ContrastiveVI"),
         ("gpAE-CRPS", "scVI-ZINB"), ("gpAE-CRPS", "MSE-AE"), ("gpAE-CRPS", "ContrastiveVI"),
         ("gpAE-NB", "gpAE-CRPS")]

TIER_SCOPES = ("ALL", "WEAK", "MID", "STRONG")
TIER_BOOT_SCOPES = ("ALL", "WEAK", "MID")
# Per dataset: the reference pair table (pairs, labels, tiers; paths inside this repository), the
# expected numbers of pairs and positives, the scopes, and the second word of the bootstrap seed:
# numpy SeedSequence([--rng, bootstrap_key]).
DATASETS = {
    "shi": dict(reference="labels/tables/shi/tiers.csv", label="ed", n_pairs=5293, n_pos=372,
                scopes=TIER_SCOPES, boot_scopes=TIER_BOOT_SCOPES, bootstrap_key=487,
                primary=True),
    "replogle_essential": dict(reference="labels/tables/replogle_essential/tiers.csv", label="ed",
                               n_pairs=1605, n_pos=1197, scopes=TIER_SCOPES,
                               boot_scopes=TIER_BOOT_SCOPES, bootstrap_key=264, primary=True),
    "frangieh": dict(reference="labels/tables/frangieh/tiers.csv", label="ed", n_pairs=630,
                     n_pos=102, scopes=TIER_SCOPES, boot_scopes=TIER_BOOT_SCOPES,
                     bootstrap_key=999, primary=True),
    "santinha": dict(reference="labels/tables/santinha/validated_pairs.csv", label="tp_perts",
                     tp_perts=("Dgcr8", "Dgcr14", "Ufd1l", "Gnb1l"),
                     ednd_reference="labels/tables/santinha/tiers_detail.csv",
                     ednd_column="pertscan_ed", n_pairs=84, n_pos=12, scopes=("ALL",),
                     boot_scopes=("ALL",), bootstrap_key=854, primary=False,
                     no_control_null="none (no surplus controls)"),
    "replogle_genome_wide": dict(reference="labels/tables/replogle_genome_wide/tiers.csv",
                                 label="ed", n_pairs=8916, n_pos=4095, scopes=TIER_SCOPES,
                                 boot_scopes=TIER_BOOT_SCOPES, bootstrap_key=808, primary=False),
}


# ----------------------------------------------------------------------------------------- io
def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def content_md5(p):
    """md5 of a file's content (gunzipped first when it ends in .gz)."""
    with open(p, "rb") as fh:
        b = fh.read()
    if p.endswith(".gz"):
        b = gzip.decompress(b)
    return md5_bytes(b)


def write_new(path, text):
    """Write a text file; refuse to overwrite."""
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite {path}")
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)


def write_new_df(df, path, sep="\t", float_format=None):
    write_new(path, df.to_csv(index=False, sep=sep, float_format=float_format))


def read_csv_any(p):
    if p.endswith(".gz"):
        with gzip.open(p, "rt") as fh:
            first = fh.readline()
        return pd.read_csv(p, sep="\t" if "\t" in first else ",", float_precision="round_trip",
                           low_memory=False)
    with open(p) as fh:
        first = fh.readline()
    return pd.read_csv(p, sep="\t" if "\t" in first else ",", float_precision="round_trip",
                       low_memory=False)


def as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


# ----------------------------------------------------------------------------------------- AUPRC
def ap_sklearn(y, z):
    """AUPRC: sklearn average_precision_score; NaN without a positive or a negative."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(average_precision_score(y, np.asarray(z, dtype=float)))


def sort_prep(z):
    """Descending order of z and the end index of every tie group (sklearn's threshold points)."""
    z = np.asarray(z, dtype=float)
    o = np.argsort(-z, kind="mergesort")
    zs = z[o]
    ends = np.flatnonzero(np.r_[zs[1:] != zs[:-1], True])
    return o, ends


def ap_weighted_sorted(Ws, ys, ends):
    """AUPRC for a batch of weight vectors (bootstrap replicates as multiplicities).
    Ws: (R, n) non-negative weights ALREADY in the descending-z order of this score vector;
    ys: (n,) 0/1 labels in the same order; ends: tie-group end indices (sort_prep).
    AP = sum over tie groups g of TPw(g) * precision(at the end of g) / P_w
       = sklearn's sum_n (R_n - R_{n-1}) P_n with weighted counts (ties grouped, zero-weight rows
       inert), so it equals sklearn on the expanded (index-resampled) sample.
    Returns (R,) float; NaN when a replicate has no positive or no negative weight."""
    tp = np.cumsum(Ws * ys[None, :], axis=1)[:, ends]
    al = np.cumsum(Ws, axis=1)[:, ends]
    dtp = np.diff(tp, axis=1, prepend=0.0)
    prec = np.divide(tp, al, out=np.zeros(tp.shape, dtype=float), where=al > 0)
    P = tp[:, -1]
    N = al[:, -1] - P
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = (dtp * prec).sum(axis=1) / P
    ap[(P <= 0) | (N <= 0)] = np.nan
    return ap


# ----------------------------------------------------------------------------------------- loading
def load_reference(D, repo=REPO):
    """The pair table of a dataset: canonical pair order (sorted cell_type, perturbation), label y,
    tier (ND / WEAK / MID / STRONG; 'POS'/'NEG' for Santinha), and for Santinha the ED/ND
    label."""
    r = read_csv_any(os.path.join(repo, D["reference"]))
    if "ct" in r.columns and "cell_type" not in r.columns:
        r = r.rename(columns={"ct": "cell_type", "pert": "perturbation"})
    r = r[["cell_type", "perturbation", "ed"] + (["tier"] if "tier" in r.columns else [])].copy()
    r["cell_type"] = r["cell_type"].astype(str)
    r["perturbation"] = r["perturbation"].astype(str)
    if r.duplicated(["cell_type", "perturbation"]).any():
        raise ValueError("duplicate pairs in the reference")
    r = r.sort_values(["cell_type", "perturbation"]).reset_index(drop=True)
    r["ed"] = as_bool(r["ed"]).astype(int)
    if D["label"] == "tp_perts":
        r["y"] = r["perturbation"].isin(D["tp_perts"]).astype(int)
        if not (r["y"] == r["ed"]).all():
            raise ValueError("tp-perts labels != reference ed")
        e = read_csv_any(os.path.join(repo, D["ednd_reference"]))
        if "ct" in e.columns and "cell_type" not in e.columns:
            e = e.rename(columns={"ct": "cell_type", "pert": "perturbation"})
        e = e.set_index(["cell_type", "perturbation"])[D.get("ednd_column", "ed")]
        r["ednd"] = as_bool(e.loc[list(zip(r.cell_type, r.perturbation))].reset_index(drop=True)
                            ).astype(int).values
        r["tier"] = np.where(r["y"] == 1, "POS", "NEG")
    else:
        r["y"] = r["ed"]
        bad = ((r["tier"] == "ND") != (r["y"] == 0)).sum()
        if bad:
            raise ValueError(f"{bad} pairs where tier ND != (ed == 0)")
    if len(r) != D["n_pairs"] or int(r["y"].sum()) != D["n_pos"]:
        raise ValueError(f"reference has {len(r)} pairs / {int(r['y'].sum())} positives, "
                         f"expected {D['n_pairs']} / {D['n_pos']}")
    return r


def _standardise(d):
    d = d.copy()
    d["method"] = d["method"].astype(str).map(lambda m: NAME_MAP.get(m, m))
    d["seed"] = d["seed"].astype(int)
    d["cell_type"] = d["cell_type"].astype(str)
    d["perturbation"] = d["perturbation"].astype(str)
    d["is_tp"] = as_bool(d["is_tp"]).astype(int)
    d["in_eval"] = as_bool(d["in_eval"])
    return d[["stat", "method", "seed", "cell_type", "perturbation", "n_pert_cells",
              "n_ctrl_cells", "is_tp", "in_eval", "T_obs", "z"]]


def load_long_tables(specs):
    """--scores STAT=FILE entries -> the standardised long table."""
    parts = []
    for spec in specs:
        st, sep, path = spec.partition("=")
        if not sep or st not in STATS:
            raise ValueError(f"--scores expects STAT=FILE with STAT in {STATS}, got {spec!r}")
        d = read_csv_any(path)
        d["stat"] = st
        parts.append(d)
    return _standardise(pd.concat(parts, ignore_index=True))


def load_from_manifest(latents_tsv, scores_dir, dataset):
    """The benchmark rows of one dataset, read from the scorer's per_pert_z.csv files."""
    with open(latents_tsv, newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t")
                if r["dataset"] == dataset and r["benchmark"]]
    if not rows:
        raise ValueError(f"no benchmark rows for {dataset} in {latents_tsv}")
    parts, cache = [], {}
    for st in STATS:
        for r in rows:
            p = os.path.join(scores_dir, f"{r['config']}_cal_{st}", "metrics", "per_pert_z.csv")
            if p not in cache:
                cache[p] = read_csv_any(p)
            d = cache[p]
            d = d[d["method"] == r["name"]].copy()
            if d.empty:
                raise ValueError(f"{p}: no rows for {r['name']}")
            d["stat"], d["method"], d["seed"] = st, r["method"], int(r["seed"])
            parts.append(d)
    return _standardise(pd.concat(parts, ignore_index=True))


def load_control_null(path, ref, expect_seeds=SEEDS):
    """Held-out control-null per-pair z: {stat: {method: {seed: z}}} in the reference order, the
    guide-pool z of the same file, and a description of the seeds it covers. The file has the
    columns statistic, method, seed, partition (= cell type), perturbation, z, baseline_z."""
    ps = read_csv_any(path)
    ps["m"] = ps["method"].map(NAME_MAP)            # methods outside the tables are dropped
    key = pd.MultiIndex.from_arrays([ref.cell_type, ref.perturbation])
    Zc, Zg = {}, {}
    for (st, m, s), g in ps.groupby(["statistic", "m", "seed"]):
        g = g.set_index(["partition", "perturbation"])
        if len(g) != len(ref) or len(key.difference(g.index)):
            raise ValueError(f"control null {st}/{m}/{s}: pairs differ from the reference")
        g = g.loc[key]
        Zc.setdefault(st, {}).setdefault(m, {})[int(s)] = g["z"].to_numpy(float)
        Zg.setdefault(st, {}).setdefault(m, {})[int(s)] = g["baseline_z"].to_numpy(float)
    seeds = sorted({int(s) for s in ps["seed"]})
    avail = ("seed 42 only" if seeds == [42] else
             f"{len(seeds)} seeds" if seeds == sorted(expect_seeds) else f"seeds {seeds}")
    return (Zc, Zg), avail


# ----------------------------------------------------------------------------------------- checks
def build_matrices(label, scores, ref, expect_seeds=SEEDS):
    """Input checks, then the score matrices. Returns Z = {stat: {method: {seed: z (n,) in the
    reference pair order}}}, T (same for T_obs) and a list of check lines. Raises ValueError
    listing every failure."""
    fails, lines = [], []
    key = list(zip(ref.cell_type, ref.perturbation))
    ref_idx = pd.MultiIndex.from_tuples(key, names=["cell_type", "perturbation"])
    Z, T = {}, {}
    cells = None
    ev = scores[scores["in_eval"]]
    n_groups = 0
    for (st, m, s), g in ev.groupby(["stat", "method", "seed"], sort=True):
        n_groups += 1
        g = g.set_index(["cell_type", "perturbation"])
        if g.index.duplicated().any():
            fails.append(f"{st}/{m}/{s}: duplicate pairs")
            continue
        miss, extra = len(ref_idx.difference(g.index)), len(g.index.difference(ref_idx))
        if miss or extra:
            fails.append(f"{st}/{m}/{s}: missing {miss}, extra {extra} vs the {len(ref_idx)} "
                         f"reference pairs")
            continue
        g = g.loc[ref_idx]
        z = g["z"].to_numpy(float)
        if not np.isfinite(z).all():
            fails.append(f"{st}/{m}/{s}: {int((~np.isfinite(z)).sum())} non-finite z")
        if label == "ed":
            nl = int((g["is_tp"].to_numpy() != ref["y"].to_numpy()).sum())
            if nl:
                fails.append(f"{st}/{m}/{s}: {nl} is_tp labels differ from the reference ed")
        else:   # Santinha: the file's is_tp is ED/ND (8/84); the scored label is the validated set
            nl = int((g["is_tp"].to_numpy() != ref["ednd"].to_numpy()).sum())
            if nl:
                fails.append(f"{st}/{m}/{s}: {nl} is_tp labels differ from the ED/ND reference")
        c = g[["n_pert_cells", "n_ctrl_cells"]].to_numpy()
        if cells is None:
            cells = c
        elif not np.array_equal(cells, c):
            fails.append(f"{st}/{m}/{s}: n_pert_cells / n_ctrl_cells differ from the first group")
        Z.setdefault(st, {}).setdefault(m, {})[s] = z
        T.setdefault(st, {}).setdefault(m, {})[s] = g["T_obs"].to_numpy(float)
    lines.append(f"{n_groups} (stat, method, seed) groups on exactly the {len(ref_idx)} reference "
                 f"pairs; labels == reference ({int(ref['y'].sum())} pos); cell counts identical "
                 f"across groups; all z finite")
    # seeds: same set per method in every statistic; expected set; distinct vectors
    methods = sorted({m for st in Z for m in Z[st]})
    closest = (np.inf, "")
    for m in methods:
        sets = {st: tuple(sorted(Z.get(st, {}).get(m, {}))) for st in STATS}
        if len(set(sets.values())) != 1:
            fails.append(f"{m}: seed sets differ across statistics {sets}")
        seeds = sets[STATS[0]]
        want = (42,) if m in FIXED_REFS else tuple(sorted(expect_seeds))
        if seeds != want:
            fails.append(f"{m}: seeds {seeds}, expected {want}")
        for st in STATS:
            for s1, s2 in itertools.combinations(seeds, 2):
                for nm, src in (("z", Z), ("T_obs", T)):
                    v1, v2 = src[st][m][s1], src[st][m][s2]
                    gap = float(np.abs(v1 - v2).max() / (1 + np.abs(v1).max()))
                    if nm == "z" and gap < closest[0]:
                        closest = (gap, f"{st}: {m} seed {s1} vs {s2}")
                    if gap <= 1e-6:
                        fails.append(f"{st}/{m}: seeds {s1} and {s2} have identical {nm} "
                                     f"(gap {gap:.1e})")
    lines.append(f"seed sets equal across statistics; {len(methods)} methods; distinct seeds "
                 f"(closest z gap {closest[0]:.1e}, {closest[1]})")
    if fails:
        raise ValueError("CHECKS FAILED:\n  " + "\n  ".join(fails[:40]))
    return Z, T, lines


def scope_mask(ref, scope):
    y = ref["y"].to_numpy()
    if scope == "ALL":
        return np.ones(len(ref), dtype=bool)
    return (y == 0) | (ref["tier"].to_numpy() == scope)


def per_seed_auprc(name, Z, ref, scopes):
    """Per-seed AUPRC (sklearn) per (stat, method, seed, scope). Tier scope = the tier's
    positives + ALL negatives."""
    y = ref["y"].to_numpy()
    rows = []
    for st in Z:
        for m in Z[st]:
            for s, z in Z[st][m].items():
                for sc in scopes:
                    msk = scope_mask(ref, sc)
                    rows.append(dict(dataset=name, stat=st, method=m, seed=s, scope=sc,
                                     auprc=ap_sklearn(y[msk], z[msk]), n_pos=int(y[msk].sum()),
                                     n_neg=int((y[msk] == 0).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------ statistics
def perm_test(a, b):
    """Exact permutation test of mean(a) - mean(b) over all relabellings (a, b: 1-d arrays)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = np.r_[a, b]
    n, k = len(v), len(a)
    obs = a.mean() - b.mean()
    tot = v.sum()
    ds_ = []
    for idx in itertools.combinations(range(n), k):
        sa = v[list(idx)].sum()
        ds_.append(sa / k - (tot - sa) / (n - k))
    ds_ = np.array(ds_)
    eps = 1e-12
    p2 = float(np.mean(np.abs(ds_) >= abs(obs) - eps))
    p1 = float(np.mean(ds_ >= obs - eps))
    return obs, p2, p1, len(ds_)


def draw_pair_weights(rng, strata_idx, n, b):
    """(b, n) multiplicities: within each stratum, len(stratum) draws with replacement."""
    W = np.zeros((b, n), dtype=np.int32)
    for idx in strata_idx:
        k = len(idx)
        d = rng.integers(0, k, size=(b, k))
        cnt = np.bincount((d + (np.arange(b) * k)[:, None]).ravel(),
                          minlength=b * k).reshape(b, k)
        W[:, idx] = cnt
    return W


def draw_cluster_weights(rng, cl_strata, pair_cluster, n_cl, b):
    """(b, n) multiplicities from resampling clusters (perturbations) within cluster strata."""
    Cw = np.zeros((b, n_cl), dtype=np.int32)
    for idx in cl_strata:
        k = len(idx)
        d = rng.integers(0, k, size=(b, k))
        cnt = np.bincount((d + (np.arange(b) * k)[:, None]).ravel(),
                          minlength=b * k).reshape(b, k)
        Cw[:, idx] = cnt
    return Cw[:, pair_cluster]


def boot_ap(Z, ref, methods, scopes, weight_fn, B):
    """AP per replicate: {(stat, scope, method): (B, n_seeds)} using weight_fn(b) -> (b, n) int
    weights, one draw per chunk shared by every vector."""
    y = ref["y"].to_numpy().astype(float)
    masks = {sc: scope_mask(ref, sc) for sc in scopes}
    prep, out = {}, {}
    for st in Z:
        for m in methods:
            seeds = sorted(Z[st][m])
            for j, s in enumerate(seeds):
                prep[(st, m, j)] = sort_prep(Z[st][m][s])
            for sc in scopes:
                out[(st, sc, m)] = np.empty((B, len(seeds)))
    done = 0
    while done < B:
        b = min(CHUNK, B - done)
        W = weight_fn(b).astype(float)
        for (st, m, j), (o, ends) in prep.items():
            Wo = W[:, o]
            yo = y[o]
            for sc in scopes:
                Ws = Wo if sc == "ALL" else Wo * masks[sc][o][None, :]
                out[(st, sc, m)][done:done + b, j] = ap_weighted_sorted(Ws, yo, ends)
        done += b
    return out


def ci(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------------------- tables
def summary_table(perseed, methods_present):
    """Mean, s.d., min, max over seeds per (stat, scope, method), role, and the rank / best
    among the main rows."""
    role = {m: ("main" if m in ROW_ORDER else "fixed_reference" if m in FIXED_REFS
                else "supplementary") for m in methods_present}
    summ = (perseed.groupby(["dataset", "stat", "scope", "method"], sort=False)["auprc"]
            .agg(mean="mean", sd=lambda v: v.std(ddof=1) if len(v) > 1 else np.nan,
                 n_seeds="count", min="min", max="max").reset_index())
    summ["role"] = summ["method"].map(role)
    summ["n_pos"] = summ.apply(lambda r: perseed[(perseed.scope == r.scope)]["n_pos"].iloc[0],
                               axis=1)
    summ["n_neg"] = summ.apply(lambda r: perseed[(perseed.scope == r.scope)]["n_neg"].iloc[0],
                               axis=1)
    summ["rank_main"] = np.nan
    summ["best_main"] = False
    for (st, sc), g in summ.groupby(["stat", "scope"]):
        gm = g[g.role == "main"]
        rk = gm["mean"].rank(ascending=False, method="min")
        summ.loc[gm.index, "rank_main"] = rk
        summ.loc[gm.index, "best_main"] = gm["mean"] >= gm["mean"].max() - 1e-12
    summ["method"] = pd.Categorical(summ["method"], categories=methods_present, ordered=True)
    summ = summ.sort_values(["stat", "scope", "method"]).reset_index(drop=True)
    summ["method"] = summ["method"].astype(str)
    return summ


def control_null_table(name, cn, Z, ref, scopes):
    Zc, Zg = cn
    rows = []
    y = ref["y"].to_numpy()
    for st in Zc:
        for m in Zc[st]:
            for s in Zc[st][m]:
                if not np.array_equal(Zg[st][m][s], Z[st][m][s]):
                    raise ValueError(f"control-null file guide z != scored z: {st}/{m}/{s}")
                for sc in scopes:
                    msk = scope_mask(ref, sc)
                    rows.append(dict(dataset=name, stat=st, scope=sc, method=m, seed=s,
                                     auprc_control_null=ap_sklearn(y[msk], Zc[st][m][s][msk]),
                                     auprc_guide_pool=ap_sklearn(y[msk], Z[st][m][s][msk])))
    return pd.DataFrame(rows)


def contrasts_table(name, D, Z, ref, perseed, cn_seed, cn_avail, B, B_cluster, rng_word, say):
    con_list = [(A, Bm, "primary" if (A, Bm) in PRIMARY and D["primary"] else "declared")
                for A, Bm in DECLARED] + [(A, Bm, "extra") for A, Bm in EXTRA]
    con_list = [c for c in con_list if c[0] in Z["l2"] and c[1] in Z["l2"]]
    boot_methods = sorted({m for c in con_list for m in c[:2]})
    scopes = list(D["boot_scopes"])
    ss = np.random.SeedSequence([rng_word, D["bootstrap_key"]])
    r_pair, r_seed, r_cl = [np.random.default_rng(x) for x in ss.spawn(3)]
    strata = ref["tier"].to_numpy()
    strata_idx = [np.flatnonzero(strata == k) for k in sorted(set(strata))]
    n = len(ref)
    say(f"[boot] B {B} pair-level (strata {dict(zip(*np.unique(strata, return_counts=True)))}), "
        f"B {B_cluster} perturbation-cluster; methods {boot_methods}; scopes {scopes}")
    t1 = time.time()
    AP_pair = boot_ap(Z, ref, boot_methods, scopes,
                      lambda b: draw_pair_weights(r_pair, strata_idx, n, b), B)
    say(f"[boot] pair-level AP replicates done in {time.time() - t1:.0f} s")
    perts = ref["perturbation"].to_numpy()
    cl_names, pair_cluster = np.unique(perts, return_inverse=True)
    if D["label"] == "tp_perts":
        lab = np.isin(cl_names, D["tp_perts"])
        cl_strata = [np.flatnonzero(lab), np.flatnonzero(~lab)]
    else:
        cl_strata = [np.arange(len(cl_names))]
    t1 = time.time()
    AP_cl = boot_ap(Z, ref, boot_methods, scopes,
                    lambda b: draw_cluster_weights(r_cl, cl_strata, pair_cluster,
                                                   len(cl_names), b), B_cluster)
    say(f"[boot] cluster AP replicates ({len(cl_names)} perturbations) done in "
        f"{time.time() - t1:.0f} s")
    # seed draws: independent per method, shared across statistics / scopes; one set per family
    nseed = {m: len(Z["l2"][m]) for m in boot_methods}
    K = {m: r_seed.multinomial(nseed[m], [1 / nseed[m]] * nseed[m], size=B) for m in boot_methods}
    Kc = {m: r_seed.multinomial(nseed[m], [1 / nseed[m]] * nseed[m], size=B_cluster)
          for m in boot_methods}
    psd = perseed.set_index(["stat", "scope", "method", "seed"])["auprc"]
    rows = []
    for st in STATS:
        for sc in scopes:
            for A, Bm, kind in con_list:
                sa = sorted(Z[st][A])
                sb = sorted(Z[st][Bm])
                va = np.array([psd[(st, sc, A, s)] for s in sa])
                vb = np.array([psd[(st, sc, Bm, s)] for s in sb])
                delta, p2, p1, nperm = perm_test(va, vb)
                wins = int(sum(x > y for x in va for y in vb))
                ties = int(sum(x == y for x in va for y in vb))
                apA, apB = AP_pair[(st, sc, A)], AP_pair[(st, sc, Bm)]
                two = (K[A] * apA).sum(1) / nseed[A] - (K[Bm] * apB).sum(1) / nseed[Bm]
                pair_only = apA.mean(1) - apB.mean(1)
                seed_only = ((K[A] * va[None, :]).sum(1) / nseed[A]
                             - (K[Bm] * vb[None, :]).sum(1) / nseed[Bm])
                cA, cB = AP_cl[(st, sc, A)], AP_cl[(st, sc, Bm)]
                clus = (Kc[A] * cA).sum(1) / nseed[A] - (Kc[Bm] * cB).sum(1) / nseed[Bm]
                # 'primary' = the pre-declared primary family: pooled (ALL) l2 only; other cells
                # of those two contrasts are 'declared' (descriptive), like the other two rows
                knd = kind if (kind != "primary" or (st == "l2" and sc == "ALL")) else "declared"
                r = dict(dataset=name, stat=st, scope=sc, contrast=f"{A} - {Bm}", A=A, B=Bm,
                         kind=knd, mean_A=va.mean(), mean_B=vb.mean(), delta=delta,
                         ci_lo=ci(two)[0], ci_hi=ci(two)[1],
                         boot_se=float(np.nanstd(two, ddof=1)),
                         boot_frac_le0=float(np.mean(two[np.isfinite(two)] <= 0)),
                         boot_n_nan=int((~np.isfinite(two)).sum()),
                         ci_pair_only_lo=ci(pair_only)[0], ci_pair_only_hi=ci(pair_only)[1],
                         ci_seed_only_lo=ci(seed_only)[0], ci_seed_only_hi=ci(seed_only)[1],
                         ci_cluster_lo=ci(clus)[0], ci_cluster_hi=ci(clus)[1],
                         cluster_n_nan=int((~np.isfinite(clus)).sum()),
                         p_perm_two_sided=p2, p_perm_one_sided_A_gt_B=p1, n_perm=nperm,
                         wins_cross_seed=f"{wins}/{len(va) * len(vb)}", ties_cross_seed=ties,
                         n_seeds_A=len(va), n_seeds_B=len(vb), n_boot=B,
                         n_boot_cluster=B_cluster,
                         n_pos=int(perseed[(perseed.scope == sc)]["n_pos"].iloc[0]),
                         n_neg=int(perseed[(perseed.scope == sc)]["n_neg"].iloc[0]),
                         control_null=cn_avail, delta_control_null=np.nan,
                         sign_holds_control_null="")
                if cn_seed is not None:
                    g = cn_seed[(cn_seed.stat == st) & (cn_seed.scope == sc)]
                    ga, gb = g[g.method == A], g[g.method == Bm]
                    if len(ga) and len(gb):
                        dc = ga["auprc_control_null"].mean() - gb["auprc_control_null"].mean()
                        r["delta_control_null"] = dc
                        ref_delta = delta                      # 5 seeds: the 5-seed delta
                        if cn_avail == "seed 42 only":         # like with like: seed-42 delta
                            ref_delta = (ga["auprc_guide_pool"].mean()
                                         - gb["auprc_guide_pool"].mean())
                            r["delta_guide_pool_seed42"] = ref_delta
                        r["sign_holds_control_null"] = (
                            "yes" if np.sign(dc) == np.sign(ref_delta) and ref_delta != 0
                            else "no")
                    else:
                        r["sign_holds_control_null"] = ("n/a (method not in the control-null "
                                                        "panel)")
                rows.append(r)
    con = pd.DataFrame(rows)
    say(f"[contrasts] {len(con)} rows ({con['kind'].value_counts().to_dict()})")
    return con


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--scores", action="append", metavar="STAT=FILE",
                     help="long per-pair table of one statistic (repeatable)")
    src.add_argument("--latents", help="latent manifest (scoring/latents.tsv); needs --scores-dir")
    ap.add_argument("--scores-dir", help="folder of the scorer outputs <config>_cal_<statistic>/")
    ap.add_argument("--control-null", help="per-pair z under the held-out control null")
    ap.add_argument("--name", help="dataset label written into the tables (default: --dataset)")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--B-cluster", type=int, default=10000)
    ap.add_argument("--rng", type=int, default=20261030)
    ap.add_argument("--out-dir", required=True, help="new folder for the tables")
    a = ap.parse_args(argv)
    if a.latents and not a.scores_dir:
        ap.error("--latents needs --scores-dir")
    D = DATASETS[a.dataset]
    name = a.name or a.dataset
    t0 = time.time()
    if os.path.exists(a.out_dir):
        raise FileExistsError(f"{a.out_dir} exists")
    os.makedirs(a.out_dir)
    log = []

    def say(s):
        print(s, flush=True)
        log.append(s)

    ref = load_reference(D)
    scores = (load_long_tables(a.scores) if a.scores
              else load_from_manifest(a.latents, a.scores_dir, a.dataset))
    Z, T, glines = build_matrices(D["label"], scores, ref)
    for g in glines:
        say(f"[check] {g}")
    methods_present = [m for m in ROW_ORDER + FIXED_REFS + SUPPLEMENTARY if m in Z["l2"]]
    missing_rows = [m for m in ROW_ORDER if m not in Z["l2"]]
    if missing_rows:
        raise ValueError(f"{a.dataset}: main rows missing: {missing_rows}")
    say(f"[data] {a.dataset}: {len(ref)} pairs, {int(ref['y'].sum())} positives; "
        f"methods {methods_present}")

    perseed = per_seed_auprc(name, Z, ref, D["scopes"])
    if D["label"] == "tp_perts":    # descriptive ED/ND column next to the validated set
        ye = ref["ednd"].to_numpy()
        extra = [dict(dataset=name, stat=st, method=m, seed=s, scope="EDND",
                      auprc=ap_sklearn(ye, z), n_pos=int(ye.sum()), n_neg=int((ye == 0).sum()))
                 for st in Z for m in Z[st] for s, z in Z[st][m].items()]
        perseed = pd.concat([perseed, pd.DataFrame(extra)], ignore_index=True)
    summ = summary_table(perseed, methods_present)

    cn_seed, cn_avail = None, D.get("no_control_null", "none")
    if a.control_null:
        cn, cn_avail = load_control_null(a.control_null, ref)
        cn_seed = control_null_table(name, cn, Z, ref, D["scopes"])
        write_new_df(cn_seed, os.path.join(a.out_dir, "control_null_per_seed.tsv"))
        say(f"[control-null] {cn_avail}: {cn_seed.groupby(['stat', 'method', 'seed']).ngroups} "
            f"groups (guide z in that file == scored z, bitwise)")
    con = contrasts_table(name, D, Z, ref, perseed, cn_seed, cn_avail, a.B, a.B_cluster, a.rng,
                          say)

    write_new_df(perseed.sort_values(["stat", "scope", "method", "seed"]),
                 os.path.join(a.out_dir, "auprc_per_seed.tsv"))
    write_new_df(summ, os.path.join(a.out_dir, "auprc_summary.tsv"))
    write_new_df(con, os.path.join(a.out_dir, "contrasts.tsv"))
    inputs = [dict(path=p, content_md5=content_md5(p)) for p in
              ([s.partition("=")[2] for s in a.scores] if a.scores else [])
              + [os.path.join(REPO, D["reference"])] + ([a.control_null] if a.control_null else [])]
    run = dict(dataset=a.dataset, name=name, B=a.B, B_cluster=a.B_cluster,
               rng=[a.rng, D["bootstrap_key"]], chunk=CHUNK, checks=glines, inputs=inputs,
               control_null=cn_avail, methods=methods_present, scopes=list(D["scopes"]),
               boot_scopes=list(D["boot_scopes"]), runtime_s=round(time.time() - t0, 1), log=log)
    write_new(os.path.join(a.out_dir, "run.json"),
              json.dumps(run, indent=1, default=lambda x: x.item() if hasattr(x, "item")
                         else str(x)))
    say(f"[done] {a.dataset} -> {a.out_dir} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
