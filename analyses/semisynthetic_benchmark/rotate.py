"""Partial rotation: many mixed-null screens per semi-synthetic screen, as post-processing (Extended
Data Fig. 1b).

With about 1e-4 false calls per null test, a few screens cannot show where false calls land, for
example whether small null perturbations are called more often than large ones. A pertscan run
stores a long table (perturbation, rep, l2) in which ``rep == 1`` is observed and the other
replicates are permutation nulls, which are exchangeable under the null. Partial rotation keeps
the planted perturbations observed and promotes one replicate r of the null perturbations::

    d_obs[planted] = rep 1                  # observed: R and the threshold stay as in the screen
    d_obs[nulls]   = rep r                  # a promoted permutation replicate (null by design)
    null_mat       = every rep except {1, r}   # r is excluded from its own null

One pertscan run gives up to 1,000 such mixed-null screens. They sharpen V, not R; confidence
intervals of the realised FDR come from the bootstrap over screens in ``aggregate.py``.
``score_screen`` scores a screen as pertscan's ``compute_sam_fdr`` does, in O(BK log BK);
``--verify`` checks this on each real screen first.

Inputs: per screen ``master_df.parquet`` (or ``.tsv.gz``), ``truth_perturbation.tsv`` and
``meta.json`` from ``run_screen.py``. Outputs (``--out``): ``rotation_screens.tsv`` (R and V per
rotation), ``rotation_null_calls.tsv`` (calls per null perturbation) and ``null_calls_by_n.tsv``
(false-call rate per null perturbation by size band).

    python -m analyses.semisynthetic_benchmark.rotate --dataset-glob 'screens/set_b/L*/seed*' \\
        --out aggregate/set_b_all --metrics l2_m50 l2_m100 l2_m250 l2_m500 l2_m1000 \\
        --max-rotations 300 --verify
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

Q_LEVELS = (0.01, 0.05, 0.10, 0.20)
#: cell-count bands for the "where do errors accumulate" decomposition
N_BANDS = [(0, 40), (40, 75), (75, 150), (150, 350), (350, 10 ** 9)]


def log(m):
    print(f"[rotate] {m}", flush=True)


# ---------------------------------------------------------------------------
# SAM screen scoring
# ---------------------------------------------------------------------------
def score_screen(d_obs, null_mat, s0_percentile=5.0):
    """Score one screen: observed distances vs a (reps x perts) null matrix.

    Algebraically identical to ``pertscan.stats.compute_sam_fdr`` for a single
    (n_cells, partition) block, but O(BK log BK) instead of O(BK^2): pertscan's function
    recomputes ``(z_null >= t).sum(axis=1)`` for every one of the K thresholds, whereas the
    expected null exceedance count at threshold t is the tail count of the pooled null
    z-values, which one sort answers for all thresholds at once. ``--verify`` asserts the
    equivalence against pertscan's function on the real screen.

    Returns ``(z_obs, qvals, s0)`` aligned to ``d_obs``.
    """
    null_mean = np.nanmean(null_mat, axis=0)
    null_std = np.nanstd(null_mat, axis=0, ddof=1)
    s0 = np.percentile(null_std[~np.isnan(null_std)], s0_percentile)

    denom = null_std + s0
    z_obs = (d_obs - null_mean) / denom
    z_null = (null_mat - null_mean) / denom
    B = null_mat.shape[0]

    zo = z_obs[~np.isnan(z_obs)]
    if zo.size == 0:
        return z_obs, np.full_like(z_obs, np.nan), s0
    thresholds = np.sort(zo)[::-1]                      # descending, as in compute_sam_fdr

    zo_asc = np.sort(zo)
    R = zo_asc.size - np.searchsorted(zo_asc, thresholds, side="left")

    zn = z_null[~np.isnan(z_null)]
    zn.sort()
    V = (zn.size - np.searchsorted(zn, thresholds, side="left")) / B

    fdr = V / np.maximum(R, 1)
    fdr_mono = np.clip(np.minimum.accumulate(fdr[::-1])[::-1], 0.0, 1.0)

    idx = np.searchsorted(-thresholds, -np.nan_to_num(z_obs, nan=np.inf), side="left")
    idx = np.minimum(idx, fdr_mono.size - 1)
    qvals = np.where(np.isnan(z_obs), np.nan, fdr_mono[idx])
    return z_obs, qvals, float(s0)


def verify_against_production(master_df, pivot, perts, s0_percentile=5.0,
                              partition_col="cell_type"):
    """Assert score_screen reproduces pertscan's own compute_sam_fdr on the real screen."""
    from pertscan.stats import compute_sam_fdr
    ref, _ = compute_sam_fdr(master_df, metrics=("l2",), s0_percentile=s0_percentile,
                             partition_col=partition_col)
    ref = ref.set_index("perturbation").loc[perts]

    obs_row = pivot.index.get_loc(1)
    mat = pivot.values
    null_mat = np.delete(mat, obs_row, axis=0)
    z, q, _ = score_screen(mat[obs_row], null_mat, s0_percentile)

    for name, got, want in (("z", z, ref["z_l2"].values), ("q", q, ref["qval_l2_sam"].values)):
        if not np.allclose(got, want, rtol=1e-9, atol=1e-12, equal_nan=True):
            bad = int(np.nansum(~np.isclose(got, want, rtol=1e-9, atol=1e-12,
                                            equal_nan=True)))
            raise AssertionError(f"score_screen disagrees with compute_sam_fdr on {name} "
                                 f"for {bad}/{len(want)} perturbations")
    print(f"[verify] score_screen == compute_sam_fdr on the real screen "
          f"({len(perts)} perturbations, z and q)", flush=True)
    return ref


# ---------------------------------------------------------------------------
# partial rotation
# ---------------------------------------------------------------------------
def band_of(n):
    for lo, hi in N_BANDS:
        if lo <= n < hi:
            return f"[{lo},{hi if hi < 10 ** 9 else 'inf'})"
    return "?"


def read_master(d):
    for name in ("master_df.parquet", "master_df.tsv.gz"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return pd.read_parquet(p) if p.endswith(".parquet") else \
                pd.read_csv(p, sep="\t")
    raise SystemExit(f"no master_df in {d}")


def rotate_dataset(d, metrics, max_rotations, s0_percentile, verify):
    master = read_master(d)
    truth = pd.read_csv(os.path.join(d, "truth_perturbation.tsv"), sep="\t")
    meta = json.load(open(os.path.join(d, "meta.json")))

    screens, null_rows = [], []
    for metric in metrics:
        if metric not in master.columns:
            log(f"  {os.path.basename(d)}: no column {metric}, skipping")
            continue
        piv = master.pivot_table(index="rep", columns="perturbation", values=metric)
        perts = list(piv.columns)
        t = truth.set_index("perturbation").loc[perts]
        planted = t.is_planted.values.astype(bool)
        n_cells = t.n_cells.values.astype(int)

        if verify:
            verify_against_production(
                master.rename(columns={metric: "l2"}), piv, perts,
                s0_percentile=s0_percentile,
                partition_col=[c for c in master.columns
                               if c not in ("perturbation", "rep", "n_cells")
                               and not c.startswith("l2")][0])

        mat = piv.values
        reps = list(piv.index)
        obs_row = reps.index(1)
        rot_rows = [i for i in range(len(reps)) if i != obs_row]
        if max_rotations and len(rot_rows) > max_rotations:
            step = len(rot_rows) / max_rotations           # deterministic thinning
            rot_rows = [rot_rows[int(i * step)] for i in range(max_rotations)]

        called_count = np.zeros((len(Q_LEVELS), len(perts)), dtype=np.int64)
        for r in rot_rows:
            d_obs = np.where(planted, mat[obs_row], mat[r])
            null_mat = np.delete(mat, [obs_row, r], axis=0)
            _, q, _ = score_screen(d_obs, null_mat, s0_percentile)
            for qi, ql in enumerate(Q_LEVELS):
                called = q < ql
                called_count[qi] += called
                R = int(called.sum())
                V = int((called & ~planted).sum())
                screens.append(dict(dataset=os.path.relpath(d), metric=metric,
                                    rotation=int(reps[r]), q_level=ql, R=R, V=V,
                                    realised_fdr=(V / R if R else 0.0),
                                    n_planted_called=int((called & planted).sum())))
        n_rot = len(rot_rows)
        for qi, ql in enumerate(Q_LEVELS):
            for i, p in enumerate(perts):
                if planted[i]:
                    continue
                null_rows.append(dict(dataset=os.path.relpath(d), metric=metric,
                                      q_level=ql, perturbation=p,
                                      n_cells=int(n_cells[i]),
                                      n_band=band_of(int(n_cells[i])),
                                      n_rotations=n_rot,
                                      n_called=int(called_count[qi, i])))
        v05 = [s["V"] for s in screens if s["metric"] == metric and s["q_level"] == 0.05]
        log(f"  {os.path.relpath(d)} {metric}: {n_rot} rotations, mean V@0.05={np.mean(v05):.2f}")
    return screens, null_rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", nargs="+",
                    default=["l2_m50", "l2_m100", "l2_m250", "l2_m500", "l2_m1000"])
    ap.add_argument("--s0-percentile", type=float, default=5.0)
    ap.add_argument("--max-rotations", type=int, default=0,
                    help="0 = use every replicate")
    ap.add_argument("--verify", action="store_true",
                    help="assert score_screen == pertscan's compute_sam_fdr first")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dirs = sorted(d for d in glob.glob(a.dataset_glob)
                  if os.path.isdir(d) and not d.rstrip("/").endswith("_pi0"))
    if not dirs:
        raise SystemExit(f"no datasets matched {a.dataset_glob}")
    log(f"{len(dirs)} datasets")

    screens, nulls = [], []
    for d in dirs:
        s, n, _ = rotate_dataset(d, a.metrics, a.max_rotations, a.s0_percentile, a.verify)
        screens.extend(s)
        nulls.extend(n)

    sc = pd.DataFrame(screens)
    nl = pd.DataFrame(nulls)
    sc.to_csv(f"{a.out}/rotation_screens.tsv", sep="\t", index=False)
    nl.to_csv(f"{a.out}/rotation_null_calls.tsv", sep="\t", index=False)

    # false-call rate per null perturbation, by cell count
    by_n = (nl.groupby(["metric", "q_level", "n_band"])
              .apply(lambda g: pd.Series({
                  "n_tests": int((g.n_rotations).sum()),
                  "n_called": int(g.n_called.sum()),
                  "rate": g.n_called.sum() / max(g.n_rotations.sum(), 1),
                  "n_perturbations": int(g.perturbation.nunique())}),
                     include_groups=False)
              .reset_index())
    by_n.to_csv(f"{a.out}/null_calls_by_n.tsv", sep="\t", index=False)

    log("")
    log("false-call rate per null perturbation-test, by arm size (q < 0.05):")
    sub = by_n[by_n.q_level == 0.05].pivot(index="n_band", columns="metric", values="rate")
    log(sub.to_string(float_format=lambda v: f"{v:.2e}"))
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
