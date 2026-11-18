"""Aggregate a set of semi-synthetic screens: calibration, power, and where errors land.

1. Calibration: nominal q against realised FDR, per m (``top_n``). The realised FDR is the pooled
   ratio ``sum(V) / sum(R)`` over screens, not the mean of the per-screen ratios: a screen with 2
   calls and a screen with 40 are not equally informative about the FDR. The interval is a bootstrap
   over screens (2,000 resamples, ``numpy.random.default_rng(0)``), because false calls are
   overdispersed across screens (most screens make none, a few make several), which a binomial
   interval would understate. ``P(V >= 1)`` and the distribution of V are reported alongside.
2. Power: detection rate per (number of affected genes x |log2 FC| x cells per perturbation), per m,
   with a Wilson interval. Every m saw the identical permutation draw within a run, so the
   comparison of m carries no permutation noise.
3. Signal leakage: planted screen against its matched screen without responding cells
   (``seed<nnn>_pi0``), when that exists.

With ``--rotation-dir`` it also prints the false-call rate by null-perturbation size from
``rotate.py``.

Inputs: per screen ``sam_with_truth.tsv`` and ``meta.json`` from ``run_screen.py``.
Outputs (``--out``): ``calibration.tsv``, ``power_cells.tsv``, ``datasets.tsv``, ``leakage.tsv``
(if twins exist), ``summary.json`` and, with ``--rotation-dir``, ``null_calls_by_n_wide.tsv``.

    python -m analyses.semisynthetic_benchmark.aggregate --dataset-glob 'screens/set_b/L*/seed*' \\
        --out aggregate/set_b_all --rotation-dir aggregate/set_b_all
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

Q_LEVELS = (0.01, 0.05, 0.10, 0.20)
N_BOOT = 2000


def log(m):
    print(f"[agg] {m}", flush=True)


def load(dirs):
    frames, metas = [], []
    for d in dirs:
        f = os.path.join(d, "sam_with_truth.tsv")
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f, sep="\t")
        meta = json.load(open(os.path.join(d, "meta.json")))
        df["dataset"] = os.path.relpath(d)
        df["seed"] = meta["master_seed"]
        # per-probe, not per-dataset: in the sparsity x cells crossing one screen holds
        # several sparsities, so the dataset-level meta value is a list, not a scalar
        df["sparsity"] = df["n_affected_genes"]
        df["is_pi0"] = meta.get("pi0", False)
        frames.append(df)
        metas.append(dict(dataset=os.path.relpath(d), **{
            k: meta[k] for k in ("master_seed", "K", "pi1",
                                 "predicted_library_loss", "median_library_after",
                                 "crossing", "ballast_factor", "target_library_loss")
            if k in meta},
            n_affected_genes=json.dumps(meta.get("n_affected_genes")),
            lambdas=json.dumps(meta.get("lambdas")),
            s0=json.dumps(meta.get("s0_values", {}))))
    if not frames:
        raise SystemExit("no sam_with_truth.tsv found")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(metas)


def metrics_in(df):
    return sorted({c[len("qval_"):-len("_sam")] for c in df.columns
                   if c.startswith("qval_") and c.endswith("_sam")},
                  key=lambda m: int(m.split("_m")[-1]) if "_m" in m else 0)


def calibration(df, metrics):
    rows = []
    rng = np.random.default_rng(0)
    datasets = df.dataset.unique()
    for m in metrics:
        q = df[f"qval_{m}_sam"]
        for ql in Q_LEVELS:
            called = (q < ql).values
            per = (df.assign(_c=called)
                     .groupby("dataset")
                     .apply(lambda g: pd.Series({
                         "R": int(g._c.sum()),
                         "V": int((g._c & ~g.is_planted).sum())}),
                            include_groups=False))
            R, V = int(per.R.sum()), int(per.V.sum())
            # bootstrap over DATASETS -- screens are the independent unit, not tests
            idx = rng.integers(0, len(per), size=(N_BOOT, len(per)))
            bs = per.V.values[idx].sum(1) / np.maximum(per.R.values[idx].sum(1), 1)
            rows.append(dict(metric=m, top_n=int(m.split("_m")[-1]), q_level=ql,
                             n_screens=len(datasets), total_calls=R, total_false=V,
                             realised_fdr=(V / R if R else np.nan),
                             ci_lo=float(np.percentile(bs, 2.5)),
                             ci_hi=float(np.percentile(bs, 97.5)),
                             p_any_false=float((per.V > 0).mean()),
                             mean_V=float(per.V.mean()), max_V=int(per.V.max()),
                             silent_screens=float((per.R == 0).mean())))
    return pd.DataFrame(rows)


def power(df, metrics):
    p = df[df.is_planted].copy()
    rows = []
    for m in metrics:
        q = p[f"qval_{m}_sam"]
        for ql in Q_LEVELS:
            g = (p.assign(_hit=(q < ql).values)
                  .groupby(["sparsity", "lambda_log2fc", "n_cells"])
                  .agg(n_trials=("_hit", "size"), n_hits=("_hit", "sum"))
                  .reset_index())
            g["power"] = g.n_hits / g.n_trials
            # Wilson interval -- the trial counts here are small enough that the normal
            # approximation misbehaves near 0 and 1
            z, n, ph = 1.96, g.n_trials, g.power
            den = 1 + z ** 2 / n
            centre = (ph + z ** 2 / (2 * n)) / den
            half = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
            g["ci_lo"], g["ci_hi"] = (centre - half).clip(0), (centre + half).clip(upper=1)
            g["metric"], g["top_n"], g["q_level"] = m, int(m.split("_m")[-1]), ql
            rows.append(g)
    return pd.concat(rows, ignore_index=True)


def leakage(dirs, metrics):
    """Planted run vs its matched pi1=0 twin: how far do planted effects move the NULLS?

    The two datasets share arms, sizes and background thinning, so the permutation pool is
    identical and any shift in the nulls' z is attributable purely to planted signal leaking
    into the permutation null.
    """
    rows = []
    for d in dirs:
        twin = d.rstrip("/") + "_pi0"
        f1, f0 = (os.path.join(x, "sam_with_truth.tsv") for x in (d, twin))
        if not (os.path.exists(f1) and os.path.exists(f0)):
            continue
        a = pd.read_csv(f1, sep="\t").set_index("perturbation")
        b = pd.read_csv(f0, sep="\t").set_index("perturbation")
        shared = a.index.intersection(b.index)
        nulls = shared[~a.loc[shared, "is_planted"].values]
        for m in metrics:
            zc, nc = f"z_{m}", f"null_std_{m}"
            if zc not in a.columns or zc not in b.columns:
                continue
            rows.append(dict(dataset=os.path.relpath(d), metric=m, n_nulls=len(nulls),
                             mean_z_planted=float(a.loc[nulls, zc].mean()),
                             mean_z_twin=float(b.loc[nulls, zc].mean()),
                             delta_mean_z=float((a.loc[nulls, zc] - b.loc[nulls, zc]).mean()),
                             null_std_ratio=float(a.loc[nulls, nc].mean()
                                                  / b.loc[nulls, nc].mean())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rotation-dir", default=None,
                    help="output dir of rotate.py, for the n-dependence table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dirs = sorted(d for d in glob.glob(a.dataset_glob)
                  if os.path.isdir(d) and not d.rstrip("/").endswith("_pi0"))
    df, metas = load(dirs)
    metrics = metrics_in(df)
    # len(dirs) counts directories; some may exist but not yet hold results while a set is
    # still running, so report what was actually LOADED or the counts look inconsistent.
    log(f"{len(metas)} datasets loaded ({len(dirs)} dirs matched), "
        f"{len(df):,} perturbation rows, metrics {metrics}")

    # Every screen must be a distinct (design, seed) combination. Seeds repeat ACROSS design
    # levels by design (seed 0 exists at every sparsity), so the unique key is (design, seed),
    # not the seed alone.
    axis_cols = [c for c in ("n_affected_genes", "lambdas", "crossing", "target_library_loss")
                 if c in metas.columns]
    key = metas[axis_cols + ["master_seed"]] if axis_cols else metas[["master_seed"]]

    # Completeness, not just uniqueness: every individual screen can be valid while the
    # COLLECTION is wrong, for example when two design levels write to the same paths and one
    # level silently replaces the other. Only counting the design axis can catch that.
    if axis_cols:
        levels = metas[axis_cols].astype(str).agg("|".join, axis=1)
        per_level = levels.value_counts()
        if len(per_level) > 1 and per_level.nunique() > 1:
            log("WARNING: unbalanced design -- datasets per design level: "
                + ", ".join(f"{k}={v}" for k, v in per_level.items()))
            log("         (a collapsed level usually means an output path that does not "
                "encode the dataset axis)")
    if key.duplicated().any():
        dup = key[key.duplicated(keep=False)].to_dict("records")[:5]
        raise SystemExit(f"duplicate (design, seed) combinations: {dup}")
    # The direct test that the simulated DATA varies between screens: s0 is a data-dependent
    # scalar, so every screen must have its own s0.
    if len(metas) > 1 and metas.s0.nunique() < len(metas):
        raise SystemExit("identical s0 across datasets -- the simulated data is not varying")
    log(f"seed guard ok: {len(key.drop_duplicates())} distinct (design, seed) combinations, "
        f"{metas.s0.nunique()} distinct s0")

    cal = calibration(df, metrics)
    pw = power(df, metrics)
    lk = leakage(dirs, metrics)
    cal.to_csv(f"{a.out}/calibration.tsv", sep="\t", index=False)
    pw.to_csv(f"{a.out}/power_cells.tsv", sep="\t", index=False)
    if not lk.empty:
        lk.to_csv(f"{a.out}/leakage.tsv", sep="\t", index=False)
    metas.to_csv(f"{a.out}/datasets.tsv", sep="\t", index=False)

    log("")
    log("realised FDR at nominal q < 0.05 (pooled, 95% bootstrap over datasets):")
    for r in cal[cal.q_level == 0.05].itertuples():
        log(f"  m={r.top_n:>4}: {r.realised_fdr:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]  "
            f"calls={r.total_calls:>5} false={r.total_false:>4}  "
            f"P(any false)={r.p_any_false:.2f}")

    log("")
    log("power at q < 0.05, weakest planted cell per top-N "
        "(smallest lambda, smallest n):")
    weak = pw[(pw.q_level == 0.05)
              & (pw.lambda_log2fc == pw.lambda_log2fc.min())
              & (pw.n_cells == pw.n_cells.min())]
    for r in weak.sort_values("top_n").itertuples():
        log(f"  m={r.top_n:>4} S={r.sparsity:>4}: power={r.power:.2f} "
            f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}] ({int(r.n_hits)}/{int(r.n_trials)})")

    if not lk.empty:
        log("")
        log("signal leakage into the permutation null (planted minus matched pi0 twin):")
        for r in lk.groupby("metric").mean(numeric_only=True).reset_index().itertuples():
            log(f"  {r.metric}: mean null z shift {r.delta_mean_z:+.4f}, "
                f"null_std ratio {r.null_std_ratio:.4f}")

    if a.rotation_dir:
        p = os.path.join(a.rotation_dir, "null_calls_by_n.tsv")
        if os.path.exists(p):
            by_n = pd.read_csv(p, sep="\t")
            piv = (by_n[by_n.q_level == 0.05]
                   .pivot(index="n_band", columns="metric", values="rate"))
            log("")
            log("WHERE ERRORS ACCUMULATE -- false calls per null test at q < 0.05:")
            log(piv.to_string(float_format=lambda v: f"{v:.2e}"))
            piv.to_csv(f"{a.out}/null_calls_by_n_wide.tsv", sep="\t")

    with open(f"{a.out}/summary.json", "w") as fh:
        json.dump(dict(n_datasets=len(dirs), metrics=metrics,
                       calibration=cal.to_dict("records")), fh, indent=2)
    log(f"wrote {a.out}")


if __name__ == "__main__":
    main()
