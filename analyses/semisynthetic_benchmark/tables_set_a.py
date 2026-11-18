"""Tables T02, T03, T04 and T09 of the set-A (effect-size) screens, from the outputs of
aggregate.py and rotate.py.

They are reshapes of what ``aggregate.py`` and ``rotate.py`` write, with an ``arm`` column:
``production`` (the control cells in the permutation, pertscan's default and the setting of every
figure) or ``fixedctrl`` (the same screens with the controls held out of the permutation).

Tables (from the aggregate folders):
- T02_calibration_pooled.tsv: realised FDR per m and q (``set_a_<arm>/calibration.tsv``);
- T03_calibration_by_sparsity.tsv: the same per number of DE genes
  (``set_a_<arm>_S<S>/calibration.tsv``);
- T04_power_surface_full.tsv: power per design cell, m and q (``set_a_<arm>/power_cells.tsv``);
- T09_false_calls_by_null_perturbation_size.tsv: false calls by null-perturbation size
  (``set_a_<arm>/null_calls_by_n.tsv``).

``--check-against`` compares the written tables with stored ones (numeric columns, ``np.allclose``).

    python -m analyses.semisynthetic_benchmark.tables_set_a --aggregate-root aggregate \\
        --report-dir tables
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

ARMS = ["production", "fixedctrl"]
SPARSITIES = [10, 50, 200, 1000]
MPAT = re.compile(r"l2_m(\d+)")


def _paths(root, arm, sparsity=None):
    return os.path.join(root, f"set_a_{arm}_S{sparsity}") if sparsity \
        else os.path.join(root, f"set_a_{arm}")


def _read(d, name):
    p = os.path.join(d, name)
    return pd.read_csv(p, sep="\t") if os.path.exists(p) else None


def _top_n(df):
    """top_n is explicit in some aggregates and only implied by `metric` in others."""
    if "top_n" in df.columns:
        return df["top_n"]
    return df["metric"].map(lambda s: int(MPAT.fullmatch(s).group(1)))


CAL_COLS = ["arm", "sparsity", "top_n", "q_level", "realised_fdr", "ci_lo", "ci_hi",
            "total_calls", "total_false", "p_any_false", "mean_V", "max_V",
            "silent_screens", "n_screens"]


def calibration(root, sparsity_split):
    out = []
    for arm in ARMS:
        for S in (SPARSITIES if sparsity_split else [None]):
            d = _read(_paths(root, arm, S), "calibration.tsv")
            if d is None:
                continue
            d = d.copy()
            d["arm"] = arm
            d["sparsity"] = S if S else "pooled"
            d["top_n"] = _top_n(d)
            out.append(d[CAL_COLS])
    return pd.concat(out, ignore_index=True) if out else None


def power_surface(root):
    out = []
    for arm in ARMS:
        d = _read(_paths(root, arm), "power_cells.tsv")
        if d is None:
            continue
        d = d.copy(); d["arm"] = arm; d["top_n"] = _top_n(d)
        out.append(d[["arm", "top_n", "q_level", "sparsity", "lambda_log2fc", "n_cells",
                      "n_trials", "n_hits", "power", "ci_lo", "ci_hi"]])
    return pd.concat(out, ignore_index=True) if out else None


def false_calls(root):
    out = []
    for arm in ARMS:
        d = _read(_paths(root, arm), "null_calls_by_n.tsv")
        if d is None:
            continue
        d = d.copy(); d["arm"] = arm; d["top_n"] = _top_n(d)
        # `lo` is the band's lower edge, used to sort bands numerically rather than as strings
        d["lo"] = d["n_band"].map(lambda s: float(s.strip("[)").split(",")[0]))
        out.append(d[["arm", "top_n", "q_level", "n_band", "lo", "n_perturbations",
                      "n_tests", "n_called", "rate"]])
    return pd.concat(out, ignore_index=True) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate-root", required=True,
                    help="folder holding set_a_<arm>/ and set_a_<arm>_S<S>/ from aggregate.py")
    ap.add_argument("--report-dir", required=True)
    ap.add_argument("--check-against", default=None,
                    help="folder of stored tables to compare with")
    a = ap.parse_args()
    os.makedirs(a.report_dir, exist_ok=True)

    tables = {
        "T02_calibration_pooled.tsv": calibration(a.aggregate_root, False),
        "T03_calibration_by_sparsity.tsv": calibration(a.aggregate_root, True),
        "T04_power_surface_full.tsv": power_surface(a.aggregate_root),
        "T09_false_calls_by_null_perturbation_size.tsv": false_calls(a.aggregate_root),
    }
    missing = [k for k, v in tables.items() if v is None]
    for name, t in tables.items():
        if t is None:
            print(f"  SKIP  {name}: inputs absent under {a.aggregate_root}")
            continue
        # sort so the file is stable across runs regardless of directory iteration order
        keys = [c for c in ("arm", "sparsity", "top_n", "q_level", "lambda_log2fc",
                            "n_cells", "lo") if c in t.columns]
        t = t.sort_values(keys, kind="mergesort").reset_index(drop=True)
        tables[name] = t
        t.to_csv(os.path.join(a.report_dir, name), sep="\t", index=False)
        print(f"  wrote {name}  ({len(t)} rows)")

    if a.check_against:
        bad = 0
        for name, t in tables.items():
            ref_p = os.path.join(a.check_against, name)
            if t is None or not os.path.exists(ref_p):
                print(f"  SKIP  {name}"); continue
            ref = pd.read_csv(ref_p, sep="\t")
            keys = [c for c in ("arm", "sparsity", "top_n", "q_level", "lambda_log2fc",
                                "n_cells", "lo") if c in ref.columns]
            ref = ref.sort_values(keys, kind="mergesort").reset_index(drop=True)
            if list(ref.columns) != list(t.columns) or len(ref) != len(t):
                print(f"  MISMATCH {name}: shape {t.shape} vs {ref.shape}"); bad += 1; continue
            num = t.select_dtypes(include=[np.number]).columns
            same = all(np.allclose(t[c].values, ref[c].values, equal_nan=True) for c in num)
            print(f"  {'MATCH   ' if same else 'MISMATCH'} {name}")
            bad += (not same)
        raise SystemExit(1 if bad else 0)
    if missing:
        raise SystemExit(f"missing inputs for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
