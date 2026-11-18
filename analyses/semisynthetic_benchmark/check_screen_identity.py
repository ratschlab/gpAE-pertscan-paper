"""Gate: a regenerated semi-synthetic screen must equal the stored screen that pertscan and the
50-PC E-test saw.

The E-test needs the screen's matrix on disk, so its screens are regenerated with
``pertscan simulate`` from the cell pool, the design and the seed. This compares the regenerated
screen with the stored one:
1. every design and data field of ``meta.json`` the two share (pool fingerprint, RNG stream hashes,
   K, pi1, ballast factor, library-loss and depth summaries; paths and scoring fields are skipped);
2. the per-perturbation truth (role, planted flag, cells, affected genes, |log2 FC|, penetrance, up
   and down genes and their expression mass).
It exits with status 5 on any difference, so that no E-test runs on a screen that is not the one in
the paper.

Inputs: ``--generated`` (``meta.json``, ``truth_perturbation.tsv`` of the regenerated screen) and
``--stored`` (``meta.json``, ``sam_with_truth.tsv`` of the stored set-A screen).

    python -m analyses.semisynthetic_benchmark.check_screen_identity \\
        --generated regenerated/S200/seed000 --stored screens/set_a/S200/seed000
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

SKIP = {"source_h5ad", "master_df_path", "pertscan_minutes", "tag", "s0_values", "top_n",
        "gene_s0", "n_reps", "min_cells_per_perturbation", "control_in_shuffle",
        "perturbation_column", "partition_column", "control_name"}
TRUTH_COLS = ["perturbation", "role", "is_planted", "n_cells", "n_affected_genes",
              "lambda_log2fc", "penetrance", "marginal_log2fc_up", "n_up", "n_down",
              "sum_mu_up", "sum_mu_down", "mass_imbalance_frac", "mass_imbalance_floor_frac",
              "n_pert_cells"]


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return bool(np.isclose(float(a), float(b), rtol=1e-9, atol=1e-12))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated", required=True)
    ap.add_argument("--stored", required=True)
    a = ap.parse_args()
    g = json.load(open(f"{a.generated}/meta.json"))
    s = json.load(open(f"{a.stored}/meta.json"))
    keys = sorted((set(g) & set(s)) - SKIP)
    bad = [k for k in keys
           if not same(json.loads(json.dumps(g[k], default=str))
                       if not isinstance(g[k], (int, float)) else g[k], s[k])]
    for k in ("pool_fingerprint", "rng_states", "ballast_factor", "K", "pi1"):
        assert k in keys, f"meta field {k} missing from one side"
    print(f"[identity] meta: {len(keys)} shared fields compared, {len(bad)} differ: {bad}",
          flush=True)
    tg = pd.read_csv(f"{a.generated}/truth_perturbation.tsv", sep="\t")
    ts = pd.read_csv(f"{a.stored}/sam_with_truth.tsv", sep="\t")
    cols = [c for c in TRUTH_COLS if c in tg.columns and c in ts.columns]
    m = tg[cols].merge(ts[cols], on="perturbation", how="outer", suffixes=("_g", "_s"),
                       indicator=True)
    nb = int((m._merge != "both").sum())
    diff = []
    for c in cols[1:]:
        x, y = m[c + "_g"], m[c + "_s"]
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            ok = np.isclose(x.astype(float), y.astype(float), rtol=1e-9, atol=1e-12,
                            equal_nan=True)
        else:
            ok = (x.astype(str) == y.astype(str)).values
        if not ok.all():
            diff.append((c, int((~ok).sum())))
    print(f"[identity] truth: {len(m)} perturbations, {nb} unmatched, {len(cols) - 1} columns, "
          f"differing: {diff}", flush=True)
    if bad or nb or diff:
        sys.exit(5)
    print("[identity] PASS: regenerated screen == stored screen", flush=True)


if __name__ == "__main__":
    main()
