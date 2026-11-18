"""One semi-synthetic screen: plant effects on real control cells, then run pertscan on it.

The screen is generated in memory with ``pertscan.simulate`` and handed straight to pertscan. It is
a pure function of the cell pool (and its var_names md5), the parameters recorded in ``meta.json``
and the seed, so it can be rebuilt exactly instead of stored. ``--write-h5ad`` writes the matrix
for the E-test, which needs a file on disk.

Every value of m (``--top-n``) is evaluated inside the same pertscan run (pertscan's sequence-valued
``top_n_features``), so the comparison of m is paired: each m sees the same permutation draw.

``--also-pi0`` also runs the matched screen without planted effects: same seed, arms, sizes and
background thinning, but no responding cell. The label structure and so the permutation pool are
the same, so a difference in the null perturbations' z between the two runs measures planted
signal leaking into the permutation null.

Inputs: the cell pool and its size table from ``extract_cell_pool.py``.
Outputs: ``<out-base>/<S..|L..>/seed<nnn>/``: ``sam_with_truth.tsv`` (pertscan's per-perturbation
statistics joined with the ground truth), ``truth_perturbation.tsv``, ``truth_gene.tsv``,
``master_df.parquet`` (every permutation replicate; read by ``rotate.py``) and ``meta.json``.

    python -m analyses.semisynthetic_benchmark.run_screen \\
        --control-h5ad pool/TH_Non_target_counts.h5ad \\
        --empirical-sizes pool/TH_Non_target_counts_real_pert_sizes.tsv \\
        --out-base screens/set_a --seed 9 --n-affected-genes 10 --lambdas 0.25 0.5 1.0 2.0 \\
        --probe-sizes 25 50 100 250 500 --n-control 773 --null-probe-reps 6 --penetrance 0.7 \\
        --top-n 50 100 250 500 1000 --n-reps 1001 --n-jobs 8 --min-cells-per-pert 25 \\
        --max-library-loss 0.40 --target-library-loss 0.32 --quiet
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from pertscan.simulate import (cross_probes, load_control_pool,  # noqa: E402
                               simulate)

from pertscan import run_permutation_test  # noqa: E402
from pertscan.outputs import write_master_df  # noqa: E402

PARTITION = "predicted_group"      # the generator stamps a single level, "sim"
PERT_COL = "sim_pert"
CONTROL = "Non_target"


def log(m):
    print(f"[synthrun] {m}", flush=True)


def run_one(adata, pert_truth, gene_truth, meta, out_dir, a, tag):
    os.makedirs(out_dir, exist_ok=True)
    k_planned = meta["K"]

    t0 = time.time()
    res = run_permutation_test(
        adata,
        partition_column=PARTITION, perturbation_column=PERT_COL,
        control_condition=CONTROL,
        top_n_features=list(a.top_n),
        gene_s0_percentile=(a.gene_s0[0] if len(a.gene_s0) == 1 else list(a.gene_s0)),
        s0_percentile=5,
        n_reps=a.n_reps, n_jobs=a.n_jobs, backend="loky",
        control_in_shuffle=a.control_in_shuffle, signed_selection=False,
        # NOT the default 40: the design probes down to 25 cells and pertscan would drop
        # every one of those arms silently.
        min_cells_per_perturbation=a.min_cells_per_pert,
        min_cells_per_pert_per_ct=a.min_cells_per_pert,
        # raw counts in: pertscan's own io does CP10K + log1p, as in any pertscan run
        already_normalized=False,
        verbose=a.verbose)
    minutes = (time.time() - t0) / 60.0

    # A silently dropped arm changes K, and K sets the resolution of the pooled null and
    # therefore every q-value. Fail loudly rather than analysing a different design.
    k_got = len(res.cell_counts_df)
    if k_got != k_planned:
        missing = sorted(set(pert_truth.perturbation) - set(res.cell_counts_df.perturbation))
        sizes = pert_truth.set_index("perturbation").n_cells
        detail = ", ".join(f"{m}({sizes.get(m, '?')} cells)" for m in missing[:6])
        raise SystemExit(f"{tag}: pertscan kept {k_got} perturbations, design has "
                         f"{k_planned}. Dropped: {detail}. Check --min-cells-per-pert "
                         f"({a.min_cells_per_pert}) against those sizes.")

    # pertscan carries a constant `n_cells` column (the literal "full_data") which would collide
    # with the truth table's ARM SIZE and silently become n_cells_x / n_cells_y. Drop it; the
    # realised count comes from cell_counts_df.
    sam = (res.sam_fdr_df.drop(columns=["n_cells"], errors="ignore")
           .merge(pert_truth, on="perturbation", how="left", validate="1:1"))
    if sam.is_planted.isna().any():
        raise SystemExit(f"{tag}: perturbations in the results are missing from the truth "
                         f"table: {sam.loc[sam.is_planted.isna(), 'perturbation'].tolist()}")
    sam = sam.merge(res.cell_counts_df[["perturbation", "n_pert_cells"]],
                    on="perturbation", how="left")

    sam.to_csv(f"{out_dir}/sam_with_truth.tsv", sep="\t", index=False)
    pert_truth.to_csv(f"{out_dir}/truth_perturbation.tsv", sep="\t", index=False)
    if not gene_truth.empty:
        gene_truth.to_csv(f"{out_dir}/truth_gene.tsv", sep="\t", index=False)
    # pertscan's writer falls back to gzipped TSV where no parquet engine is installed.
    # master_df is what the rotation analysis re-scores, so it must always land.
    master_path = write_master_df(res.master_df, out_dir)

    meta = dict(meta)
    meta.update(top_n=list(a.top_n), gene_s0=list(a.gene_s0), n_reps=a.n_reps,
                min_cells_per_perturbation=a.min_cells_per_pert,
                control_in_shuffle=a.control_in_shuffle,
                s0_values={str(k): float(v) for k, v in res.s0_values.items()},
                pertscan_minutes=round(minutes, 2), tag=tag,
                master_df_path=os.path.basename(master_path),
                source_h5ad=os.path.abspath(a.control_h5ad))
    with open(f"{out_dir}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=2)

    # Do NOT reconstruct the metric names from the CLI args -- pertscan prefixes them with the
    # s0 percentile when gene_s0_percentile is swept (qval_l2_s5_m50_sam) and leaves them bare
    # when it is scalar (qval_l2_m50_sam). Read back whatever it actually emitted.
    qcols = sorted(c for c in sam.columns if c.startswith("qval_l2") and c.endswith("_sam"))
    if not qcols:
        raise SystemExit(f"no qval_l2*_sam columns in the pertscan output; got {list(sam.columns)}")
    for c in qcols:
        called = sam[c] < 0.05
        v = int((called & ~sam.is_planted).sum())
        r = int(called.sum())
        power = float((called & sam.is_planted).mean() * len(sam) /
                      max(int(sam.is_planted.sum()), 1))
        log(f"{tag} {c[len('qval_'):-len('_sam')]:>14}: calls={r:>3}  false={v:>3}  "
            f"realised_FDR={(v / r if r else 0.0):.3f}  power={power:.2f}")
    log(f"{tag}: {minutes:.1f} min, K={k_got}, wrote {out_dir}")
    return sam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control-h5ad", required=True)
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-affected-genes", type=int, nargs="+", default=200,
                    help="affected genes per planted probe. ONE value = set A "
                         "(magnitude x cells crossed within the screen); SEVERAL = "
                         "set B (sparsity x cells crossed), which requires a single "
                         "--lambdas value")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
    ap.add_argument("--probe-sizes", type=int, nargs="+", default=[25, 50, 100, 250, 500])
    ap.add_argument("--n-control", type=int, default=773)
    ap.add_argument("--null-probe-reps", type=int, default=6)
    ap.add_argument("--penetrance", type=float, default=0.7)
    ap.add_argument("--n-strata", type=int, default=20)
    ap.add_argument("--min-detection", type=float, default=0.10)
    ap.add_argument("--max-library-loss", type=float, default=0.25)
    ap.add_argument("--target-library-loss", type=float, default=None,
                    help="thin every screen down to this background library loss, so that "
                         "sequencing depth is a design constant rather than collinear with "
                         "whatever varies between screens: the more genes a planted perturbation "
                         "moves, the more background depth binomial thinning removes. Scaling the "
                         "whole tau matrix cancels in every ratio, so planted effects are "
                         "preserved exactly.")
    ap.add_argument("--empirical-sizes", default=None,
                    help="TSV with an n_cells column (written by extract_cell_pool.py)")
    ap.add_argument("--top-n", type=int, nargs="+", default=[50, 100, 250, 500, 1000])
    ap.add_argument("--n-reps", type=int, default=1001)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--min-cells-per-pert", type=int, default=25)
    ap.add_argument("--gene-s0", type=float, nargs="+", default=[5.0],
                    help="gene_s0_percentile. Several values sweep it inside ONE run, "
                         "crossing with --top-n: the group moments are shared, only the "
                         "score/sort/prefix-curve repeat. A single value collapses to the "
                         "scalar path and keeps the unprefixed l2_m<n> metric names.")
    ap.add_argument("--no-control-in-shuffle", dest="control_in_shuffle",
                    action="store_false",
                    help="hold the control group fixed under permutation. The default "
                         "shuffles it, which re-draws the control every replicate -- so "
                         "an off-centre OBSERVED control draw inflates every "
                         "perturbation together and the null cannot see it.")
    ap.add_argument("--also-pi0", action="store_true",
                    help="additionally run the matched pi1=0 twin")
    ap.add_argument("--pi0-only", action="store_true",
                    help="run ONLY the null twin. With --lambdas 0.0 this is the "
                         "pure-null gate: no thinning anywhere and every arm "
                         "labelled is_planted=False, so ANY call is a false one")
    ap.add_argument("--write-h5ad", action="store_true")
    ap.add_argument("--quiet", dest="verbose", action="store_false")
    a = ap.parse_args()

    if isinstance(a.n_affected_genes, list) and len(a.n_affected_genes) == 1:
        a.n_affected_genes = a.n_affected_genes[0]   # keep the set-A scalar path
    pool = load_control_pool(a.control_h5ad)
    emp = (pd.read_csv(a.empirical_sizes, sep="\t")["n_cells"].values
           if a.empirical_sizes else np.array([174]))
    # The real size distribution reaches down to 15 cells, but pertscan drops anything below
    # --min-cells-per-pert. Sampling realistic nulls from the UNFILTERED distribution silently
    # loses those arms, which changes K and hence every q-value. Draw only from the sizes that
    # would enter the analysis, as the real screen does (it filters at 40).
    n_before = len(emp)
    emp = emp[emp >= a.min_cells_per_pert]
    if len(emp) < n_before:
        log(f"realistic-null size pool: {n_before} -> {len(emp)} "
            f"(dropped sizes < {a.min_cells_per_pert})")
    if len(emp) == 0:
        raise SystemExit(f"no real perturbation reaches --min-cells-per-pert "
                         f"{a.min_cells_per_pert}")

    # cross_probes reproduces the `for lam ... for S ... for n` nesting, which is the order in
    # which the genes/penetrance RNG streams are consumed -- do not reorder it.
    _sparsities = (a.n_affected_genes if isinstance(a.n_affected_genes, list)
                   else [a.n_affected_genes])
    probes = cross_probes(log2fc=a.lambdas, n_affected_genes=_sparsities,
                          n_cells=a.probe_sizes)
    gen_kw = dict(master_seed=a.seed, n_control=a.n_control,
                  null_probe_sizes=[int(n) for n in a.probe_sizes
                                    for _ in range(a.null_probe_reps)],
                  filler_sizes=emp, penetrance=a.penetrance, n_strata=a.n_strata,
                  min_detection=a.min_detection, max_library_loss=a.max_library_loss,
                  target_library_loss=a.target_library_loss,
                  perturbation_column=PERT_COL, control_name=CONTROL,
                  partition_column=PARTITION, partition_value="sim", verbose=a.verbose)

    # The output path must encode the screen-level axis, i.e. whichever of sparsity or
    # magnitude is held constant within a screen. Naming it after the within-screen axis would
    # collide every pair of screens that differ only in the other one.
    if isinstance(a.n_affected_genes, list):          # sparsity crossed within -> lambda names
        assert len(a.lambdas) == 1
        tag = "L" + f"{a.lambdas[0]:g}".replace(".", "p")
    else:                                             # magnitude crossed within -> sparsity names
        tag = f"S{a.n_affected_genes}"
    stem = f"{tag}/seed{a.seed:03d}"
    if a.pi0_only:
        adata, pert_truth, gene_truth, meta = simulate(pool, probes, matched_null=True, **gen_kw)
        run_one(adata, pert_truth, gene_truth, meta, f"{a.out_base}/{stem}", a, stem)
        return

    adata, pert_truth, gene_truth, meta = simulate(pool, probes, matched_null=False, **gen_kw)
    if a.write_h5ad:
        os.makedirs(f"{a.out_base}/{stem}", exist_ok=True)
        adata.write_h5ad(f"{a.out_base}/{stem}/simulated.h5ad")
    run_one(adata, pert_truth, gene_truth, meta, f"{a.out_base}/{stem}", a, stem)

    if a.also_pi0:
        del adata
        adata0, pt0, gt0, meta0 = simulate(pool, probes, matched_null=True, **gen_kw)
        run_one(adata0, pt0, gt0, meta0, f"{a.out_base}/{stem}_pi0", a, f"{stem}_pi0")


if __name__ == "__main__":
    main()
