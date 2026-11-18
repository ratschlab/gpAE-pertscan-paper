"""Series A and B of the simulated screens of Fig. 3b,c, for one seed.

Series A varies the effect size (|log2 FC| 0.25, 0.5, 1 or 2 in the responding cells; 150 cells,
five replicates each) and series B the cells per perturbation (25, 50, 100, 200 or 400 at
|log2 FC| 0.5; four replicates each). Each screen has 20 planted perturbations (200 genes, 70%
responding cells), 117 null perturbations of 150 cells and 3,000 controls. pertscan's simulator
(`pertscan.simulate`) builds the screens from a pool of real control cells and checks each with
its construction checks A1-A7, two with changed tolerances: A4 (spillover) 0.10, as the spillover
is a shift shared by every non-responding cell, and A5 (library retained) 0.65, as the 32% library
loss of non-responding cells is part of the design. Each screen is then prepared for training
(counts in `layers['counts']`, X = log1p of counts per 10,000, obs `guide` = the perturbation),
with a check that planted perturbations cannot be told apart by sequencing depth. Tiers: by effect
size (`pair_tiers_lambda.csv`: L0.25 ... L2.00) and by cells (`pair_tiers_size.csv`: n0025 ...
n0400); null perturbations are ND. --twins also builds copies with nothing planted (not used in
the paper).

The screens depend on the numpy version: 1.26.4 and 2.2.6 give the same screens, while later
releases change the binomial draws of the count thinning (pertscan's REPRODUCIBILITY.md).

Outputs, per series, in <out-root>/lad{A_effect,B_size}_seed<seed>/: prepared.h5ad, the
simulator's truth tables (truth_perturbation.tsv, truth_gene.tsv, meta.json), gate_a.json,
significance_truth/sim_truth.tsv, pair_tiers_lambda.csv and pair_tiers_size.csv.

Example:
  python -m analyses.sim_ladders.generate_screens --pool <TH Non_target control pool .h5ad> \\
      --seed 0 --out-root <screens>
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

N_CONTROL, PENETRANCE, SPARSITY = 3000, 0.7, 200
MAX_LIB_LOSS, TARGET_LIB_LOSS = 0.40, 0.32
# one null-perturbation size: the number of perturbations is the same in every screen
FILLER = 150
GATE = dict(max_spillover=0.10, min_library_retained=0.65)
LADDERS = {
    "A_effect": dict(lambdas=[0.25, 0.5, 1.0, 2.0], sizes=[150] * 5),   # 5 replicates per |log2 FC|
    "B_size": dict(lambdas=[0.5], sizes=[25] * 4 + [50] * 4 + [100] * 4 + [200] * 4 + [400] * 4),
}


def generate(pool_path, seed, out_root, twins=False):
    import anndata  # noqa: F401  (h5ad writing)
    import scanpy as sc
    import scipy.sparse as sp
    from pertscan.simulate import cross_probes, load_control_pool, simulate
    from pertscan.simulate.validate import validate_simulation

    pool = load_control_pool(pool_path, verbose=False)
    arms_to_build = (("", False), ("_pi0", True)) if twins else (("", False),)
    for name, spec in LADDERS.items():
        probes = cross_probes(log2fc=spec["lambdas"], n_affected_genes=[SPARSITY],
                              n_cells=spec["sizes"])
        print(f"\n=== series {name} seed {seed}: {len(probes)} planted perturbations", flush=True)
        for arm, matched in arms_to_build:
            d = os.path.join(out_root, f"lad{name}_seed{seed}{arm}")
            if os.path.isfile(f"{d}/prepared.h5ad"):
                print(f"  {d} already prepared, skipping")
                continue
            os.makedirs(d, exist_ok=True)
            screen = simulate(
                pool, probes, master_seed=seed, n_control=N_CONTROL,
                null_probe_sizes=[], filler_sizes=np.array([FILLER]),
                penetrance=PENETRANCE, n_strata=20, min_detection=0.10,
                max_library_loss=MAX_LIB_LOSS, target_library_loss=TARGET_LIB_LOSS,
                matched_null=matched, perturbation_column="sim_pert", control_name="Non_target",
                partition_column="predicted_group", partition_value="sim", verbose=False)
            t = screen.perturbation_truth
            K = len(t)
            npl = int(t.is_planted.sum())
            print(f"  [{name}{arm}] K={K} perturbations, planted={npl}, pi1={npl / K:.3f}, "
                  f"cells={screen.adata.n_obs}", flush=True)
            if not matched:
                rep = validate_simulation(screen, verbose=False, **GATE)
                for k, v in rep.checks.items():
                    _val = v.get("worst_abs_signed_ratio", v.get("median_library_retained", ""))
                    print(f"      {'PASS' if v.get('ok') else 'FAIL'}  {k}"
                          + (f"   [{_val:.4f}]" if isinstance(_val, float) else ""))
                json.dump(rep.checks, open(f"{d}/gate_a.json", "w"), indent=2, default=str)
                if not rep.ok:
                    raise SystemExit(f"construction checks failed: {rep.failed}")
            else:
                assert int(screen.adata.obs["is_penetrant"].sum()) == 0, "twin has responding cells"
                print("      PASS  twin: no responding cells")
            for f in screen.write(d, write_h5ad=False):
                pass
            # ---- prepare for gpAE and scVI
            a = screen.adata
            assert sp.issparse(a.X) and np.all(a.X.data == np.floor(a.X.data))
            a.layers["counts"] = a.X.copy()
            sc.pp.normalize_total(a, target_sum=1e4)
            sc.pp.log1p(a)
            a.obs["guide"] = a.obs["sim_pert"].astype(str)
            a.obs["sim_pert"] = a.obs["sim_pert"].astype(str)
            a.obs["predicted_group"] = a.obs["predicted_group"].astype(str)
            assert a.X.min() >= 0 and a.X.max() < 15
            arms = a.obs.groupby("sim_pert", observed=True).size()
            assert arms.min() >= 25, f"perturbation below 25 cells: {arms.min()}"
            # depth check: planted perturbations must not be separable by sequencing depth
            role = a.obs.sim_pert.map(t.set_index("perturbation")["role"]).fillna("control")
            lib = np.asarray(a.layers["counts"].sum(axis=1)).ravel()
            med = pd.Series(lib).groupby(role.to_numpy()).median()
            pk = "planted" if "planted" in med.index else "planted_as_null"
            r_pl, r_nu = med[pk] / med["control"], med.get("realistic", np.nan) / med["control"]
            print(f"      depth: planted/control={r_pl:.4f}  nulls/control={r_nu:.4f}")
            assert abs(r_pl - 1) < 0.10 and r_pl <= max(r_nu, 1.0) + 0.02, "depth confound"
            a.write_h5ad(f"{d}/prepared.h5ad")
            # ---- ground-truth labels and the two tierings
            sig = f"{d}/significance_truth"
            os.makedirs(sig, exist_ok=True)
            pd.DataFrame({"n_cells": "full_data", "cell_type": "sim",
                          "perturbation": t.perturbation,
                          "qval_l2_sam": np.where(t.is_planted, 0.0, 1.0)}
                         ).to_csv(f"{sig}/sim_truth.tsv", sep="\t", index=False)
            lam = t.lambda_log2fc.fillna(0.0)
            base = dict(ct="sim", pert=t.perturbation, ed=t.is_planted,
                        n_deg=t.n_affected_genes.fillna(0).astype(int), lambda_log2fc=lam,
                        penetrance=t.penetrance, marginal_log2fc_up=t.marginal_log2fc_up)
            tl = np.where(~t.is_planted.to_numpy(), "ND", ["L%.2f" % v for v in lam])
            pd.DataFrame({"pair_key": "sim|" + t.perturbation, **base, "tier": tl}
                         ).to_csv(f"{d}/pair_tiers_lambda.csv", index=False)
            ts = np.where(~t.is_planted.to_numpy(), "ND", ["n%04d" % n for n in t.n_cells])
            pd.DataFrame({"pair_key": "sim|" + t.perturbation, **base, "tier": ts}
                         ).to_csv(f"{d}/pair_tiers_size.csv", index=False)
            print(f"      prepared {a.shape}; tiers by effect "
                  f"size={dict(pd.Series(tl).value_counts())}")
            del a, screen
    print("\ndone")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", required=True,
                    help="the control-cell pool (.h5ad); load_control_pool must report the "
                         "fingerprint 013801e6e9a18c2a")
    ap.add_argument("--seed", type=int, required=True, help="the screen seed (0 to 4 in the paper)")
    ap.add_argument("--out-root", required=True, help="folder that receives the screens")
    ap.add_argument("--twins", action="store_true",
                    help="also build the copies with nothing planted (not used in the paper)")
    a = ap.parse_args(argv)
    generate(a.pool, a.seed, a.out_root, a.twins)


if __name__ == "__main__":
    main()
