"""Source data of Extended Data Fig. 4c: gpAE's lead in energy-distance AUPRC on all cells and on
each pair's top half by perturbation score.

For gpAE-NB and gpAE-CRPS against scVI-NB, NB-VAE and CRPS, on the five datasets:
- all cells: the per-pair z of the five-seed benchmark (as Fig. 4);
- top half: the same latents scored on the top half of each pair's cells by a
  cross-fitted perturbation score (responder_select.py), against null groups that went through the
  same selection.
The lead is the difference of five-seed mean AUPRCs (all pairs pooled), with the two-level
bootstrap of analyses/common/seed_pair_bootstrap.py (B 10,000). Both settings use the same pair and
seed draws, so the all-cells rows equal the benchmark's contrasts and the change of the lead
(top half by perturbation score minus all cells) gets a paired CI. Checks: every responder file
holds exactly the labelled pairs, with the labels and cell counts of the all-cells scores, finite z
and selected cells on every pair.

Inputs (deposit root, listed in inputs.tsv):
scores/<dataset>/five_seed_benchmark/<statistic>.csv.gz, the responder scores
analyses/responding_half/responder_scores/<dataset>/<method>_seed<s>_energy.csv and the label
tables. Output in --out-dir: ed_fig_4c.tsv. About 3 minutes on a laptop CPU.

Example (from the repository root):
    python -m analyses.responding_half.summarise --inputs <deposit root> \
        --out-dir out/responding_half
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common import five_seed_scores as FS
from analyses.common import seed_pair_bootstrap as SPB
from analyses.common.deposit import Inputs
from scoring.benchmark_tables import as_bool, per_seed_auprc, perm_test

HERE = Path(__file__).resolve().parent
STAT = "energy"
GPAE = ["gpAE-NB", "gpAE-CRPS"]
REFS = ["scVI-NB", "NB-VAE", "CRPS"]
METHODS = GPAE + REFS
SEEDS = [1, 2, 3, 4, 42]
KEY = {"gpAE-NB": "gpae_nb", "gpAE-CRPS": "gpae_crps", "NB-VAE": "nb_vae", "CRPS": "crps",
       "scVI-NB": "scvi_nb"}
RESPONDER = "analyses/responding_half/responder_scores/{dataset}/{method}_seed{seed}_{stat}.csv"
CEILING = 0.999


def responder_z(inp, ds, ref, scores, stat=STAT):
    """{method: {seed: z}} on the top half by perturbation score, in the order of ref, checked."""
    key = list(zip(ref.cell_type, ref.perturbation))
    label = (ref["ednd"] if "ednd" in ref.columns else ref["y"]).to_numpy()
    st = scores[(scores.stat == stat) & scores.in_eval]
    Z = {}
    for m in METHODS:
        for s in SEEDS:
            rel = RESPONDER.format(dataset=ds, method=KEY[m], seed=s, stat=stat)
            d = pd.read_csv(inp.path(rel), float_precision="round_trip")
            if d["method"].nunique() != 1:
                raise ValueError(f"{rel}: more than one latent")
            d = d[as_bool(d["in_eval"])].copy()
            d["cell_type"] = d["cell_type"].astype(str)
            d["perturbation"] = d["perturbation"].astype(str)
            d = d.set_index(["cell_type", "perturbation"])
            if d.index.duplicated().any() or set(d.index) != set(key):
                raise ValueError(f"{rel}: pairs differ from the label table")
            d = d.loc[key]
            g = (st[(st.method == m) & (st.seed == s)]
                 .set_index(["cell_type", "perturbation"]).loc[key])
            ok = ((as_bool(d["is_tp"]).astype(int).to_numpy() == label).all()
                  and np.array_equal(d["n_pert_cells"].to_numpy(), g["n_pert_cells"].to_numpy())
                  and np.array_equal(d["n_ctrl_cells"].to_numpy(), g["n_ctrl_cells"].to_numpy())
                  and (d["n_selected"] > 0).all())
            z = d["z"].to_numpy(float)
            if not ok or not np.isfinite(z).all():
                raise ValueError(f"{rel}: labels, cell counts, selected cells or z differ")
            Z.setdefault(m, {})[s] = z
    return Z


def leads(inp, ds, n_boot=SPB.B, stat=STAT):
    """The rows of one dataset: per gpAE variant and reference, all cells, top half by perturbation
    score and the change."""
    ref, Zfull, scores, _ = FS.load(inp, ds)
    Zs = {"all": {stat: {m: Zfull[stat][m] for m in METHODS}},
          "top50": {stat: responder_z(inp, ds, ref, scores, stat)}}
    strata = ref["tier"].to_numpy()          # ND / WEAK / MID / STRONG; Santinha: validated or not
    key = FS.definition(ds)["bootstrap_key"]
    AP, PS = {}, {}
    for setting, Z in Zs.items():
        r_pair = SPB.generators(key)[0]      # fresh: the same pair draws in both settings
        AP[setting] = SPB.pair_replicates(Z, ref, METHODS, ["ALL"], strata, r_pair, n_boot)
        ps = per_seed_auprc(ds, Z, ref, ["ALL"])
        PS[setting] = ps.set_index(["method", "seed"])["auprc"]
    K, nseed = SPB.seed_draws(SPB.generators(key)[1], Zfull, n_boot)
    n_pos, n_neg = int(ref["y"].sum()), int((ref["y"] == 0).sum())
    rows = []
    for a in GPAE:
        for b in REFS:
            rep, mean = {}, {}
            for setting in ("all", "top50"):
                va = np.array([PS[setting].loc[(a, s)] for s in SEEDS])
                vb = np.array([PS[setting].loc[(b, s)] for s in SEEDS])
                delta = perm_test(va, vb)[0]
                rep[setting] = SPB.two_level(AP[setting], K, nseed, stat, "ALL", a, b)
                lo, hi = SPB.ci(rep[setting])
                mean[setting] = (va, vb, delta)
                ceiling = bool(va.mean() >= CEILING and vb.mean() >= CEILING)
                rows.append(dict(dataset=ds, method=a, reference=b, setting=setting,
                                 mean_A=va.mean(), mean_B=vb.mean(), delta=delta, ci_lo=lo,
                                 ci_hi=hi, boot_n_nan=int((~np.isfinite(rep[setting])).sum()),
                                 both_at_ceiling=ceiling,
                                 n_pos=n_pos, n_neg=n_neg, n_boot=n_boot, n_seeds_up=np.nan))
            change = rep["top50"] - rep["all"]
            lo, hi = SPB.ci(change)
            (va0, vb0, d0), (va1, vb1, d1) = mean["all"], mean["top50"]
            rows.append(dict(dataset=ds, method=a, reference=b, setting="change", mean_A=np.nan,
                             mean_B=np.nan, delta=d1 - d0, ci_lo=lo, ci_hi=hi,
                             boot_n_nan=int((~np.isfinite(change)).sum()), both_at_ceiling=False,
                             n_pos=n_pos, n_neg=n_neg, n_boot=n_boot,
                             n_seeds_up=int(((va1 - vb1) > (va0 - vb0)).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=SPB.B,
                    help="bootstrap replicates (paper: 10,000)")
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in FS.DATASETS:
        rows.append(leads(inp, ds, a.n_boot))
        print(f"[{ds}] done", flush=True)
    t = pd.concat(rows, ignore_index=True)
    t["n_seeds_up"] = t["n_seeds_up"].astype("Int64")
    t.to_csv(out / "ed_fig_4c.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
