"""Source data of Supplementary Tables 6, 7, 11a and 11b, and the numbers of the dagger in Fig. 4a,
Extended Data Fig. 4b and Supplementary Tables 4 and 5c.

Seed-42 runs with the benchmark's settings, scored like the benchmark (readout.py):
- Supplementary Table 7: gpAE-NB and gpAE-CRPS (Frangieh also NB-VAE and CRPS) trained on half A
  of a 50/50 split, both halves encoded and scored. AUPRC on the training minus the held-out half,
  all pairs, with the negated CI of the readout's paired bootstrap contrast. Bold: CI excludes 0.
- Supplementary Table 6: gpAE without sampling boosts, without boosts and with the gene weights
  permuted, and with all weights 1 (the step-matched NB-VAE or CRPS), against gpAE with boosts.
  Where the runs without boosts trained on another GPU model, the reference was trained again on
  that GPU (repeat) and the boosts contrast is taken against the repeat.
- Supplementary Table 11a: cell updates of every trained method: steps x batch 512 for the gpAE
  family, epochs x fitted cells for the scVI family (epochs = min(400, round(20,000 / N x 400)),
  fitted cells = ceil(0.9 N); batch 256 for scVI, 128 for contrastiveVI).
- Supplementary Table 11b: scVI-NB at its default epochs, with a budget matched to gpAE-NB's cell
  updates and with early stopping, against gpAE-NB and gpAE-CRPS; AUPRC, epochs and cell updates.
- text_numbers.tsv: the dagger's numbers, Frangieh silhouette AUPRC of gpAE-NB and NB-VAE on the
  training and the held-out half, and gpAE-NB's difference (Extended Data Fig. 4b caption).

Inputs (inputs.tsv): long.csv and contrasts.csv of the two readouts (first four datasets, Replogle
genome-wide). In this folder: training_budgets.tsv (cells, steps) and scvi_budget_runs.tsv (epochs
run and fitted cells of the scVI-NB budget runs, from their training logs).

Example (from the repository root):
    python -m analyses.heldout_ablation_budget.summarise --inputs <deposit root> \\
        --out-dir out/heldout_ablation_budget
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
READOUTS = ["analyses/heldout_ablation_budget/readout/{part}/long.csv",
            "analyses/heldout_ablation_budget/readout/{part}/contrasts.csv"]
PARTS = ["first_datasets", "genome_wide"]
# dataset codes of the readouts
CODE = {"H": "shi", "S": "santinha", "F": "frangieh", "K": "replogle_essential",
        "W": "replogle_genome_wide"}
NAME = {"shi": "Shi", "santinha": "Santinha", "frangieh": "Frangieh",
        "replogle_essential": "Replogle essential", "replogle_genome_wide": "Replogle genome-wide"}
DATASETS = list(NAME)
STATS = ["l2", "energy", "silhouette"]
TIERS = [("pooled", "all"), ("STRONG", "strong"), ("MID", "mid"), ("WEAK", "weak")]
BACKBONE = {"gpAE-NB": "NB-VAE", "gpAE-CRPS": "CRPS"}
GPAE_BATCH, SCVI_BATCH, CVI_BATCH = 512, 256, 128
SCVI_FIT_FRACTION = 0.9
METHODS = [("gpAE-NB", GPAE_BATCH), ("gpAE-CRPS", GPAE_BATCH), ("NB-VAE", GPAE_BATCH),
           ("CRPS", GPAE_BATCH), ("MSE-AE", GPAE_BATCH), ("scVI-NB", SCVI_BATCH),
           ("scVI-ZINB", SCVI_BATCH), ("ContrastiveVI", CVI_BATCH), ("ContrastiveVI+", CVI_BATCH)]
# the cell of the dagger (Fig. 4a, Extended Data Fig. 4b, Supplementary Tables 4, 5c, 9, 10)
DAGGER = ("frangieh", "silhouette", "gpAE-NB", "NB-VAE")


def read_readouts(inp):
    L, C = [], []
    for part in PARTS:
        L.append(pd.read_csv(inp.path(READOUTS[0].format(part=part)), float_precision="round_trip"))
        C.append(pd.read_csv(inp.path(READOUTS[1].format(part=part)), float_precision="round_trip"))
    L, C = pd.concat(L, ignore_index=True), pd.concat(C, ignore_index=True)
    if set(L.dataset) != set(CODE) or set(C.dataset) != set(CODE):
        raise ValueError("the readouts do not hold the five datasets")
    for t in (L, C):
        t["dataset"] = t.dataset.map(CODE)
    return L, C


def auprc(L, ds, stat, row, col="pooled"):
    v = L[(L.dataset == ds) & (L.stat == stat) & (L.row == row) & (L.column == col)]
    if len(v) > 1:
        raise ValueError(f"{ds} {stat} {row} {col}: several rows")
    return (float(v.auprc.iloc[0]), int(v.n_pos.iloc[0]), int(v.n_neg.iloc[0])) if len(v) else \
        (np.nan, np.nan, np.nan)


def contrast(C, ds, stat, name, col="pooled"):
    v = C[(C.dataset == ds) & (C.stat == stat) & (C.contrast == name) & (C["mask"] == col)]
    if len(v) > 1:
        raise ValueError(f"{ds} {stat} {name} {col}: several rows")
    return (float(v.delta.iloc[0]), float(v.lo.iloc[0]), float(v.hi.iloc[0])) if len(v) else \
        (np.nan,) * 3


# ------------------------------------------------------------------------------- Supp Table 7
def heldout_models(ds):
    if ds == "frangieh":            # Frangieh: also the unweighted backbones on the same half
        return ["gpAE-NB", "NB-VAE", "gpAE-CRPS", "CRPS"]
    return ["gpAE-NB", "gpAE-CRPS"]


def supp_table_7(L, C):
    rows = []
    for ds in DATASETS:
        for m in heldout_models(ds):
            for st in STATS:
                tr, n_pos, n_neg = auprc(L, ds, st, f"{m} half A")
                ho = auprc(L, ds, st, f"{m} half B")[0]
                d, lo, hi = contrast(C, ds, st, f"{m}: held-out half B - training half A")
                if abs((ho - tr) - d) > 1e-12:
                    raise ValueError(f"{ds} {m} {st}: contrast != held-out - training")
                rows.append(dict(dataset=NAME[ds], model=m, statistic=st, auprc_training=tr,
                                 auprc_heldout=ho, training_minus_heldout=tr - ho, ci_lo=-hi,
                                 ci_hi=-lo, ci_excludes_0=bool(-hi > 0 or -lo < 0), n_pos=n_pos,
                                 n_neg=n_neg))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- Supp Table 6
def supp_table_6(L, C):
    rows = []
    for ds in ["shi", "frangieh", "replogle_essential", "replogle_genome_wide"]:
        for g, b in BACKBONE.items():
            bb = g.split("-")[1]
            repeat = bool(((L.dataset == ds) & (L.row == f"{g} ref twin")).any())
            gpu = "RTX 3090" if repeat else "H200"
            items = [("with boosts (reference; H200)", "auprc", g, True)]
            if repeat:
                items.append(("with boosts (repeat on RTX 3090)", "auprc", f"{g} ref twin", False))
            items += [(f"without boosts ({gpu})", "auprc", f"{g} B1", True),
                      (f"without boosts, weights permuted ({gpu})", "auprc", f"{g} wtr", True),
                      (f"all weights 1, {b} (H200)", "auprc", b, True),
                      ("without boosts minus weights permuted", "delta",
                       f"{g}: B1 - wtr (which genes are weighted)", False)]
            items.append(("with boosts (repeat) minus without boosts, same GPU", "delta",
                          f"{g}: ref twin (boosts on) - B1 (boosts; same GPU)", False) if repeat
                         else ("with boosts minus without boosts", "delta",
                               f"{g}: gpAE (boosts on) - B1 (boosts)", False))
            for label, kind, key, printed in items:
                for st in STATS:
                    for col, tier in TIERS:
                        r = dict(dataset=NAME[ds], backbone=bb, run=label, statistic=st, tier=tier,
                                 auprc=np.nan, delta=np.nan, ci_lo=np.nan, ci_hi=np.nan,
                                 printed=printed and st == "l2")
                        if kind == "auprc":
                            r["auprc"] = auprc(L, ds, st, key, col)[0]
                        else:
                            r["delta"], r["ci_lo"], r["ci_hi"] = contrast(C, ds, st, key, col)
                        rows.append(r)
    # Replogle essential, gpAE-CRPS run with weights 1 and without boosts: the same as CRPS
    for st in STATS:
        for col, tier in TIERS:
            d, lo, hi = contrast(C, "replogle_essential", st,
                                 "gpAE-CRPS wt1 - CRPS (loop machinery)", col)
            rows.append(dict(dataset=NAME["replogle_essential"], backbone="CRPS",
                             run="gpAE-CRPS with weights 1, without boosts, minus CRPS",
                             statistic=st, tier=tier,
                             auprc=auprc(L, "replogle_essential", st, "gpAE-CRPS wt1", col)[0],
                             delta=d, ci_lo=lo, ci_hi=hi, printed=False))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- Supp Table 11
def scvi_default_epochs(n):
    return min(400, round(20000 / n * 400))


def supp_table_11a(budgets):
    rows = []
    for r in budgets.itertuples(index=False):
        n_fit = math.ceil(SCVI_FIT_FRACTION * r.cells)
        ep = scvi_default_epochs(r.cells)
        for m, bs in METHODS:
            if bs == GPAE_BATCH:
                steps, updates, epochs = r.steps, r.steps * bs, r.steps * bs / r.cells
            else:
                epochs, updates = ep, ep * n_fit
                steps = ep * math.ceil(n_fit / bs)
            rows.append(dict(dataset=NAME[r.dataset], method=m, steps=steps,
                             epochs=round(epochs, 2), cell_updates=updates, batch=bs))
    return pd.DataFrame(rows)


def supp_table_11b(L, C, budgets, scvi_runs):
    rows = []
    bud = budgets.set_index("dataset")
    runs = {(r.dataset, r.variant): (r.epochs_run, r.n_fit) for r in scvi_runs.itertuples()}
    for ds in ["shi", "frangieh", "replogle_essential", "replogle_genome_wide"]:
        n, steps = int(bud.loc[ds, "cells"]), int(bud.loc[ds, "steps"])
        variants = [("auto", "scVI-NB auto", "default epochs"),
                    ("matched", "scVI-NB matched", "budget matched to gpAE-NB"),
                    ("es", "scVI-NB ES", "early stopping"), ("gpae", "gpAE-NB", "gpAE-NB"),
                    ("gpaecrps", "gpAE-CRPS", "gpAE-CRPS")]
        if ds == "shi":            # runs repeated on the GPU model of the budget runs
            variants.insert(1, ("autotwin", "scVI-NB auto twin", "default epochs, repeat"))
            variants.insert(5, ("gpaetwin", "gpAE-NB ref twin", "gpAE-NB, repeat"))
        for var, row, label in variants:
            gpae = var in ("gpae", "gpaetwin", "gpaecrps")
            if gpae:
                epochs, updates, batch = steps * GPAE_BATCH / n, steps * GPAE_BATCH, GPAE_BATCH
            else:
                epochs, n_fit = runs[(ds, "auto" if var == "autotwin" else var)]
                updates, batch = epochs * n_fit, SCVI_BATCH
            on_3090 = ds == "shi" and var in ("autotwin", "matched", "es", "gpaetwin")
            # the contrast with gpAE-NB; on Shi, the runs on the budget runs' GPU model against
            # gpAE-NB's repeat on that GPU model
            if ds == "shi" and var in ("matched", "es"):
                name = f"gpAE-NB ref twin - {row} (same GPU)"
            elif var == "autotwin":
                name = "gpAE-NB ref twin - scVI-NB auto twin (same GPU)"
            else:
                name = f"gpAE-NB - {row}"
            for st in STATS:
                for col, tier in TIERS:
                    d, lo, hi = (np.nan,) * 3 if gpae else contrast(C, ds, st, name, col)
                    rows.append(dict(dataset=NAME[ds], run=label, statistic=st, tier=tier,
                                     epochs=epochs, cell_updates=updates, batch=batch,
                                     gpu="RTX 3090" if on_3090 else "H200",
                                     auprc=auprc(L, ds, st, row, col)[0],
                                     delta_gpae_nb_minus_run=d, ci_lo=lo, ci_hi=hi))
    t = pd.DataFrame(rows)
    t["cell_updates"] = t["cell_updates"].round().astype("Int64")
    return t


# ------------------------------------------------------------------------------- dagger
def text_numbers(st7):
    ds, stat, g, b = DAGGER
    r = st7[(st7.dataset == NAME[ds]) & (st7.statistic == stat)].set_index("model")
    item = "dagger (Fig. 4a, Extended Data Fig. 4b, Supplementary Tables 4, 5c)"
    return pd.DataFrame([
        dict(item=item, quantity=f"Frangieh {stat} AUPRC, {g}, training half",
             value=r.loc[g, "auprc_training"]),
        dict(item=item, quantity=f"Frangieh {stat} AUPRC, {g}, held-out half",
             value=r.loc[g, "auprc_heldout"]),
        dict(item=item, quantity=f"Frangieh {stat} AUPRC, {b}, training half",
             value=r.loc[b, "auprc_training"]),
        dict(item=item, quantity=f"Frangieh {stat} AUPRC, {b}, held-out half",
             value=r.loc[b, "auprc_heldout"]),
        dict(item="Extended Data Fig. 4b (caption)",
             quantity=f"Frangieh {stat} AUPRC of {g}, training minus held-out half",
             value=r.loc[g, "training_minus_heldout"])])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    L, C = read_readouts(inp)
    budgets = pd.read_csv(HERE / "training_budgets.tsv", sep="\t")
    scvi_runs = pd.read_csv(HERE / "scvi_budget_runs.tsv", sep="\t")
    st7 = supp_table_7(L, C)
    st7.to_csv(out / "supp_table_7.tsv", sep="\t", index=False)
    supp_table_6(L, C).to_csv(out / "supp_table_6.tsv", sep="\t", index=False)
    supp_table_11a(budgets).to_csv(out / "supp_table_11a.tsv", sep="\t", index=False)
    supp_table_11b(L, C, budgets, scvi_runs).to_csv(out / "supp_table_11b.tsv", sep="\t",
                                                    index=False)
    text_numbers(st7).to_csv(out / "text_numbers.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
