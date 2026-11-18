"""Source-data tables of the latent benchmark: Fig. 4a, 4b, 4c, Extended Data Fig. 4a, 4b,
Supplementary Fig. 4a, 4b and 6, and Supplementary Tables 4 and 5a-c.

Every method's latent space is scored per perturbation-cell type pair by three permutation-
calibrated statistics (l2 distance, energy distance, silhouette; scoring/). This script reads the
per-pair z of the five datasets (five training seeds per method; PCA one fit; the foundation
models UCE, TranscriptFormer and STATE one inference each) with the label and tier tables, and
computes:
- AUPRC per seed (average precision of z), all pairs and per tier (the tier's positives against
  all negatives), mean and s.d. over seeds, with the printed decimals, bold cells
  (analyses/common/auprc_table_rules.py) and chance level: Fig. 4a, Supplementary Tables 4, 5;
- gpAE-NB - NB-VAE and gpAE-CRPS - CRPS per tier with two-level bootstrap CIs, B 10,000
  (tiers.py): Fig. 4b, Extended Data Fig. 4b;
- precision-recall and ROC curves on grids of 201 recall levels and false-positive rates
  (curves.py): Fig. 4c, Extended Data Fig. 4a, Supplementary Fig. 4a, 4b;
- AUPRC per cell type (Frangieh: per condition): Supplementary Fig. 6;
- the count behind the main-text claim of Fig. 4a: text_numbers.tsv.

Inputs (inputs.tsv): scores/<dataset>/five_seed_benchmark/<statistic>.csv.gz, the foundation
models' per-pair z in analyses/latent_benchmark/foundation_scores/ and the label tables of
labels/tables/. Outputs in --out-dir, each named after its paper item (fig_4a.tsv, ...).

Example (from the repository root):
    python -m analyses.latent_benchmark.summarise --inputs <deposit root> \
        --out-dir out/latent_benchmark
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common import auprc_table_rules as R
from analyses.common import five_seed_scores as FS
from analyses.common import seed_pair_bootstrap as SPB
from analyses.common.deposit import Inputs
from analyses.latent_benchmark import curves, foundation
from analyses.latent_benchmark import tiers as T
from scoring.benchmark_tables import (FIXED_REFS, ROW_ORDER, STATS, SUPPLEMENTARY, ap_sklearn,
                                      per_seed_auprc, scope_mask, summary_table)

HERE = Path(__file__).resolve().parent
SANTINHA_TIERS = "labels/tables/santinha/tiers.csv"
DATASETS = FS.DATASETS
SCOPES = ["ALL", "STRONG", "MID", "WEAK"]

# Fig. 4a: seven trained methods, PCA and STATE; energy distance and silhouette, all pairs
FIG4A_DATASETS = ["shi", "frangieh", "replogle_essential", "replogle_genome_wide"]
FIG4A_STATS = ["energy", "silhouette"]
FIG4A_METHODS = ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "MSE-AE", "scVI-NB", "ContrastiveVI"]
FIG4A_FOUNDATION = ["STATE"]
# Fig. 4b: energy distance; Extended Data Fig. 4b: l2 distance and silhouette
FIG4B_DATASETS = ["replogle_essential", "replogle_genome_wide", "shi", "frangieh"]
FIG4B_STATS = ["energy"]
ED4B_DATASETS = DATASETS
ED4B_STATS = ["l2", "silhouette"]
CEILING = 0.999            # both five-seed means at or above: drawn as a grey diamond
# Fig. 4c: (dataset, statistic, scope) of the three panels, the methods drawn and STATE
FIG4C_PANELS = [("replogle_essential", "energy", "WEAK"),
                ("replogle_genome_wide", "energy", "WEAK"), ("shi", "energy", "MID")]
FIG4C_METHODS = ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "MSE-AE", "scVI-NB"]
FIG4C_FOUNDATION = ["STATE"]
# Extended Data Fig. 4a and Supplementary Fig. 4: all pairs, eight trained methods and PCA, and the
# foundation models
CURVE_METHODS = ROW_ORDER + FIXED_REFS
ED4A_DATASETS = ["shi", "frangieh", "replogle_genome_wide"]
# Supplementary Fig. 6: the two backbone pairs, per cell type or condition
SF6_DATASETS = ["shi", "santinha", "frangieh"]
SF6_BACKBONE = {"NB-VAE": "NB", "gpAE-NB": "NB", "CRPS": "CRPS", "gpAE-CRPS": "CRPS"}
# Supplementary Tables 4 and 5: every trained method, ContrastiveVI+, PCA and the foundation models
TABLE_TRAINED = ROW_ORDER + SUPPLEMENTARY
TABLE_ROWS = TABLE_TRAINED + ["PCA"] + foundation.MODELS
ROW_GROUP = {**{m: "trained, 5 seeds" for m in ROW_ORDER},
             "ContrastiveVI+": "trained, 5 seeds (supplementary row)", "PCA": "PCA, 1 fit",
             **{m: "foundation model, 1 inference" for m in foundation.MODELS}}
# The dagger of Fig. 4a and Supplementary Tables 4 and 5c (auprc_table_rules.DAGGER): gpAE-NB's
# Frangieh silhouette is partly in-sample. Its numbers come from Supplementary Table 7 and are
# written by analyses/heldout_ablation_budget (text_numbers.tsv).
DAGGER = R.DAGGER


# ------------------------------------------------------------------------------------------ data
def load_dataset(inp, ds):
    """Scores, labels, per-seed AUPRC and its summary of one dataset, and the foundation z."""
    ref, Z, _, checks = FS.load(inp, ds)
    if ds == "santinha":
        ref_t = T.santinha_tiers(ref, pd.read_csv(inp.path(SANTINHA_TIERS)))
        scopes = ["ALL"] + T.TIER_ORDER
    else:
        ref_t, scopes = ref, list(FS.definition(ds)["scopes"])
    perseed = per_seed_auprc(ds, Z, ref_t, scopes)
    present = [m for m in ROW_ORDER + FIXED_REFS + SUPPLEMENTARY if m in Z["l2"]]
    summ = summary_table(perseed, present).set_index(["stat", "scope", "method"])
    fm = {}
    if ds in foundation.DATASETS:
        fm = {(m, st): foundation.load_z(inp, ds, m, st, ref_t)
              for m in foundation.MODELS for st in STATS}
    return dict(ref=ref, ref_t=ref_t, Z=Z, perseed=perseed, summ=summ, scopes=scopes, fm=fm,
                checks=checks)


def value(d, stat, scope, method):
    """(mean, s.d., n_seeds, n_pos, n_neg) of a method's AUPRC."""
    r = d["summ"].loc[(stat, scope, method)]
    return float(r["mean"]), float(r["sd"]), int(r["n_seeds"]), int(r["n_pos"]), int(r["n_neg"])


def fm_ap(d, model, stat, scope):
    """AUPRC of a foundation model (one inference); NaN where it was not scored."""
    if (model, stat) not in d["fm"]:
        return np.nan
    msk = scope_mask(d["ref_t"], scope)
    return ap_sklearn(d["ref_t"]["y"].to_numpy()[msk], d["fm"][(model, stat)][msk])


def tier_contrasts(d, ds, n_boot):
    strata = d["ref"]["tier"].to_numpy()       # ND, WEAK, MID, STRONG; Santinha: validated or not
    return T.contrasts(ds, d["Z"], d["ref_t"], d["perseed"], d["scopes"], strata,
                       FS.definition(ds)["bootstrap_key"], B=n_boot)


# ------------------------------------------------------------------------------------------ Fig. 4a
def fig_4a(data):
    cols = [(ds, st) for ds in FIG4A_DATASETS for st in FIG4A_STATS]
    cd = {}
    for ds, st in cols:
        d = data[ds]
        vals = {m: value(d, st, "ALL", m) for m in FIG4A_METHODS + ["PCA"]}
        fnd = {m: fm_ap(d, m, st, "ALL") for m in FIG4A_FOUNDATION}
        allv = {m: v[0] for m, v in vals.items()}
        allv.update({m: v for m, v in fnd.items() if np.isfinite(v)})
        nd = R.decimals(allv.values())
        cd[(ds, st)] = (vals, fnd, nd, R.bold_set(allv, nd))
    rows = []
    for m in FIG4A_METHODS + ["PCA"] + FIG4A_FOUNDATION:
        for ds, st in cols:
            vals, fnd, nd, best = cd[(ds, st)]
            r = dict(dataset=ds, statistic=st, method=m, decimals=nd)
            if m in fnd:
                v = fnd[m]
                ok = bool(np.isfinite(v))
                r.update(kind="foundation", auprc_mean=v, auprc_sd=np.nan,
                         shown_mean=R.shown(v, nd) if ok else "–", shown_sd="",
                         bold=ok and m in best, status="scored" if ok else "not available")
            else:
                mean, sd = vals[m][:2]
                ref_row = m in FIXED_REFS
                r.update(kind="reference" if ref_row else "main", auprc_mean=mean,
                         auprc_sd=np.nan if ref_row else sd, shown_mean=R.shown(mean, nd),
                         shown_sd="" if ref_row else R.shown_sd(sd, nd), bold=m in best,
                         status="scored")
            r["dagger"] = (m, ds, st) in DAGGER
            rows.append(r)
    for ds, st in cols:
        _, _, _, n_pos, n_neg = value(data[ds], st, "ALL", "gpAE-NB")
        ch = R.chance(n_pos, n_neg)
        rows.append(dict(dataset=ds, statistic=st, method="chance", decimals=3, kind="chance",
                         auprc_mean=ch, auprc_sd=np.nan, shown_mean=f"{ch:.3f}", shown_sd="",
                         bold=False, status="", dagger=False))
    cols_out = ["dataset", "statistic", "method", "kind", "auprc_mean", "auprc_sd", "decimals",
                "shown_mean", "shown_sd", "bold", "dagger", "status"]
    return pd.DataFrame(rows)[cols_out]


# ------------------------------------------------------------------------------------------ Fig. 4b
def forest(data, con, datasets, stats):
    """The rows of a tier forest: per dataset, contrast, scope and statistic."""
    rows = []
    for ds in datasets:
        c = con[ds].set_index(["statistic", "scope", "contrast"])
        for a, b in T.BACKBONE:
            for sc in SCOPES:
                for st in stats:
                    r = c.loc[(st, sc, f"{a} - {b}")]
                    ma, mb = value(data[ds], st, sc, a)[0], value(data[ds], st, sc, b)[0]
                    lo, hi = float(r.ci_lo), float(r.ci_hi)
                    rows.append(dict(dataset=ds, statistic=st, scope=sc, contrast=f"{a} - {b}",
                                     mean_A=ma, mean_B=mb, delta=float(r.delta), ci_lo=lo, ci_hi=hi,
                                     ci_state=("above" if lo > 0 else
                                               ("below" if hi < 0 else "covers")),
                                     both_at_ceiling=bool(ma >= CEILING and mb >= CEILING),
                                     boot_se=float(r.boot_se), boot_n_nan=int(r.boot_n_nan),
                                     wins_cross_seed=r.wins_cross_seed, n_boot=int(r.n_boot),
                                     n_pos=int(r.n_pos), n_neg=int(r.n_neg)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ curves
def foundation_curve(y, z, keys, model):
    c = curves.pr_single(y, z, keys, model)
    return c.rename(columns={"precision_step": "precision_step_mean",
                             "precision_interp": "precision_interp_mean",
                             "auprc": "auprc_mean"}).assign(
        precision_step_sd=np.nan, precision_step_min=c.precision_step,
        precision_step_max=c.precision_step, n_seeds=1)


PR_COLS = ["dataset", "statistic", "scope", "method", "kind", "recall", "precision_step_mean",
           "precision_step_sd", "precision_step_min", "precision_step_max", "precision_interp_mean",
           "n_seeds", "auprc_mean", "chance", "n_pos", "n_neg"]


def pr_table(data, panels, methods, models):
    parts = []
    for ds, st, sc in panels:
        d = data[ds]
        y = d["ref_t"]["y"].to_numpy()
        msk = scope_mask(d["ref_t"], sc)
        keys = dict(dataset=ds, statistic=st, scope=sc)
        gm, _, ch = curves.pr_grid(d["Z"][st], y, msk, methods, keys)
        part = [gm.assign(kind="trained")]
        for m in models:
            if (m, st) in d["fm"]:
                part.append(foundation_curve(y[msk], d["fm"][(m, st)][msk], keys, m)
                            .assign(kind="foundation"))
        p = pd.concat(part, ignore_index=True)
        parts.append(p.assign(chance=ch["chance"], n_pos=ch["n_pos"], n_neg=ch["n_neg"]))
    return pd.concat(parts, ignore_index=True)[PR_COLS]


def roc_table(data, datasets):
    parts = []
    for ds in datasets:
        d = data[ds]
        y = d["ref_t"]["y"].to_numpy()
        for st in STATS:
            per_method = [(m, {s: (y, z) for s, z in d["Z"][st][m].items()}) for m in CURVE_METHODS]
            per_method += [(m, {0: (y, d["fm"][(m, st)])}) for m in foundation.MODELS
                           if (m, st) in d["fm"]]
            rg, _ = curves.roc_grid(per_method, dict(dataset=ds, statistic=st))
            rg["kind"] = np.where(rg.method.isin(foundation.MODELS), "foundation", "trained")
            parts.append(rg.assign(n_pos=int(y.sum()), n_neg=int((y == 0).sum())))
    cols = ["dataset", "statistic", "method", "kind", "fpr", "tpr_mean", "tpr_sd", "n_seeds",
            "n_pos", "n_neg"]
    return pd.concat(parts, ignore_index=True)[cols]


# ------------------------------------------------------------------------------------------ SF 6
def partitions(data):
    rows = []
    for ds in SF6_DATASETS:
        d = data[ds]
        y = d["ref"]["y"].to_numpy()
        ct = d["ref"]["cell_type"].astype(str).to_numpy()
        for st in STATS:
            for m, bb in SF6_BACKBONE.items():
                for s, z in sorted(d["Z"][st][m].items()):
                    for p in ["pooled"] + sorted(set(ct)):
                        msk = np.ones(len(y), bool) if p == "pooled" else (ct == p)
                        rows.append(dict(dataset=ds, statistic=st, backbone=bb, method=m, seed=s,
                                         partition=p, auprc=ap_sklearn(y[msk], z[msk]),
                                         n_pos=int(y[msk].sum()), n_neg=int((y[msk] == 0).sum())))
    df = pd.DataFrame(rows)
    return (df.groupby(["dataset", "statistic", "backbone", "method", "partition"])
            .agg(mean=("auprc", "mean"), sd=("auprc", lambda v: v.std(ddof=1)),
                 n_seeds=("auprc", "count"), n_pos=("n_pos", "first"), n_neg=("n_neg", "first"))
            .reset_index())


# ------------------------------------------------------------------------------------------ ST 4, 5
def table_cells(data):
    """Supplementary Tables 4 and 5: one row per dataset x statistic x scope x method."""
    out = []
    for ds in DATASETS:
        d = data[ds]
        for st in STATS:
            for sc in SCOPES:
                for m in TABLE_TRAINED + ["PCA"]:
                    mean, sd, n_seeds, n_pos, n_neg = value(d, st, sc, m)
                    out.append(dict(ds=ds, stat=st, scope=sc, method=m, mean=mean,
                                    sd=np.nan if m == "PCA" else sd, n_seeds=n_seeds, n_pos=n_pos,
                                    n_neg=n_neg))
                for m in foundation.MODELS:
                    if (m, st) in d["fm"]:
                        out.append(dict(ds=ds, stat=st, scope=sc, method=m,
                                        mean=fm_ap(d, m, st, sc), sd=np.nan, n_seeds=1,
                                        n_pos=n_pos, n_neg=n_neg))
    return R.format_cells(pd.DataFrame(out), TABLE_ROWS, DATASETS, ROW_GROUP)


def text_numbers(pooled):
    """Fig. 4a, main text: 'a gpAE variant ranked first, or tied for first, on every metric in every
    dataset' (Supplementary Table 4: the bold cells of the five datasets x three statistics)."""
    n = first = tied = 0
    for _, g in pooled.groupby(["dataset", "statistic"], sort=False):
        bold = g[g.bold].method
        n += 1
        first += bool(bold.isin(["gpAE-NB", "gpAE-CRPS"]).any())
        tied += len(bold) > 1
    item = "Fig. 4a (main text)"
    return pd.DataFrame([
        dict(item=item, quantity="dataset x statistic cells (all pairs)", value=n),
        dict(item=item, quantity="cells in which a gpAE variant is first or tied for first",
             value=first),
        dict(item=item, quantity="cells with a tie for first at the printed decimals", value=tied)])


# ------------------------------------------------------------------------------------------ main
def write(df, out, name):
    df.to_csv(out / name, sep="\t", index=False)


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
    data = {}
    for ds in DATASETS:
        data[ds] = load_dataset(inp, ds)
        print(f"[{ds}] " + "; ".join(data[ds]["checks"]), flush=True)
    con = {}
    for ds in DATASETS:
        con[ds] = tier_contrasts(data[ds], ds, a.n_boot)
        print(f"[{ds}] tier contrasts done", flush=True)

    write(fig_4a(data), out, "fig_4a.tsv")
    write(forest(data, con, FIG4B_DATASETS, FIG4B_STATS), out, "fig_4b.tsv")
    write(pr_table(data, FIG4C_PANELS, FIG4C_METHODS, FIG4C_FOUNDATION), out, "fig_4c.tsv")
    all_pairs = [(ds, st, "ALL") for ds in DATASETS for st in STATS]
    pr_all = pr_table(data, all_pairs, CURVE_METHODS, foundation.MODELS)
    write(pr_all[pr_all.dataset.isin(ED4A_DATASETS)], out, "ed_fig_4a.tsv")
    write(forest(data, con, ED4B_DATASETS, ED4B_STATS), out, "ed_fig_4b.tsv")
    write(pr_all, out, "supp_fig_4a.tsv")
    write(roc_table(data, DATASETS), out, "supp_fig_4b.tsv")
    write(partitions(data), out, "supp_fig_6.tsv")
    cells = table_cells(data)
    pooled = cells[cells.tier == "all"].reset_index(drop=True)
    write(pooled, out, "supp_table_4.tsv")
    for part, st in zip("abc", STATS):
        write(cells[cells.statistic == R.STAT_NAME[st]], out, f"supp_table_5{part}.tsv")
    write(text_numbers(pooled), out, "text_numbers.tsv")


if __name__ == "__main__":
    main()
