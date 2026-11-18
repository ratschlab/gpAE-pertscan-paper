"""Source-data tables of Fig. 3d, 3e, 3f and of the Santinha half of Extended Data Fig. 3a: the
Santinha example of gpAE (one training run per model, seed 42).

Reads only the files listed in inputs.tsv and writes, into --out-dir, the tables of these paper
items plus text_numbers.tsv (the numbers printed in the text and captions).

Models, as coded in the input tables: crps_unw = CRPS, crps_gpae = gpAE-CRPS, nb_unw = NB-VAE,
nb_gpae = gpAE-NB. Pseudo-posteriors: for gpAE-CRPS and gpAE-NB, the output of their own nnNU
classifiers, stored with the latent during training; for CRPS and NB-VAE, which run no classifiers,
the same classifiers re-run on their latent space (random stream 42). Pairs: the 84
perturbation-cell type pairs; 12 are validated by Santinha et al. in arrayed experiments, the other
72 have no effect reported.

Rounding, to match the figures: the latent energy distances and their z-scores to eight
significant digits (Fig. 3e), the per-pair Spearman rho to six (Fig. 3f, left) and the
pseudo-posteriors of the UMAPs to six (Fig. 3d, Extended Data Fig. 3a). The per-cell scores and
pseudo-posteriors of the input tables have eight significant digits.

Example (from the repository root):
    python -m analyses.santinha_example.summarise --inputs <deposit root> --out-dir out
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
DEP = "analyses/santinha_example"
CELL_TABLE = f"{DEP}/santinha_cells_scores_posteriors.tsv.gz"
CELLS = f"{DEP}/cells.tsv.gz"
STORED = f"{DEP}/posteriors_stored.tsv.gz"
RERUN42 = {"crps_unw": f"{DEP}/probe_reruns/crps_unw_stream42/posteriors_rerun.tsv.gz",
           "nb_unw": f"{DEP}/probe_reruns/nb_unw_stream42/posteriors_rerun.tsv.gz"}
UMAP = DEP + "/umap/umap_{model}_joint.tsv.gz"
ENERGY_Z = f"{DEP}/energy_seed42/per_pert_z.csv"
WILCOXON = f"{DEP}/wilcoxon_pair_summary.tsv"
VALIDATED = "labels/tables/santinha/validated_pairs.csv"

MODELS = ["crps_unw", "crps_gpae", "nb_unw", "nb_gpae"]
MODEL_NAME = {"crps_unw": "CRPS", "crps_gpae": "gpAE-CRPS", "nb_unw": "NB-VAE",
              "nb_gpae": "gpAE-NB"}
# pseudo-posterior shown per model: gpAE, its classifiers' own output; unweighted models, the re-run
POSTERIOR_PRIMARY = {"crps_gpae": "probe_stored", "nb_gpae": "probe_stored",
                     "crps_unw": "probe_rerun_rng42", "nb_unw": "probe_rerun_rng42"}
# method names of the four seed-42 latents in the scorer's per-pair table
SCORER_METHOD = {"crps_unw": "s42c_crps_unw54000", "crps_gpae": "s42c_crps_L3c100",
                 "nb_unw": "s42c_nbvae_unw54000", "nb_gpae": "s42c_nbvae_L3c100"}
N_PAIRS, N_VALIDATED, N_CELLS = 84, 12, 38941
CRPS_PAIR, NB_PAIR = ["crps_unw", "crps_gpae"], ["nb_unw", "nb_gpae"]
# Fig. 3f, right: three example pairs in interneurons (drawn), the same for the NB pair (not drawn)
EXAMPLES_MAIN = [("crps_unw", "Interneurons|Ufd1l"), ("crps_unw", "Interneurons|Dgcr8"),
                 ("crps_gpae", "Interneurons|Dgcr8")]
EXAMPLES_NB = [("nb_unw", "Interneurons|Ufd1l"), ("nb_unw", "Interneurons|Dgcr8"),
               ("nb_gpae", "Interneurons|Dgcr8")]
SCORE_CLIP = (0.8, 1.4)        # Extended Data Fig. 3a: colour scale of the perturbation score
VIOLINS, VIOLINS_NB = "fig3f_santinha_rho_violins", "fig3f_santinha_rho_violins_alt_nbpair"


def as_stored(x, digits):
    """Values rounded to `digits` significant digits, as a table written with '%.<n>g' holds."""
    fmt = f"%.{digits}g"
    return np.array([float(fmt % v) for v in np.asarray(x, dtype=float)])


def validated_pairs(inp):
    """The 12 pairs validated in arrayed experiments, as '<cell type>|<perturbation>'."""
    v = pd.read_csv(inp.path(VALIDATED))
    v = v[v.ed.astype(bool)]
    vp = set(v.cell_type + "|" + v.perturbation)
    assert len(vp) == N_VALIDATED, len(vp)
    return vp


# ----------------------------------------------------------------------------- Fig. 3e
def energy_pairs(inp, vp):
    """Per model and pair: the latent energy distance to the cell type's controls (raw) and its
    permutation z-score, rounded to eight significant digits as in the figure."""
    z = pd.read_csv(inp.path(ENERGY_Z))
    out = []
    for m in MODELS:
        g = z[z.method == SCORER_METHOD[m]]
        assert len(g) == N_PAIRS and g.in_eval.all(), (m, len(g))
        pid = g.cell_type + "|" + g.perturbation
        out.append(pd.DataFrame({
            "model": MODEL_NAME[m], "model_code": m, "cell_type": g.cell_type.values,
            "perturbation": g.perturbation.values, "pair_id": pid.values,
            "validated": pid.isin(vp).values, "n_pert_cells": g.n_pert_cells.values,
            "n_ctrl_cells": g.n_ctrl_cells.values, "energy_distance": as_stored(g.T_obs, 8),
            "energy_z": as_stored(g.z, 8)}))
    e = pd.concat(out, ignore_index=True)
    assert (e.groupby("model_code").validated.sum() == N_VALIDATED).all()
    return e


def box_numbers(e, value, models, panel):
    """n, median, quartiles (numpy percentile, linear) and range per model and group."""
    rows = []
    for m in models:
        for g in (True, False):
            v = e[(e.model_code == m) & (e.validated == g)][value]
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            rows.append(dict(panel=panel, model=MODEL_NAME[m], validated=g, n=len(v), median=med,
                             q1=q1, q3=q3, min=v.min(), max=v.max()))
    return pd.DataFrame(rows)


def fig3e(e):
    """The drawn panel (z-scores, CRPS and gpAE-CRPS) and three versions that are not drawn: the raw
    energy distance, and the NB pair (NB-VAE and gpAE-NB), raw and z."""
    return pd.concat([
        box_numbers(e, "energy_distance", CRPS_PAIR, "fig3e_santinha_energy_box_alt_raw"),
        box_numbers(e, "energy_z", CRPS_PAIR, "fig3e_santinha_energy_box"),
        box_numbers(e, "energy_distance", NB_PAIR, "fig3e_santinha_energy_box_alt_nbpair_raw"),
        box_numbers(e, "energy_z", NB_PAIR, "fig3e_santinha_energy_box_alt_nbpair")])


# ----------------------------------------------------------------------------- Fig. 3f
def pair_rho(cells, vp):
    """Per model and pair: Spearman rho between the perturbation score (score_wilcox25) and the
    pseudo-posterior over the pair's guide-labelled cells, rounded to six significant digits as in
    the figure."""
    rows = []
    for m in MODELS:
        col = f"posterior__{m}__{POSTERIOR_PRIMARY[m]}"
        for pid, g in cells.groupby("pair_id"):
            x, y = g["score_wilcox25"].to_numpy(float), g[col].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            const = (np.nanstd(y[ok]) == 0) or (np.nanstd(x[ok]) == 0)
            rho = np.nan if const else spearmanr(x[ok], y[ok]).correlation
            ct, pert = pid.split("|")
            rows.append(dict(model=MODEL_NAME[m], model_code=m, pair_id=pid, cell_type=ct,
                             perturbation=pert, validated=pid in vp, n_cells=int(ok.sum()),
                             spearman_rho=as_stored([rho], 6)[0]))
    r = pd.DataFrame(rows)
    assert (r.groupby("model_code").size() == N_PAIRS).all()
    assert (r.groupby("model_code").validated.sum() == N_VALIDATED).all()
    return r


def violin_numbers(rho, models, panel):
    """Median rho of the validated pairs and of the pairs with no effect reported, per model."""
    out = []
    for m in models:
        x = rho[rho.model_code == m]
        vn = x[~x.validated].spearman_rho.values
        vv = x[x.validated].spearman_rho.values
        out.append(dict(panel=panel, model=MODEL_NAME[m], n_valid=len(vv),
                        median_valid=np.median(vv), n_null=len(vn), median_null=np.median(vn)))
    return out


def pair_cells(cells, model, pair_id):
    """Perturbation score and pseudo-posterior of a pair's guide-labelled cells (finite values)."""
    g = cells[cells.pair_id == pair_id]
    x = g["score_wilcox25"].values.astype(float)
    y = g[f"posterior__{model}__{POSTERIOR_PRIMARY[model]}"].values.astype(float)
    ok = np.isfinite(x) & np.isfinite(y)
    return g.cell_id.values[ok], x[ok], y[ok]


def scatter(cells, rho, examples, panel):
    """Per example pair: rho over its cells (equal to the per-pair table to 1e-6), and the cells."""
    rows, pts = [], []
    for m, pid in examples:
        ids, x, y = pair_cells(cells, m, pid)
        r = spearmanr(x, y).correlation
        ref = rho[(rho.model_code == m) & (rho.pair_id == pid)].spearman_rho.values[0]
        assert abs(r - ref) < 1e-6, (m, pid, r, ref)
        rows.append(dict(panel=panel, model=MODEL_NAME[m], pair=pid, n_cells=len(x), rho=r))
        pts.append(pd.DataFrame({"panel": panel, "model": MODEL_NAME[m], "pair": pid,
                                 "cell_id": ids, "perturbation_score": x,
                                 "pseudo_posterior": y}))
    return rows, pts


# ----------------------------------------------------------------------------- UMAPs
def all_cell_posteriors(inp):
    """{model: pseudo-posterior of every cell, controls included}, rounded to six significant
    digits as in the UMAP panels."""
    st = pd.read_csv(inp.path(STORED), sep="\t")
    post = {}
    for m in MODELS:
        if POSTERIOR_PRIMARY[m] == "probe_stored":
            s = st[st.model == m].set_index("cell_id").posterior
        else:
            s = pd.read_csv(inp.path(RERUN42[m]), sep="\t").set_index("cell_id").posterior_rerun
        assert len(s) == N_CELLS and s.index.is_unique, (m, len(s))
        post[m] = pd.Series(as_stored(s.values, 6), index=s.index)
    return post


def umap_coords(inp, m):
    return pd.read_csv(inp.path(UMAP.format(model=m)), sep="\t").set_index("cell_id")[
        ["umap1", "umap2"]]


def umaps(inp, cells, vp):
    """Fig. 3d (CRPS, gpAE-CRPS) and the Santinha half of Extended Data Fig. 3a (four models): per
    cell, the UMAP coordinates, the pseudo-posterior and, for the cells of the validated pairs, the
    perturbation score; and per model the counts and medians of Extended Data Fig. 3a."""
    post = all_cell_posteriors(inp)
    meta = pd.read_csv(inp.path(CELLS), sep="\t").set_index("cell_id")
    is_ctrl = meta.is_control.astype(str).str.lower() == "true"
    group = pd.Series(np.where(is_ctrl, "control", np.where(meta.pair_id.isin(vp), "validated",
                                                             "no effect reported")), meta.index)
    c = cells.set_index("cell_id")
    score = c.score_wilcox25[c.pair_id.isin(vp)]
    d_rows, a_rows, numbers = [], [], []
    for m in MODELS:
        xy = umap_coords(inp, m)
        p = post[m].reindex(xy.index)
        assert p.notna().all() and len(xy) == N_CELLS, m
        s = score.reindex(xy.index).values
        g = np.isnan(s)
        v = s[~g]
        numbers.append(dict(dataset="Santinha", model=MODEL_NAME[m], n_cells=len(xy),
                            n_shown=len(xy), n_score_coloured=int((~g).sum()),
                            score_median=float(np.median(v)),
                            posterior_median=float(np.median(p.values))))
        a_rows.append(pd.DataFrame({"model": MODEL_NAME[m], "cell_id": xy.index,
                                    "umap1": xy.umap1.values, "umap2": xy.umap2.values,
                                    "perturbation_score": s, "pseudo_posterior": p.values}))
        if m in CRPS_PAIR:
            d_rows.append(pd.DataFrame({"model": MODEL_NAME[m], "cell_id": xy.index,
                                        "cell_type": meta.cell_type.reindex(xy.index).values,
                                        "group": group.reindex(xy.index).values,
                                        "umap1": xy.umap1.values, "umap2": xy.umap2.values,
                                        "pseudo_posterior": p.values}))
    return (pd.concat(d_rows, ignore_index=True), pd.concat(a_rows, ignore_index=True),
            pd.DataFrame(numbers))


# ----------------------------------------------------------------------------- printed numbers
def text_numbers(inp, violins, ed3a):
    rows = []

    def add(item, quantity, value):
        rows.append((item, quantity, value))

    w = pd.read_csv(inp.path(WILCOXON), sep="\t").set_index("pair_id")
    add("Fig. 3f (main text)", "Wilcoxon DEGs of Ufd1l in interneurons (BH q < 0.05, own target "
        "removed); printed as >1,000", int(w.loc["Interneurons|Ufd1l", "n_deg_q05_target_removed"]))
    v = pd.DataFrame(violins).set_index(["panel", "model"])
    for m in CRPS_PAIR:
        r = v.loc[(VIOLINS, MODEL_NAME[m])]
        add("Fig. 3f (main text)", f"median Spearman rho, validated pairs, {MODEL_NAME[m]}; "
            f"printed as {r.median_valid:.2f}", float(r.median_valid))
        add("Fig. 3f (main text)", f"median Spearman rho, pairs with no effect reported, "
            f"{MODEL_NAME[m]}; printed as {r.median_null:.2f}", float(r.median_null))
    r = v.loc[(VIOLINS, "CRPS")]
    add("Fig. 3f (caption)", "validated pairs", int(r.n_valid))
    add("Fig. 3f (caption)", "pairs with no effect reported", int(r.n_null))
    add("Fig. 3d; Extended Data Fig. 3a (caption)", "Santinha cells in each UMAP",
        int(ed3a.n_cells.iloc[0]))
    add("Extended Data Fig. 3a (caption)", "perturbation score colour scale, lower clip (setting)",
        SCORE_CLIP[0])
    add("Extended Data Fig. 3a (caption)", "perturbation score colour scale, upper clip (setting)",
        SCORE_CLIP[1])
    return pd.DataFrame({"item": [r[0] for r in rows], "quantity": [r[1] for r in rows],
                         "value": pd.Series([r[2] for r in rows], dtype=object)})


def write(df, out, name):
    # a fixed gzip timestamp makes the .gz files the same on every run
    gz = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    df.to_csv(out / name, sep="\t", index=False, compression=gz)
    print(f"[santinha_example] {name}: {len(df)} rows")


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
    vp = validated_pairs(inp)
    cells = pd.read_csv(inp.path(CELL_TABLE), sep="\t")

    fig3d, ed3a_cells, ed3a = umaps(inp, cells, vp)
    write(fig3d, out, "fig3d_umap_cells.tsv.gz")

    e = energy_pairs(inp, vp)
    write(e.drop(columns="model_code"), out, "fig3e_pairs.tsv")
    write(fig3e(e), out, "fig3e_box_numbers.tsv")

    rho = pair_rho(cells, vp)
    write(rho.drop(columns="model_code"), out, "fig3f_left_pairs.tsv")
    violins = violin_numbers(rho, CRPS_PAIR, VIOLINS) + violin_numbers(rho, NB_PAIR, VIOLINS_NB)
    write(pd.DataFrame(violins), out, "fig3f_violin_numbers.tsv")
    sc_main, pts_main = scatter(cells, rho, EXAMPLES_MAIN, "fig3f_santinha_example_scatters")
    sc_nb, pts_nb = scatter(cells, rho, EXAMPLES_NB, "fig3f_santinha_example_scatters_alt_nbpair")
    write(pd.concat(pts_main + pts_nb, ignore_index=True), out, "fig3f_right_cells.tsv")
    write(pd.DataFrame(sc_main + sc_nb), out, "fig3f_scatter_numbers.tsv")

    write(ed3a_cells, out, "ed_fig3a_santinha_umap_cells.tsv.gz")
    write(ed3a, out, "ed_fig3a_santinha_numbers.tsv")
    write(text_numbers(inp, violins, ed3a), out, "text_numbers.tsv")


if __name__ == "__main__":
    main()
