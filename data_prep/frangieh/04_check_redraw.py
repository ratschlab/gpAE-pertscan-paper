"""Independent check of the Frangieh own-target redraw (step 03), sharing no code with it.

Reads the source and redrawn files, one full file at a time (about 7 GB each), and checks:
  (a) five high-expression targets (default B2M, CD63, CTSL, HLA-C, CTSD), per condition: the target
      CP10K of the pair's own cells in the source and redrawn files against the condition's
      controls (n, mean, median, q90, fraction zero; Welch and KS p);
  (b) in the IFNg-pathway knockout pairs (JAK1, JAK2, STAT1, IFNGR1, IFNGR2), the B2M / HLA-A /
      HLA-B / HLA-C counts and their significance against the controls are unchanged;
  (c) 3 random unmodified cells, plus one control, one intergenic and one unmeasured-target cell:
      X, counts and obs rows equal to the source (both files, where present);
  (d) the per-cell table of step 03, for every redrawn entry: it covers exactly the cells whose
      label is a measured gene, its counts match the files, the donor is a same-condition control,
      and the value is the floor or ceiling of donor_count * L_cell / L_donor (libraries excluding
      the target);
  (e) redrawn cells (1,000 random): every non-target count unchanged, X == log1p(counts * 1e4 /
      ncounts) within 1 float32 ulp; for all cells ncounts == row sums, UMI_count_authors - ncounts
      unchanged, and the target-gene columns of every non-redrawn cell unchanged;
  (f) the redrawn file of the pairs with at least 76 cells is an ordered subset of the redrawn file
      with all pairs, with identical rows, and its obs equals its source apart from ncounts and
      UMI_count_authors.

Reads, in --dir: frangieh_label_input.h5ad and frangieh_model_input_before_redraw.h5ad (step 02),
frangieh_label_input_redrawn.h5ad, frangieh_model_input.h5ad and frangieh_redraw_cells.tsv.gz
(step 03).

Usage: python data_prep/frangieh/04_check_redraw.py --dir <dir>
"""
import argparse
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

CONTROL, INTG = "control", "ONE_NON-GENE_SITE_"
DOWNSTREAM_KOS = ["JAK1", "JAK2", "STAT1", "IFNGR1", "IFNGR2"]
DOWNSTREAM_GENES = ["B2M", "HLA-A", "HLA-B", "HLA-C"]


def row(M, r):
    s, e = M.indptr[r], M.indptr[r + 1]
    return M.indices[s:e].copy(), M.data[s:e].copy()


def same_row(a, b):
    return a[0].tobytes() == b[0].tobytes() and a[1].tobytes() == b[1].tobytes()


def pv(a, b):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return (float(stats.ttest_ind(a, b, equal_var=False).pvalue),
                float(stats.ks_2samp(a, b).pvalue))


def desc(v, tag):
    return {f"{tag}_mean": v.mean(), f"{tag}_median": np.median(v),
            f"{tag}_q90": np.quantile(v, 0.9), f"{tag}_frac0": (v == 0).mean()}


def libsum(C):
    return np.asarray(C.sum(axis=1, dtype=np.int64)).ravel()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--genes", nargs="+", default=["B2M", "CD63", "CTSL", "HLA-C", "CTSD"])
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--n-imputed-check", type=int, default=1000)
    a = p.parse_args()
    D = Path(a.dir)
    f_src_c, f_src_f = (D / "frangieh_label_input.h5ad",
                        D / "frangieh_model_input_before_redraw.h5ad")
    f_out_c = D / "frangieh_label_input_redrawn.h5ad"
    f_out_f = D / "frangieh_model_input.h5ad"
    cells = pd.read_csv(D / "frangieh_redraw_cells.tsv.gz", sep="\t")
    pd.set_option("display.width", 250)

    # ---------------------------------- source: at most 1,000 controls per condition
    S = ad.read_h5ad(f_src_c)
    names, var = S.obs_names.copy(), S.var_names.copy()
    lab = S.obs["perturbation"].astype(str).to_numpy()
    cond = S.obs["cell_type"].astype(str).to_numpy()
    assert not any("+" in x for x in lab), "multi-target labels present"
    targets = sorted(set(lab) & set(var))
    tcol = {g: i for i, g in enumerate(targets)}
    tidx = var.get_indexer(targets)
    intg = pd.Series(lab).str.startswith(INTG).to_numpy()
    klass = np.where(lab == CONTROL, "control", np.where(intg, "intergenic", np.where(
        np.isin(lab, targets), "imputed", "unmeasured_target")))
    print(f"label input: {len(names)} cells; {len(targets)} measured targets; classes "
          f"{pd.Series(klass).value_counts().to_dict()}")
    rng = np.random.default_rng(a.seed)
    unmod = np.flatnonzero(klass != "imputed")
    pick_u = list(rng.choice(unmod, 3, replace=False))
    for k in ("control", "intergenic", "unmeasured_target"):
        pick_u.append(int(rng.choice(np.flatnonzero(klass == k))))
    imp_rows = np.flatnonzero(klass == "imputed")
    pick_i = np.sort(rng.choice(imp_rows, a.n_imputed_check, replace=False))
    Cs, Xs = S.layers["counts"], S.X
    lib_s = libsum(Cs)
    assert np.array_equal(S.obs["ncounts"].to_numpy(), lib_s.astype(np.float64))
    T_s = Cs[:, tidx].toarray().astype(np.int64)
    dsi = var.get_indexer([g for g in DOWNSTREAM_GENES if g in var])
    DS_s = Cs[:, dsi].toarray().astype(np.int64)
    rows_s = {int(r): (row(Xs, r), row(Cs, r)) for r in [*pick_u, *pick_i]}
    obs_s = S.obs.copy()
    gap_s = (obs_s["UMI_count_authors"] - obs_s["ncounts"]).to_numpy()
    del S, Cs, Xs

    # ---------------------------------- redrawn: at most 1,000 controls per condition
    I = ad.read_h5ad(f_out_c)
    assert I.obs_names.equals(names) and I.var_names.equals(var), "obs/var names or order changed"
    Ci, Xi = I.layers["counts"], I.X
    assert Ci.dtype == np.int32 and Xi.dtype == np.float32
    assert np.array_equal(Ci.indptr, Xi.indptr) and np.array_equal(Ci.indices, Xi.indices)
    lib_i = libsum(Ci)
    assert np.array_equal(I.obs["ncounts"].to_numpy(),
                          lib_i.astype(np.float64)), "ncounts != row sums"
    gap_i = (I.obs["UMI_count_authors"] - I.obs["ncounts"]).to_numpy()
    assert np.array_equal(gap_i, gap_s), "UMI_count_authors - ncounts changed"
    other_cols = [c for c in obs_s.columns if c not in ("ncounts", "UMI_count_authors")]
    assert I.obs[other_cols].equals(obs_s[other_cols]), "obs columns other than the totals changed"
    T_i = Ci[:, tidx].toarray().astype(np.int64)
    DS_i = Ci[:, dsi].toarray().astype(np.int64)
    nonimp = klass != "imputed"
    assert np.array_equal(T_i[nonimp], T_s[nonimp]), "a non-imputed cell's target column changed"
    assert np.array_equal(lib_i[nonimp], lib_s[nonimp]), "a non-imputed cell's library changed"
    rec = I.uns["impute_target_genes"]
    per = rec["per_partition"]  # the common redraw stores per-partition values as aligned arrays
    parts = [str(c) for c in per["partition"]]
    print(f"uns['impute_target_genes']: donor_match={rec['donor_match']} seed={rec['seed']} "
          f"k={rec['k']} n_pcs={rec['n_pcs']}; n_cells_imputed="
          f"{dict(zip(parts, map(int, per['n_cells_imputed'])))}; n_cells_changed="
          f"{dict(zip(parts, map(int, per['n_cells_changed'])))}; "
          f"{len(rec['target_genes'])} target genes")
    assert sorted(map(str, rec["target_genes"])) == targets

    # (c) unmodified cells
    print("\n(c) unmodified cells, label input (X row, counts row, obs row vs source):")
    for r in pick_u:
        ok = (same_row(row(Xi, r), rows_s[r][0]) and same_row(row(Ci, r), rows_s[r][1])
              and I.obs.iloc[r].equals(obs_s.iloc[r]))
        print(f"  {names[r]}  {klass[r]:18s} {lab[r]:24s} {cond[r]:10s} bitwise equal: {ok}")
        assert ok, f"unmodified cell {names[r]} differs"

    # (e) imputed cells: non-target counts unchanged, X recomputed
    worst, n_same, n_ent = 0, 0, 0
    for r in pick_i:
        (xi_i, xi_d), (ci_i, ci_d) = row(Xi, r), row(Ci, r)
        (_, _), (cs_i, cs_d) = rows_s[int(r)]
        g = var.get_loc(lab[r])
        ms, mi = cs_i != g, ci_i != g
        assert np.array_equal(cs_i[ms], ci_i[mi]) and cs_d[ms].tobytes() == ci_d[mi].tobytes(), \
            f"{names[r]}: non-target counts changed"
        assert np.array_equal(xi_i, ci_i)
        rec_x = np.log1p(ci_d.astype(np.float64) * (1e4 / lib_i[r])).astype(np.float32)
        d = np.abs(rec_x.view(np.int32).astype(np.int64) - xi_d.view(np.int32).astype(np.int64))
        worst, n_same, n_ent = (max(worst, int(d.max())), n_same + int((d == 0).sum()),
                                n_ent + len(d))
        assert abs(np.expm1(xi_d.astype(np.float64)).sum() / 1e4 - 1) < 1e-4
    assert worst <= 1, f"X not log1p CP10K of the new counts (max {worst} ulp)"
    print(f"\n(e) {len(pick_i)} random imputed cells: non-target counts bitwise unchanged; X = "
          f"log1p(CP10K) of the new counts, {n_same:,}/{n_ent:,} entries bitwise, max {worst} ulp; "
          f"all {len(names)} cells: ncounts = row sums, UMI_count_authors - ncounts unchanged, "
          f"target columns of the {int(nonimp.sum())} non-imputed cells unchanged")

    # (d) per-cell table of step 03, every imputed entry
    rpos = names.get_indexer(cells["obs_name"])
    assert (rpos >= 0).all() and not pd.Series(rpos).duplicated().any()
    assert np.array_equal(np.sort(rpos), imp_rows), "audit table != the measured-target cells"
    assert (cells["target_gene"].to_numpy() == lab[rpos]).all()
    assert (cells["cell_type"].to_numpy() == cond[rpos]).all()
    col = np.array([tcol[g] for g in cells["target_gene"]])
    dpos = names.get_indexer(cells["donor"])
    assert (dpos >= 0).all() and (lab[dpos] == CONTROL).all() and (cond[dpos]
                                                                   == cond[rpos]).all(), \
        "a donor is not a same-condition control"
    orig, new = cells["orig_count"].to_numpy(), cells["imputed_count"].to_numpy()
    assert np.array_equal(orig, T_s[rpos, col]), "orig_count != source"
    assert np.array_equal(new, T_i[rpos, col]), "imputed_count != output"
    Lc, Ld = lib_s[rpos] - orig, lib_s[dpos] - T_s[dpos, col]
    assert np.array_equal(Lc, cells["L_cell"].to_numpy()) and np.array_equal(Ld,
            cells["L_donor"].to_numpy())
    x = T_s[dpos, col] * (Lc / Ld)  # the script's operation order, so floor() agrees bit for bit
    fl = np.floor(x)
    assert np.all((new == fl) | (new == fl + 1)) and np.all(new[x == fl] == fl[x == fl]), \
        "imputed value is not a rounding of donor * L_cell / L_donor"
    assert np.array_equal(lib_i[rpos], Lc + new), "new library != L_cell + imputed count"
    up, frac = (new - fl).mean(), (x - fl).mean()
    print(f"\n(d) audit table: {len(cells):,} entries = every measured-target cell once; donors "
          f"all same-condition controls ({cells['donor'].nunique()} distinct); counts, libraries "
          f"and rounding verified; mean round-up {up:.4f} vs mean fractional part {frac:.4f}; "
          f"{int((new != orig).sum()):,} entries changed")

    # (a) per-target distributions
    out = []
    for g in a.genes:
        if g not in tcol:
            print(f"(a) {g}: not a measured target, skipped")
            continue
        j = tcol[g]
        for c in ("untreated", "IFNg", "coculture"):
            pr = np.flatnonzero((lab == g) & (cond == c))
            cr = np.flatnonzero((lab == CONTROL) & (cond == c))
            if len(pr) == 0:
                continue
            o = T_s[pr, j] / lib_s[pr] * 1e4
            m = T_i[pr, j] / lib_i[pr] * 1e4
            k = T_s[cr, j] / lib_s[cr] * 1e4
            wo, ko = pv(o, k)
            wi, ki = pv(m, k)
            out.append({"gene": g, "cond": c, "n": len(pr), **desc(o, "orig"), **desc(m, "imp"),
                        **desc(k, "ctrl"), "orig_welch_p": wo, "orig_ks_p": ko,
                        "imp_welch_p": wi, "imp_ks_p": ki})
    tab = pd.DataFrame(out)
    print("\n(a) target CP10K of each pair's own cells: source (orig) vs imputed (imp) vs controls "
          "(ctrl)")
    print(tab[["gene", "cond", "n", "orig_mean", "imp_mean", "ctrl_mean", "orig_median",
               "imp_median", "ctrl_median", "orig_q90", "imp_q90", "ctrl_q90", "orig_frac0",
               "imp_frac0", "ctrl_frac0"]].to_string(index=False,
                                                     float_format=lambda v: f"{v:.3g}"))
    print(tab[["gene", "cond", "orig_welch_p", "orig_ks_p", "imp_welch_p", "imp_ks_p"]].to_string(
        index=False, float_format=lambda v: f"{v:.2g}"))

    # (b) downstream readouts in IFNg-pathway knockouts
    print("\n(b) downstream readouts in IFNg-pathway knockout pairs (counts identical in source "
          "and output; mean CP10K and KS p vs controls in each file):")
    dn = [g for g in DOWNSTREAM_GENES if g in var]
    cr = np.flatnonzero((lab == CONTROL) & (cond == "IFNg"))
    res = []
    for ko in DOWNSTREAM_KOS:
        pr = np.flatnonzero((lab == ko) & (cond == "IFNg"))
        if len(pr) == 0:
            continue
        for t, g in enumerate(dn):
            assert np.array_equal(DS_s[pr, t], DS_i[pr, t]), f"{ko}: {g} counts changed"
            o = DS_s[pr, t] / lib_s[pr] * 1e4
            m = DS_i[pr, t] / lib_i[pr] * 1e4
            k = DS_s[cr, t] / lib_s[cr] * 1e4
            res.append({"ko": ko, "gene": g, "n": len(pr), "orig_mean": o.mean(),
                        "imp_mean": m.mean(), "ctrl_mean": k.mean(),
                        "orig_ks_p": pv(o, k)[1], "imp_ks_p": pv(m, k)[1]})
    print(pd.DataFrame(res).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    keep_rows = {int(r): (row(Xi, r), row(Ci, r)) for r in pick_i[:3]}
    del I, Ci, Xi

    # ---------------------------------- redrawn: the pairs with at least 76 cells
    F = ad.read_h5ad(f_src_f)
    fidx = names.get_indexer(F.obs_names)
    assert (fidx >= 0).all() and np.all(np.diff(fidx) > 0)
    fpos = {int(r): i for i, r in enumerate(fidx)}
    fu = [r for r in pick_u if r in fpos]
    rows_f = {r: (row(F.X, fpos[r]), row(F.layers["counts"], fpos[r])) for r in fu}
    obs_f = F.obs.copy()
    del F
    G = ad.read_h5ad(f_out_f)
    assert G.obs_names.equals(names[fidx]) and G.var_names.equals(var)
    Cg, Xg = G.layers["counts"], G.X
    lib_g = libsum(Cg)
    assert np.array_equal(G.obs["ncounts"].to_numpy(), lib_g.astype(np.float64))
    assert np.array_equal(lib_g, lib_i[fidx]), "model input libraries != redrawn label input rows"
    assert np.array_equal(Cg[:, tidx].toarray().astype(np.int64), T_i[fidx]), \
        "model input target columns != redrawn label input rows"
    oc = [c for c in obs_f.columns if c not in ("ncounts", "UMI_count_authors")]
    assert G.obs[oc].equals(obs_f[oc]), "model input obs changed beyond the totals"
    print("\n(f) model input: ordered subset of the redrawn label input; target columns and "
          f"libraries of all {len(fidx)} cells identical to its rows; obs kept")
    for r in fu:
        ok = (same_row(row(Xg, fpos[r]), rows_f[r][0]) and same_row(row(Cg, fpos[r]), rows_f[r][1])
              and G.obs.iloc[fpos[r]].equals(obs_f.iloc[fpos[r]]))
        print(f"  unmodified {names[r]} ({klass[r]}) vs the model input source bitwise equal: {ok}")
        assert ok
    for r, (xr, cr_) in keep_rows.items():
        if r in fpos:
            ok = same_row(row(Xg, fpos[r]), xr) and same_row(row(Cg, fpos[r]), cr_)
            print(f"  imputed {names[r]} ({lab[r]}, {cond[r]}) vs the redrawn label input row "
                  f"bitwise equal: {ok}")
            assert ok
    print("\nALL SPOT CHECKS PASSED")


if __name__ == "__main__":
    main()
