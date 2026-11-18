#!/usr/bin/env python3
"""Series P of the simulated screens: screens like series A, with 40% responding cells.

Builds the three screens of the 40% rows of Supplementary Fig. 3a (seeds 0, 1, 2) from the same
pool of control cells as series A and B. The screen-building and preparation code is the series-A
branch of `generate_screens.py` with these changes:
  * the share of responding cells (penetrance) and the per-responder |log2 FC| list (in probe
    order) are parameters (series A: 0.7 and [0.25, 0.5, 1.0, 2.0]); every other argument of the
    simulator is series A's;
  * the screen folder must not exist yet;
  * further checks: G9 (the design, and the pairing with series A of the same seed: same cells,
    planted genes and signs per perturbation, same effect for perturbations 11-20), G10 (series A
    seed 0, generated again in the same run, must equal the stored files) and G11 (checks of the
    prepared file);
  * a --dry mode that builds and checks everything in memory and writes only the small truth,
    meta and check files and a digest of the prepared arrays (no prepared.h5ad).
With --penetrance 0.7 --lambdas 0.25,0.5,1.0,2.0 the screen equals series A (G10 checks this).
The simulator's check A2 is decided by its variant A2d, which removes the sequencing depth of the
sampled responding cells; the raw A2 is reported.

Example:
    python -m analyses.sim_ladders.generate_low_penetrance --pool <control pool .h5ad> \\
        --out-root <screens> --seeds 0 1 2 --ref-root <folder holding ladA_effect_seed<s>/> \\
        --anchor-dir <new folder>

Exit 0 = every screen generated and every check passed; 1 = a check failed (screens already
written stay, flagged in the GATES json); 2 = usage or refusal.
"""
import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

# ------------------------------------------------ series A constants (generate_screens.py)
N_CONTROL, SPARSITY = 3000, 200
MAX_LIB_LOSS, TARGET_LIB_LOSS = 0.40, 0.32
FILLER = 150
GATE = dict(max_spillover=0.10, min_library_retained=0.65)          # as series A
# series A: 5 replicate arms per lambda
LADA_SIZES = [150] * 5
LADA_LAMBDAS = [0.25, 0.5, 1.0, 2.0]
LADA_PENETRANCE = 0.7
# ---------------------------------------------------------------- series P design
DESIGN_PENETRANCE = 0.4
# probe order: arms 11-15 = 1.0, 16-20 = 2.0 as in series A
DESIGN_LAMBDAS = [0.75, 1.5, 1.0, 2.0]
SCREEN_FMT = "ladP_pen{p:03d}_seed{s}"        # p in percent -> ladP_pen040_seed0
# construction checks that decide (A2 is reported, its depth-adjusted variant A2d decides)
DECIDING = ("A1_background_one_tau_group", "A2d_count_ratio_recovery_depth_adjusted",
            "A3_library_balance", "A4_spillover",
            "A5_depletion_budget", "A6_penetrance", "A7_labels_and_sizes")
EXPECT = dict(K=137, n_planted=20, n_cells=23550, n_control=3000, arm=150)
# md5 of the stored series-A seed-0 files (ladA_effect_seed0), checked by G10
ANCHOR_MD5 = {"truth_perturbation.tsv": "5626371ee7b5f2af272d01d75670de34",
              "truth_gene.tsv": "a14c9b216ff66ec40a04770e55b4484d",
              "meta.json": "37c26e8c8df5f31af5808315fc978d73",
              "gate_a.json": "b0c3bdfa696432c8a0220612bc0b9291"}


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def md5_file(p):
    with open(p, "rb") as fh:
        return md5_bytes(fh.read())


def arr_digest(*arrs):
    h = hashlib.md5()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(repr(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _num_equal(a, b, tol):
    """recursive equality; floats within relative tol (tol 0 = exact), everything else exact"""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_num_equal(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_num_equal(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        if np.isnan(a) or np.isnan(b):
            return bool(np.isnan(a) and np.isnan(b))
        return abs(a - b) <= tol * max(abs(a), abs(b))
    return a == b


def files_equal_numeric(f1, f2, tol):
    """TSV: identical header, row count and every string/int cell; float cells within relative tol.
    JSON: same structure, floats within relative tol. Used only with --anchor-tol > 0; by default
    G10 requires byte equality."""
    if f1.endswith(".json"):
        with open(f1) as h1, open(f2) as h2:
            return _num_equal(json.load(h1), json.load(h2), tol)
    a = pd.read_csv(f1, sep="\t", dtype=str, keep_default_na=False)
    b = pd.read_csv(f2, sep="\t", dtype=str, keep_default_na=False)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if (x == y).all():
            continue
        try:
            xf, yf = x.astype(float), y.astype(float)
        except ValueError:
            return False
        if not np.all(np.abs(xf - yf) <= tol * np.maximum(np.abs(xf), np.abs(yf))):
            return False
    return True


# ---------------------------------------------------------------- one screen (the series-A body)
def build_screen(sim, pool, seed, penetrance, lambdas, matched=False):
    """the series-A branch of generate_screens.py with penetrance / lambdas as arguments"""
    probes = sim.cross_probes(log2fc=lambdas, n_affected_genes=[SPARSITY], n_cells=LADA_SIZES)
    screen = sim.simulate(
        pool, probes, master_seed=seed, n_control=N_CONTROL,
        null_probe_sizes=[], filler_sizes=np.array([FILLER]),
        penetrance=penetrance, n_strata=20, min_detection=0.10,
        max_library_loss=MAX_LIB_LOSS, target_library_loss=TARGET_LIB_LOSS,
        matched_null=matched, perturbation_column="sim_pert", control_name="Non_target",
        partition_column="predicted_group", partition_value="sim", verbose=False)
    return screen


def write_small(screen, rep, d, matched):
    """gate_a.json + screen.write (truth_perturbation.tsv, truth_gene.tsv, meta.json), as in
    series A"""
    if not matched:
        with open(f"{d}/gate_a.json", "w") as fh:
            json.dump(rep.checks, fh, indent=2, default=str)
    for _ in screen.write(d, write_h5ad=False):
        pass


def prepare(screen):
    """series A's preparation, minus the write; returns the prepared AnnData + the depth numbers"""
    t = screen.perturbation_truth
    a = screen.adata
    assert sp.issparse(a.X) and np.all(a.X.data == np.floor(a.X.data))
    a.layers["counts"] = a.X.copy()
    import scanpy as sc
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    a.obs["guide"] = a.obs["sim_pert"].astype(str)
    a.obs["sim_pert"] = a.obs["sim_pert"].astype(str)
    a.obs["predicted_group"] = a.obs["predicted_group"].astype(str)
    assert a.X.min() >= 0 and a.X.max() < 15
    arms = a.obs.groupby("sim_pert", observed=True).size()
    assert arms.min() >= 25, f"arm below 25 cells: {arms.min()}"
    role = a.obs.sim_pert.map(t.set_index("perturbation")["role"]).fillna("control")
    lib = np.asarray(a.layers["counts"].sum(axis=1)).ravel()
    med = pd.Series(lib).groupby(role.to_numpy()).median()
    pk = "planted" if "planted" in med.index else "planted_as_null"
    r_pl, r_nu = med[pk] / med["control"], med.get("realistic", np.nan) / med["control"]
    depth_ok = bool(abs(r_pl - 1) < 0.10 and r_pl <= max(r_nu, 1.0) + 0.02)
    return a, dict(planted_over_control=float(r_pl), nulls_over_control=float(r_nu), ok=depth_ok)


def write_labels(t, d):
    """significance_truth/sim_truth.tsv + pair_tiers_{lambda,size}.csv, as series A"""
    sig = f"{d}/significance_truth"
    os.makedirs(sig, exist_ok=True)
    pd.DataFrame({"n_cells": "full_data", "cell_type": "sim", "perturbation": t.perturbation,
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
    return dict(pd.Series(tl).value_counts())


# ------------------------------------------------------------------------------------- extra gates
def g9_design_and_pairing(screen, seed, penetrance, lambdas, ref_truth_gene, ref_truth_pert,
                          ref_obs):
    """G9: design numbers + pairing with series A of the same seed (genes/signs of every arm,
    lambda of arms 11-20, cells)"""
    t, gt, a = screen.perturbation_truth, screen.gene_truth, screen.adata
    out, bad = {}, []
    vc = a.obs["sim_pert"].astype(str).value_counts()
    planted = t.loc[t.is_planted, "perturbation"].tolist()
    out["K"] = int(len(t))
    out["n_planted"] = int(t.is_planted.sum())
    out["n_cells"] = int(a.n_obs)
    out["n_control"] = int(vc.get("Non_target", 0))
    out["arm_sizes"] = sorted({int(vc[p]) for p in t.perturbation})
    for k in ("K", "n_planted", "n_cells", "n_control"):
        if out[k] != EXPECT[k]:
            bad.append(f"{k} {out[k]} != {EXPECT[k]}")
    if out["arm_sizes"] != [EXPECT["arm"]]:
        bad.append(f"arm sizes {out['arm_sizes']} != [150]")
    pen = a.obs["is_penetrant"].to_numpy(bool)
    sp_ = a.obs["sim_pert"].astype(str).to_numpy()
    k_exp = int(round(penetrance * EXPECT["arm"]))
    per = {p: int(pen[sp_ == p].sum()) for p in planted}
    out["penetrant_per_planted_arm"] = sorted(set(per.values()))
    out["penetrant_outside_planted"] = int(pen[~np.isin(sp_, planted)].sum())
    if set(per.values()) != {k_exp}:
        bad.append(f"penetrant cells per planted arm {sorted(set(per.values()))} != {{{k_exp}}}")
    if out["penetrant_outside_planted"]:
        bad.append(f"{out['penetrant_outside_planted']} penetrant cells outside planted arms")
    # lambdas per arm index
    lam_of = t.set_index("perturbation").lambda_log2fc
    want_lam = [lam for lam in lambdas for _ in LADA_SIZES]
    got_lam = [float(lam_of[f"sim_{j:04d}"]) for j in range(1, 21)]
    out["lambda_by_arm"] = got_lam
    if got_lam != [float(x) for x in want_lam]:
        bad.append(f"lambda by arm {got_lam} != design {want_lam}")
    pen_tab = t.loc[t.is_planted, "penetrance"].unique().tolist()
    if pen_tab != [penetrance]:
        bad.append(f"truth penetrance {pen_tab} != [{penetrance}]")
    # pairing with series A of the same seed
    if ref_truth_gene is not None:
        a_sets = gt.groupby("perturbation").apply(lambda g: tuple(sorted(zip(g.gene_index,
                                                                             g.sign))))
        b_sets = ref_truth_gene.groupby("perturbation").apply(
            lambda g: tuple(sorted(zip(g.gene_index, g.sign))))
        diff_genes = [p for p in planted if a_sets.get(p) != b_sets.get(p)]
        out["pairing_genes_signs_identical_arms"] = int(len(planted) - len(diff_genes))
        if diff_genes:
            bad.append(f"genes/signs differ from series A seed {seed} on {diff_genes}")
        rl = ref_truth_pert.set_index("perturbation").lambda_log2fc
        lam_mis = [f"sim_{j:04d}" for j in range(11, 21)
                   if float(rl[f"sim_{j:04d}"]) != float(lam_of[f"sim_{j:04d}"])]
        out["pairing_lambda_arms_11_20_identical"] = 10 - len(lam_mis)
        if lam_mis:
            bad.append(f"lambda differs from series A on {lam_mis}")
    else:
        bad.append("no series-A truth_gene.tsv for the pairing gate")
    if ref_obs is not None:
        mine = a.obs["sim_pert"].astype(str)
        theirs = ref_obs.reindex(mine.index)
        n_missing = int(theirs.isna().sum())
        n_diff = int((theirs.astype(str) != mine).sum())
        out["pairing_cells_same_arm"] = int(len(mine) - n_diff)
        out["pairing_cells_missing_in_ladA"] = n_missing
        if n_missing or n_diff or len(ref_obs) != len(mine):
            bad.append(f"cell->arm assignment differs from series A seed {seed}: {n_diff} cells "
                       f"differ, {n_missing} missing, "
                       f"sizes {len(mine)} vs {len(ref_obs)}")
    else:
        bad.append("no series-A cell->arm table for the pairing gate")
    out["ok"] = not bad
    out["failures"] = bad
    return out


def a2_variants(screen, min_mu=0.1, slope_range=(0.97, 1.03), max_intercept=0.02):
    """The A2 check, decided by its depth-adjusted statistic.

    raw (validate.py's A2, recomputed): per planted arm and sign group, log2(sum of mean penetrant
      counts / sum of mean background counts) over the arm's affected genes with background
      mean >= min_mu, regressed on the signed target lambda; pass iff the slope is in slope_range
      and |intercept| <= max(max_intercept, 2 SE_ols).
    depth-adjusted (decides): the same per-point value minus the arm's own penetrant-vs-background
      log2 ratio on the genes the arm does not affect (background mean >= min_mu). Those genes
      carry the same tau in the arm's penetrant row and in the background row (build_tau: another
      arm's effect multiplies every row alike), so their ratio is the sequencing depth of the
      sampled responder cells, which normalize_total removes before any method sees the data.
      Same tolerance rule as raw.
    clustered: the raw statistic with an arm-clustered sandwich SE (reported only).
    design: every planted (arm, gene) has expected_count_ratio == 2^(signed lambda) to 1e-9 in
      log2 (noise-free)."""
    adata, pt, gt = screen.adata, screen.perturbation_truth, screen.gene_truth
    X = adata.X.tocsr()
    pert = adata.obs["sim_pert"].astype(str).values
    pen = adata.obs["is_penetrant"].values
    bg = ~pen
    mu_bg = np.asarray(X[bg].mean(axis=0)).ravel()
    expressed = np.flatnonzero(mu_bg >= min_mu)
    obs_l, adj_l, tgt_l, cl, dep = [], [], [], [], []
    for j, name in enumerate(pt.loc[pt.is_planted, "perturbation"].tolist()):
        m_pen = (pert == name) & pen
        g = gt.loc[gt.perturbation == name]
        gi = g.gene_index.values
        lam = g.lambda_log2fc.values
        mu_pen = np.asarray(X[m_pen].mean(axis=0)).ravel()
        U = np.setdiff1d(expressed, gi)
        d_j = float(np.log2(mu_pen[U].sum() / mu_bg[U].sum()))
        dep.append(d_j)
        for sgn in (1, -1):
            sel = gi[(np.sign(lam) == sgn) & (mu_bg[gi] >= min_mu)]
            if sel.size < 5 or mu_bg[sel].sum() <= 0 or mu_pen[sel].sum() <= 0:
                continue
            v = np.log2(mu_pen[sel].sum() / mu_bg[sel].sum())
            obs_l.append(v)
            adj_l.append(v - d_j)
            tgt_l.append(sgn * abs(lam).max())
            cl.append(j)
    x, cl = np.asarray(tgt_l), np.asarray(cl)

    def fit(y):
        slope, intercept = np.polyfit(x, y, 1)
        _, cov = np.polyfit(x, y, 1, cov=True)
        se = float(np.sqrt(cov[1, 1]))
        tol = float(max(max_intercept, 2.0 * se))
        ok = bool(slope_range[0] <= slope <= slope_range[1] and abs(intercept) <= tol)
        return dict(ok=ok, slope=float(slope), intercept=float(intercept), se_intercept=se,
                    intercept_tolerance=tol)

    raw, adj = fit(np.asarray(obs_l)), fit(np.asarray(adj_l))
    y = np.asarray(obs_l)
    Xd = np.c_[np.ones_like(x), x]
    e = y - Xd @ np.array([raw["intercept"], raw["slope"]])
    bread = np.linalg.inv(Xd.T @ Xd)
    G = np.unique(cl)
    meat = sum(np.outer(Xd[cl == c].T @ e[cl == c], Xd[cl == c].T @ e[cl == c]) for c in G)
    n = len(y)
    V = (len(G) / (len(G) - 1)) * ((n - 1) / (n - 2)) * bread @ meat @ bread
    se_cl = float(np.sqrt(V[0, 0]))
    lr = np.log2(gt["expected_count_ratio"].to_numpy(float))
    design_dev = float(np.max(np.abs(lr - gt["lambda_log2fc"].to_numpy(float))))
    return dict(ok=bool(adj["ok"] and design_dev <= 1e-9), slope=adj["slope"],
                intercept=adj["intercept"],
                se_intercept=adj["se_intercept"], intercept_tolerance=adj["intercept_tolerance"],
                design_ratio_max_abs_log2_dev=design_dev, n_points=int(n), n_arms=int(len(G)),
                arm_depth_log2_mean=float(np.mean(dep)),
                arm_depth_log2_sd=float(np.std(dep, ddof=1)),
                raw=raw, raw_intercept_se_arm_clustered=se_cl,
                corr_raw_offset_vs_arm_depth=float(np.corrcoef(
                    [np.mean([o - t for o, t, c in zip(obs_l, tgt_l, cl) if c == k]) for k in G],
                    [dep[k] for k in G])[0, 1]),
                detail="validate.py A2 statistic minus each arm's responder-vs-background depth "
                "(log2 ratio on the genes it "
                       "does not affect); validate.py's tolerance rule unchanged; + exact "
                       "design-ratio check "
                       "(fixed before generation). raw = validate.py's A2 as computed by "
                       "validate.py's code.")


def g11_prepared(a, t):
    bad = []
    c = a.layers["counts"]
    out = dict(counts_integer=bool(np.all(c.data == np.floor(c.data))), x_max=float(a.X.max()),
               x_min=float(a.X.min()),
               guide_eq_sim_pert=bool((a.obs["guide"].astype(str)
                                       == a.obs["sim_pert"].astype(str)).all()),
               predicted_group=sorted(a.obs["predicted_group"].astype(str).unique().tolist()),
               min_arm=int(a.obs.groupby("sim_pert", observed=True).size().min()))
    if not out["counts_integer"]:
        bad.append("counts layer not integer")
    if not (out["x_min"] >= 0 and out["x_max"] < 15):
        bad.append(f"X range [{out['x_min']}, {out['x_max']}]")
    if not out["guide_eq_sim_pert"]:
        bad.append("guide != sim_pert")
    if out["predicted_group"] != ["sim"]:
        bad.append(f"predicted_group {out['predicted_group']}")
    if out["min_arm"] < 25:
        bad.append(f"min arm {out['min_arm']}")
    out["digest_counts"] = arr_digest(c.indptr, c.indices, c.data)
    out["digest_X"] = arr_digest(a.X.indptr, a.X.indices, a.X.data)
    out["digest_obs"] = md5_bytes(a.obs[["sim_pert", "is_penetrant", "n_umi_before", "n_umi_after"]]
                                  .to_csv().encode())
    out["ok"] = not bad
    out["failures"] = bad
    return out


def descriptives(screen, rep, penetrance):
    """per tier: realised penetrant-vs-background log2 ratio (A2-style, raw counts, aggregated
    before the log), the arm-level ratio over all 150 cells (the diluted marginal effect that a
    Welch test on the whole arm sees) and informative-gene counts"""
    a, t, gt = screen.adata, screen.perturbation_truth, screen.gene_truth
    X = a.X.tocsr()
    sp_ = a.obs["sim_pert"].astype(str).to_numpy()
    pen = a.obs["is_penetrant"].to_numpy(bool)
    bg = ~pen
    mu_bg = np.asarray(X[bg].mean(axis=0)).ravel()
    rows = []
    diag = rep.per_perturbation.set_index("perturbation")
    for r in t.loc[t.is_planted].itertuples():
        g = gt[gt.perturbation == r.perturbation]
        up = g.gene_index[g.sign > 0].to_numpy()
        arm = sp_ == r.perturbation
        mu_arm = np.asarray(X[arm].mean(axis=0)).ravel()
        mu_pen = np.asarray(X[arm & pen].mean(axis=0)).ravel()
        rows.append(dict(perturbation=r.perturbation, lam=float(r.lambda_log2fc),
                         design_marginal=float(r.marginal_log2fc_up),
                         realised_responder_up=float(np.log2(mu_pen[up].sum() / mu_bg[up].sum())),
                         realised_arm_up=float(np.log2(mu_arm[up].sum() / mu_bg[up].sum())),
                         informative_gene_count=int(diag.loc[r.perturbation,
                                                             "informative_gene_count"]),
                         spillover_signed_ratio=float(diag.loc[r.perturbation,
                                                               "spillover_signed_ratio"])))
    d = pd.DataFrame(rows)
    agg = d.groupby("lam").agg(n=("perturbation", "size"), design_marginal=("design_marginal",
                                                                            "mean"),
                               realised_responder_up=("realised_responder_up", "mean"),
                               realised_arm_up=("realised_arm_up", "mean"),
                               informative_gene_count=("informative_gene_count", "median"),
                               max_abs_spillover=("spillover_signed_ratio",
                                                  lambda x: float(np.abs(x).max())))
    return {f"L{k:.2f}": {kk: (float(vv) if not isinstance(vv, (int, np.integer)) else int(vv))
                          for kk, vv in v.items()}
            for k, v in agg.to_dict("index").items()}


# ------------------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-md5", default="757965644b1e161fc26ed338a4851270")
    ap.add_argument("--out-root", required=True,
                    help="dir that receives ladP_pen040_seed<s>/ (must not contain them)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--penetrance", type=float, default=DESIGN_PENETRANCE)
    ap.add_argument("--lambdas", default=",".join(str(x) for x in DESIGN_LAMBDAS))
    ap.add_argument("--ref-root", required=True,
                    help="dir holding ladA_effect_seed<s>/ (truth_gene.tsv, truth_perturbation.tsv"
                                                      " [, prepared.h5ad])")
    ap.add_argument("--ref-obs", choices=("prepared", "regenerate"), default="prepared",
                    help="cell->arm table of series A: read the stored prepared.h5ad obs or "
                    "re-generate series A "
                         "of that seed in memory and check its truth files against the stored "
                         "ones (local)")
    ap.add_argument("--anchor-dir", required=True,
                    help="new folder for the series-A seed-0 re-generation (G10)")
    ap.add_argument("--anchor-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--anchor-tol", type=float, default=0.0,
                    help="0 (default, the pre-registered check G10) = byte equality; > 0 = files "
                    "that differ in bytes "
                         "may still pass if every float agrees to this relative tolerance (LOCAL "
                         "cross-environment check "
                         "only: numpy/BLAS builds differ in the last ulp)")
    ap.add_argument("--dry", action="store_true",
                    help="no prepared.h5ad; small files + digests only")
    ap.add_argument("--pi0", action="store_true",
                    help="ALSO build the matched pi1=0 twin of each screen (not pre-registered "
                                                       "to run)")
    ap.add_argument("--simulate-module", default="pertscan.simulate")
    ap.add_argument("--summary", default=None,
                    help="GATES json path (default <out-root>/GATES_lowpen_<stamp>.json)")
    a = ap.parse_args()
    lambdas = [float(x) for x in a.lambdas.split(",")]
    if len(lambdas) != 4:
        sys.exit("ABORT: 4 lambdas expected (4 tiers x 5 replicates = 20 planted arms, K pinned "
                 "at 137)")
    pcode = int(round(a.penetrance * 100))
    sim = importlib.import_module(a.simulate_module)
    from importlib import import_module
    validate_simulation = import_module(a.simulate_module + ".validate").validate_simulation
    simfiles = os.path.dirname(os.path.abspath(sim.__file__))
    sim_md5 = {f: md5_file(os.path.join(simfiles, f)) for f in sorted(os.listdir(simfiles))
               if f.endswith(".py")}
    log(f"simulate module {a.simulate_module} at {simfiles}: " + ", ".join(f"{k}={v[:8]}" for k,
                                                                           v in sim_md5.items()))
    import anndata as ad
    import numpy, scipy, pandas, scanpy
    env = dict(python=sys.version.split()[0], numpy=numpy.__version__, scipy=scipy.__version__,
               pandas=pandas.__version__,
               anndata=ad.__version__, scanpy=getattr(scanpy, "__version__", "?"))
    log(f"env {env}")
    # refuse-if-exists, up front
    screens = {s: SCREEN_FMT.format(p=pcode, s=s) for s in a.seeds}
    clash = [os.path.join(a.out_root, d) for d in screens.values()
             if os.path.exists(os.path.join(a.out_root, d))]
    if a.pi0:
        clash += [os.path.join(a.out_root, d + "_pi0") for d in screens.values()
                  if os.path.exists(os.path.join(a.out_root, d + "_pi0"))]
    if os.path.exists(a.anchor_dir):
        clash.append(a.anchor_dir)
    if clash:
        log(f"REFUSE: exists: {clash}")
        return 2
    pm = md5_file(a.pool)
    if pm != a.pool_md5:
        log(f"REFUSE: pool md5 {pm} != {a.pool_md5}")
        return 2
    os.makedirs(a.anchor_dir)
    pool = sim.load_control_pool(a.pool, verbose=False)
    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv, env=env,
                   simulate_md5=sim_md5, pool_md5=pm,
                   design=dict(penetrance=a.penetrance, lambdas_probe_order=lambdas, seeds=a.seeds,
                               dry=a.dry),
                   anchor={}, screens={}, ok=None)
    all_ok = True
    # ---------------- G10: anchor (series A, its arguments) + series-A cell->arm tables for G9
    ref_obs = {}
    regen = sorted(set(a.anchor_seeds) | (set(a.seeds) if a.ref_obs == "regenerate" else set()))
    for s in regen:
        t0 = time.time()
        sc_a = build_screen(sim, pool, s, LADA_PENETRANCE, LADA_LAMBDAS)
        rep_a = validate_simulation(sc_a, verbose=False, **GATE)
        dA = os.path.join(a.anchor_dir, f"ladA_effect_seed{s}")
        os.makedirs(dA)
        write_small(sc_a, rep_a, dA, matched=False)
        ref_dir = os.path.join(a.ref_root, f"ladA_effect_seed{s}")
        cmp = {}
        for f in ANCHOR_MD5:
            got = md5_file(os.path.join(dA, f))
            rf = os.path.join(ref_dir, f)
            ref = md5_file(rf) if os.path.exists(rf) else None
            byte_eq = bool(ref is not None and got == ref)
            if s == 0:
                byte_eq = byte_eq and got == ANCHOR_MD5[f] and ref == ANCHOR_MD5[f]
            num_eq = byte_eq or bool(a.anchor_tol > 0 and ref is not None and
                                     files_equal_numeric(os.path.join(dA, f), rf, a.anchor_tol))
            cmp[f] = dict(regenerated=got, stored=ref, bytes_equal=byte_eq,
                          equal=byte_eq if a.anchor_tol == 0 else num_eq,
                          **({"pinned": ANCHOR_MD5[f]} if s == 0 else {}),
                          **({"numeric_equal_reltol": a.anchor_tol} if a.anchor_tol > 0 else {}))
        ok = all(v["equal"] for v in cmp.values())
        summary["anchor"][f"ladA_effect_seed{s}"] = dict(files=cmp, ok=ok,
                                                         gates_a_ok=bool(rep_a.ok),
                                                         A2=rep_a.checks["A2_count_ratio_recovery"],
                                                         A2d=a2_variants(sc_a),
                                                          seconds=round(time.time() - t0, 1))
        log(f"G10 anchor ladA seed {s} "
            f"({'bytes' if a.anchor_tol == 0 else f'bytes or floats to rel {a.anchor_tol:g}'}): "
            f"{'PASS' if ok else 'FAIL'} " + ", ".join(
                f"{f}:{'==' if v['bytes_equal'] else ('~=' if v['equal'] else '!=')}" for f,
                v in cmp.items()))
        all_ok &= ok if s in a.anchor_seeds else True
        if a.ref_obs == "regenerate":
            if not ok:
                log(f"  series-A seed {s} re-generation does not reproduce the stored files -> "
                    f"its cell table is not usable")
            else:
                ref_obs[s] = sc_a.adata.obs["sim_pert"].astype(str).copy()
        del sc_a, rep_a
        gc.collect()
    # ---------------- the low-penetrance screens
    for s in a.seeds:
        t0 = time.time()
        name = screens[s]
        d = os.path.join(a.out_root, name)
        ref_dir = os.path.join(a.ref_root, f"ladA_effect_seed{s}")
        rtg = pd.read_csv(f"{ref_dir}/truth_gene.tsv",
                          sep="\t") if os.path.exists(f"{ref_dir}/truth_gene.tsv") else None
        rtp = pd.read_csv(f"{ref_dir}/truth_perturbation.tsv", sep="\t") \
            if os.path.exists(f"{ref_dir}/truth_perturbation.tsv") else None
        if a.ref_obs == "prepared":
            ro = None
            pf = f"{ref_dir}/prepared.h5ad"
            if os.path.exists(pf):
                b = ad.read_h5ad(pf, backed="r")
                ro = b.obs["sim_pert"].astype(str).copy()
                b.file.close()
                del b
        else:
            ro = ref_obs.get(s)
        res = dict(screen=name, dir=d)
        for twin in ([False, True] if a.pi0 else [False]):
            dd = d + ("_pi0" if twin else "")
            screen = build_screen(sim, pool, s, a.penetrance, lambdas, matched=twin)
            t = screen.perturbation_truth
            log(f"[{os.path.basename(dd)}] K={len(t)} planted={int(t.is_planted.sum())} "
                f"cells={screen.adata.n_obs} "
                f"pi1={t.is_planted.mean():.3f}")
            os.makedirs(dd)
            if not twin:
                rep = validate_simulation(screen, verbose=False, **GATE)
                gates = {k: dict(ok=bool(v.get("ok")), **{kk: vv for kk,
                                                          vv in v.items() if kk != "ok"})
                         for k, v in rep.checks.items()}
                gates["A2d_count_ratio_recovery_depth_adjusted"] = a2_variants(screen)
                for k, v in gates.items():
                    _val = v.get("worst_abs_signed_ratio", v.get("median_library_retained",
                                                                 v.get("min", "")))
                    if k.startswith("A2"):
                        _val = None
                        extra = (f"   [slope {v['slope']:.4f}, intercept {v['intercept']:+.4f}, "
                                 f"tol {v['intercept_tolerance']:.4f}"
                                 + f", SE {v['se_intercept']:.4f}"
                                 + (f"; raw intercept {v['raw']['intercept']:+.4f}, arm depth "
                                    f"{v['arm_depth_log2_mean']:+.4f}, "
                                    f"corr {v['corr_raw_offset_vs_arm_depth']:.2f}" if "raw" in v
                                    else "") + "]")
                    else:
                        extra = f"   [{_val:.4f}]" if isinstance(_val, float) else ""
                    note = "  (reported; decided by A2d)" if k == "A2_count_ratio_recovery" else ""
                    log(f"    {'PASS' if v['ok'] else 'FAIL'}  {k}{extra}{note}")
                desc = descriptives(screen, rep, a.penetrance)
                g9 = g9_design_and_pairing(screen, s, a.penetrance, lambdas, rtg, rtp, ro)
                log(f"    {'PASS' if g9['ok'] else 'FAIL'}  G9 design+pairing "
                    + ("; ".join(g9["failures"]) if g9["failures"] else
                    f"(genes/signs {g9.get('pairing_genes_signs_identical_arms')}/20, lambda 11-20 "
                    f"{g9.get('pairing_lambda_arms_11_20_identical')}/10, cells "
                    f"{g9.get('pairing_cells_same_arm')})"))
            else:
                rep, gates, desc, g9 = None, {}, {}, dict(ok=True, failures=[])
                assert int(screen.adata.obs["is_penetrant"].sum()) == 0, "twin has penetrant cells"
            write_small(screen, rep, dd, matched=twin)
            if not twin:
                with open(f"{dd}/gate_a_lowpen_extra.json", "w") as fh:
                    json.dump(dict(G9=g9, descriptives=desc), fh, indent=2, default=str)
            pa, depth = prepare(screen)
            log(f"    {'PASS' if depth['ok'] else 'FAIL'}  G8 depth: "
                f"planted/control={depth['planted_over_control']:.4f} "
                f"nulls/control={depth['nulls_over_control']:.4f}")
            g11 = g11_prepared(pa, t)
            log(f"    {'PASS' if g11['ok'] else 'FAIL'}  G11 prepared: X [{g11['x_min']:.3f}, "
                f"{g11['x_max']:.3f}] "
                f"digest counts {g11['digest_counts'][:8]} X {g11['digest_X'][:8]} obs "
                f"{g11['digest_obs'][:8]}")
            tiers = write_labels(t, dd)
            files = {}
            if not a.dry:
                pa.write_h5ad(f"{dd}/prepared.h5ad")
            for root, _, fs in os.walk(dd):
                for f in sorted(fs):
                    p = os.path.join(root, f)
                    files[os.path.relpath(p, dd)] = md5_file(p)
            ok = (all(v["ok"] for k, v in gates.items() if k in DECIDING) if gates else True) \
                and g9["ok"] and depth["ok"] and g11["ok"]
            res["twin" if twin else "planted"] = dict(
                dir=dd, ok=ok, gates_A=gates, G8_depth=depth, G9=g9, G11=g11, descriptives=desc,
                tiers={k: int(v) for k, v in tiers.items()}, files_md5=files,
                seconds=round(time.time() - t0, 1))
            all_ok &= ok
            del screen, pa, rep
            gc.collect()
        summary["screens"][name] = res
    summary["ok"] = bool(all_ok)
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    sf = a.summary or os.path.join(a.out_root,
                                   f"GATES_lowpen_{time.strftime('%Y%m%d_%H%M%S')}.json")
    if os.path.exists(sf):
        sf = sf.replace(".json", f"_{os.getpid()}.json")
    with open(sf, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    log(f"summary -> {sf}")
    log("ALL GATES PASS" if all_ok else "GATE FAILURE -- see the summary; nothing may be trained "
        "on these screens")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
