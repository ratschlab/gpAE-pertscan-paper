#!/usr/bin/env python3
"""The pre-registered element-level calibration gate of the Replogle essential labels.

Implements PREREGISTRATION.md (this folder): the verdict (G1 call rate, G2 sign test, G3 element
replication) is computed here and nowhere else. R1-R7 are pre-declared readouts that do not gate,
and R1b (drift against element structure) and R5b (G3 on the genes whose two elements both knock
their target down by >= 30% in the authors' table) are reported-only diagnostics. Non-targeting
elements tested as perturbations (NTCelem_*) are called "null arms".

Inputs (all read only) and output:
  --stats        stats folder of the pertscan label run (sam_fdr_df.tsv, cell_counts.tsv, master_df)
  --stats-gem    stats folder of the run stratified by gem_group (R2)
  --elem-dir     output folder of element_replication.py build
  --elem-stats   stats folder of the pertscan run on the element-labelled file (R4)
  --h5ad         the label input (obs only)
  --model-input  the model input (obs only): the label universe
  --authors      the authors' per-element table (authors_element_table.tsv)
  --out          output folder (refuses to overwrite): GATE_VERDICT.txt (the verdict, then FAIL
                 diagnostics, then the full readouts), gate_summary.json, null_arms.tsv,
                 two_element_genes.tsv, authors_2x2.tsv
The last stdout line is '[gate] GATE VERDICT: PASS' or '[gate] GATE VERDICT: FAIL (<criteria>)'.

Example:
  python -m labels.replogle_essential_gate.calibration_gate --stats run/stats \\
      --stats-gem run_gem/stats --elem-dir elemrep --elem-stats elemrep_run/stats \\
      --h5ad replogle_essential_label_input.h5ad \\
      --model-input replogle_essential_model_input.h5ad \\
      --authors labels/replogle_essential_gate/authors_element_table.tsv --out gate
"""
import argparse
import hashlib
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
from scipy import stats

CT, CTRL, NULLP = "K562", "control", "NTCelem_"
ALPHA, Q_ED = 0.05, 0.05
G1_P, G2_P, G3_P = 0.05, 0.01, 0.01            # PREREGISTRATION.md, section 4
MIN_G3_GENES, N_PERM, SEED = 20, 10000, 20261003
# R5b: the authors' fold_expr <= 0.7 = >= 30% on-target knockdown (Replogle et al.'s criterion
# of a 'strong perturbation')
EFFECTIVE_FOLD = 0.7
# R1 reference: a synthetic screen with an inflated shared control (frac z>0, median z, rho)
CM_REF = (0.74, 0.68, 0.32)
NONCORE_HALF = 6                               # R7: half of the 12 non-core NTC elements


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def dec(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)


def obs_cols(path, cols):
    with h5py.File(path, "r") as f:
        out = {}
        for c in cols:
            g = f["obs"][c]
            if isinstance(g, h5py.Group):
                cats, codes = dec(g["categories"][:]), g["codes"][:]
                v = (cats[np.clip(codes, 0, None)] if len(cats)
                     else np.full(len(codes), "nan", dtype=object))
                v[codes < 0] = "nan"
            else:
                v = dec(g[:])
            out[c] = v
    return pd.DataFrame(out)


def load_run(d):
    s = pd.read_csv(f"{d}/sam_fdr_df.tsv", sep="\t")
    c = pd.read_csv(f"{d}/cell_counts.tsv", sep="\t")
    m = s.merge(c, on=["cell_type", "perturbation"], how="left")
    if set(m.cell_type.astype(str)) != {CT}:
        sys.exit(f"FATAL: {d}: partitions {sorted(set(m.cell_type.astype(str)))} != ['{CT}']")
    if m.perturbation.duplicated().any() or m.n_pert_cells.isna().any():
        sys.exit(f"FATAL: {d}: duplicated perturbations or missing cell counts")
    return m.set_index("perturbation")


def g1_critical(n):
    return next(k for k in range(n + 2) if stats.binom.sf(k - 1, n, 2 * ALPHA) < G1_P)


def gate_g1_g2(arms):
    """G1 + G2 on the rows of a run's non-targeting elements (z_l2, qval_l2_sam)"""
    n = len(arms)
    k = int((arms.qval_l2_sam < Q_ED).sum())
    kp = int((arms.z_l2 > 0).sum())
    p1 = float(stats.binom.sf(k - 1, n, 2 * ALPHA)) if n else float("nan")
    p2 = float(stats.binom.sf(kp - 1, n, 0.5)) if n else float("nan")
    return {"n": n, "k_called": k, "rate": k / n if n else float("nan"), "p_vs_2x_nominal": p1,
            "k_critical": g1_critical(n) if n else None, "G1": "PASS" if p1 >= G1_P else "FAIL",
            "k_z_pos": kp, "frac_z_pos": kp / n if n else float("nan"), "p_sign": p2,
            "G2": "PASS" if p2 >= G2_P else "FAIL", "median_z": float(arms.z_l2.median()),
            "called": sorted(arms.index[arms.qval_l2_sam < Q_ED].tolist())}


def derangements(n, n_perm, rng):
    out = np.empty((n_perm, n), dtype=np.int64)
    i, ar = 0, np.arange(n)
    while i < n_perm:
        p = rng.permutation(n)
        if not np.any(p == ar):
            out[i] = p
            i += 1
    return out


def gate_g3(elem_dir):
    m = pd.read_csv(f"{elem_dir}/concordance_matched.tsv", sep="\t")
    long = pd.read_csv(f"{elem_dir}/concordance_matrix.tsv", sep="\t")
    genes = list(m.gene)
    n = len(genes)
    res = {"n_genes": n}
    if n < MIN_G3_GENES:
        res.update(G3="NOT EVALUABLE", reason=f"{n} genes < {MIN_G3_GENES}")
        return res, m, None
    R = (long.pivot(index="gene_a", columns="gene_b", values="r")
         .loc[genes, genes].to_numpy(dtype=float))
    if not np.allclose(np.diag(R), m.r_matched.to_numpy(dtype=float), equal_nan=True):
        sys.exit("FATAL: concordance_matrix.tsv diagonal != concordance_matched.tsv")
    T, mu, sd, p = derangement_test(R)
    off = R[~np.eye(n, dtype=bool)]
    res.update(T_matched_mean=T, null_mean=mu, null_sd=sd, p=p,
               G3="PASS" if p < G3_P else "FAIL",
               matched_median=float(np.nanmedian(np.diag(R))),
               mismatched_median=float(np.nanmedian(off)),
               n_nan_matched=int(np.isnan(np.diag(R)).sum()))
    return res, m, R


def derangement_test(R, n_perm=N_PERM, seed=SEED):
    """mean matched r (diagonal) vs uniformly random derangements of the B elements
    -> (T, null mean, null sd, p)"""
    n = R.shape[0]
    T = float(np.nanmean(np.diag(R)))
    P = derangements(n, n_perm, np.random.default_rng(seed))
    Tp = np.nanmean(R[np.arange(n)[None, :], P], axis=1)
    return T, float(np.mean(Tp)), float(np.std(Tp)), float((1 + np.sum(Tp >= T)) / (1 + n_perm))


def effective_g3(matched, R, au):
    """R5b: G3 restricted to the genes whose two elements BOTH have >= 30% on-target knockdown
    (authors' fold_expr <= 0.7; a per-element property applied to matched and mismatched pairs
    alike), + matched r by #effective elements"""
    fold = au["fold_expr"]
    fa = fold.reindex(matched.element_a.values).values
    fb = fold.reindex(matched.element_b.values).values
    n_eff = np.where(np.isnan(fa) | np.isnan(fb), -1,
                     (fa <= EFFECTIVE_FOLD).astype(int) + (fb <= EFFECTIVE_FOLD).astype(int))
    by = {}
    for k, lab in ((2, "both"), (1, "one"), (0, "none"), (-1, "unknown (target unmeasured)")):
        sel = n_eff == k
        by[lab] = {"n": int(sel.sum()),
                   "median_r": (float(np.nanmedian(matched.r_matched.values[sel])) if sel.any()
                                else None)}
    res = {"criterion": f"both elements fold_expr <= {EFFECTIVE_FOLD}",
           "by_effective_elements": by}
    keep = np.flatnonzero(n_eff == 2)
    res["n_genes"] = int(len(keep))
    if R is None or len(keep) < MIN_G3_GENES:
        res.update(status="NOT EVALUABLE", reason=f"{len(keep)} genes < {MIN_G3_GENES}")
        return res, n_eff
    T, mu, sd, p = derangement_test(R[np.ix_(keep, keep)])
    res.update(status="evaluated", T_matched_mean=T, null_mean=mu, null_sd=sd, p=p,
               would_pass_G3_rule=bool(p < G3_P))
    return res, n_eff


def bh(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def master_p_emp(stats_dir, labels):
    """R3: per-pair empirical permutation p from master_df (rep == 1 observed)"""
    for fn in ("master_df.parquet", "master_df.tsv.gz"):
        p = f"{stats_dir}/{fn}"
        if os.path.exists(p):
            try:
                df = pd.read_parquet(p) if fn.endswith("parquet") else pd.read_csv(p, sep="\t")
            except Exception as e:      # no parquet engine etc.: R3 is descriptive only
                return None, f"{fn} unreadable here ({type(e).__name__})"
            df = df[df.perturbation.isin(labels)]
            obs = df[df.rep == 1].set_index("perturbation")["l2"]
            nul = df[df.rep != 1]
            ge = nul.merge(obs.rename("obs"), left_on="perturbation", right_index=True)
            cnt = (ge.l2 >= ge.obs).groupby(ge.perturbation).sum()
            nn = nul.groupby("perturbation").size()
            return ((1 + cnt) / (1 + nn)).reindex(labels), fn
    return None, "no master_df"


def fmt(x, f="+.2f"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, f)


def diagnostics_block(r1, r1b, r2, r5b, r6, r7, g):
    """the lines that let a FAIL be diagnosed without re-running"""
    L = [f"  [R1] shared-control common-mode signatures (reference: a synthetic screen with an "
         f"inflated shared control: frac z>0 {CM_REF[0]}, median z +{CM_REF[1]}, Spearman(z, log "
         f"n) +{CM_REF[2]}): null arms frac z>0 {g['frac_z_pos']:.2f}, median z "
         f"{g['median_z']:+.2f}, Spearman(z, log n) {fmt(r1['spearman_z_logn_null_arms'])}; "
         f"targets {r1['targets_frac_z_pos']:.2f}, {r1['targets_median_z']:+.2f}, "
         f"{fmt(r1['spearman_z_logn_targets'])}"]
    if r1b is None:
        L.append("  [R1b] drift vs element structure: not available (no ntc_structure.json in the "
                 "element-replication dir)")
    else:
        L += [f"  [R1b] drift vs element structure (NTC cells only; debiased squared distance / "
              f"noise vs {r1b['n_pseudo']} size-matched pseudo-arms of mixed elements): arms with "
              f"r_loo above the pseudo 95th pct "
              f"{r1b['arms_r_loo_above_pseudo_q95']}/{r1b['n_arms_tested']} (5% without element "
              f"structure; binomial p {fmt(r1b['binom_p_vs_5pct'], '.3g')}); median r_ctrl arms "
              f"{r1b['arms_median_r_ctrl']:+.2f} vs pseudo {r1b['pseudo_median_r_ctrl']:+.2f}; "
              f"median r_loo arms {r1b['arms_median_r_loo']:+.2f} vs pseudo "
              f"{r1b['pseudo_median_r_loo']:+.2f}; drift (controls vs all arm cells) "
              f"{r1b['drift_ratio_controls_vs_all_arm_cells']:+.2f}",
              "        reading (pre-declared): ELEMENT STRUCTURE -> many arms' r_loo above the "
              "pseudo q95 and arms' r_ctrl > pseudo's; SHARED-CONTROL DRIFT -> pseudo r_ctrl "
              "shifted like the arms' (both > 0), r_loo at the pseudo level, drift >> 0; both can "
              "co-occur"]
    L += [f"  [R6] the authors' per-element energy test (its own 5,000-cell control draw) on the "
          f"same elements: p<0.05 in "
          f"{r6['authors_energy_p_lt_005_called_arms'][0]}/"
          f"{r6['authors_energy_p_lt_005_called_arms'][1]} called arms vs "
          f"{r6['authors_energy_p_lt_005_uncalled_arms'][0]}/"
          f"{r6['authors_energy_p_lt_005_uncalled_arms'][1]} uncalled; "
          f"Spearman(arm z, -log10 p) "
          f"{fmt(r6['spearman_null_arm_z_vs_minus_log10_authors_energy_p'])} (an element-intrinsic "
          f"signal seen by two methods with different controls points to element structure, not to "
          f"our control draw)"]
    by = r5b["by_effective_elements"]
    eff = (f"T {r5b['T_matched_mean']:+.3f} vs null {r5b['null_mean']:+.3f} (sd "
           f"{r5b['null_sd']:.3f}), p {r5b['p']:.4g} -> would "
           f"{'PASS' if r5b['would_pass_G3_rule'] else 'FAIL'} the G3 rule"
           if r5b["status"] == "evaluated"
           else f"NOT EVALUABLE ({r5b['reason']})")
    L += [f"  [R5b] G3 on the {r5b['n_genes']} genes whose BOTH elements knock the target down >= "
          f"30% (authors' fold_expr <= {EFFECTIVE_FOLD}): {eff}; median matched r by effective "
          f"elements: both {fmt(by['both']['median_r'])} (n {by['both']['n']}), one "
          f"{fmt(by['one']['median_r'])} (n {by['one']['n']}), none {fmt(by['none']['median_r'])} "
          f"(n {by['none']['n']}), unknown {fmt(by['unknown (target unmeasured)']['median_r'])} (n "
          f"{by['unknown (target unmeasured)']['n']}) -- a G3 FAIL with R5b passing points to "
          f"inert alternative-promoter elements, not to artefacts",
          f"  [R7] core-control selection worst case (6 more arms, all called): k {r7['k']}/n "
          f"{r7['n']} -> G1 would be {r7['G1_would_be']} (p {r7['p_vs_2x_nominal']:.3g})",
          f"  [R2] gem_group-stratified run: arms {r2['k_called']}/{r2['n']} called (G1 "
          f"{r2['G1']}), z>0 {r2['k_z_pos']} (G2 {r2['G2']})"]
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("--stats", "--stats-gem", "--elem-dir", "--elem-stats", "--h5ad", "--model-input",
              "--authors", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists -- refusing to overwrite")
    prov = {k: v for k, v in vars(a).items()}
    prov["script_md5"] = md5(__file__)
    for k in ("h5ad", "model_input", "authors"):
        prov[f"{k}_md5"] = md5(getattr(a, k))
    for d in (a.stats, a.stats_gem, a.elem_stats):
        prov[f"md5 {d}/sam_fdr_df.tsv"] = md5(f"{d}/sam_fdr_df.tsv")

    # ---------------- inputs
    ob = obs_cols(a.h5ad, ["cell_type", "perturbation", "guide_id", "gene_transcript"])
    pc = ob.perturbation.value_counts()
    arm_el = ob[ob.perturbation.str.startswith(NULLP)].groupby("perturbation").agg(
        element=("gene_transcript", "first"), guide_id=("guide_id", "first"),
        n_el=("gene_transcript", "nunique"))
    if (arm_el.n_el != 1).any():
        sys.exit("FATAL: a null arm spans more than one element (not a per-element arm file)")
    tested_expect = sorted(p for p in arm_el.index if pc[p] >= 40)
    prod, gem, erun = load_run(a.stats), load_run(a.stats_gem), load_run(a.elem_stats)
    arms = prod[prod.index.str.startswith(NULLP)].copy()
    if sorted(arms.index) != tested_expect:
        sys.exit(f"FATAL: production run tested {len(arms)} null arms, the file has "
                 f"{len(tested_expect)} with >= 40 cells")
    tg = prod[~prod.index.str.startswith(NULLP)]
    fz = obs_cols(a.model_input, ["perturbation"]).perturbation.value_counts()
    uni = sorted(p for p in fz.index if p != CTRL and not p.startswith(NULLP))
    au = pd.read_csv(a.authors, sep="\t").set_index("gene_transcript")
    au["energy_bh"] = bh(au.energy_test_p_value.values)
    au["call_ad10"] = au.anderson_darling_counts > 10
    au["call_ad50"] = au.anderson_darling_counts >= 50
    au["call_energy"] = au.energy_bh < 0.05

    # ---------------- G1, G2 (label run) and G3
    g = gate_g1_g2(arms)
    g3, matched, R = gate_g3(a.elem_dir)
    fails = [x for x in ("G1", "G2") if g[x] == "FAIL"] + (["G3"] if g3["G3"] == "FAIL" else [])
    verdict = "PASS" if not fails else f"FAIL ({', '.join(fails)})"

    # ---------------- R1
    R_, m_ = int((prod.qval_l2_sam < Q_ED).sum()), len(prod)
    arms["size_tercile"] = pd.qcut(arms.n_pert_cells.rank(method="first"), 3,
                                   labels=["small", "mid", "large"])
    r1 = {"sam_implied_null_rate": ALPHA * R_ / m_, "targets_tested": int(len(tg)),
          "targets_called": int((tg.qval_l2_sam < Q_ED).sum()),
          "z_quantiles_null_arms": arms.z_l2.quantile([.05, .25, .5, .75, .95]).round(3).tolist(),
          "z_quantiles_targets": tg.z_l2.quantile([.05, .25, .5, .75, .95]).round(3).tolist(),
          "spearman_z_logn_null_arms":
              float(stats.spearmanr(arms.z_l2, np.log(arms.n_pert_cells)).statistic)
              if arms.n_pert_cells.nunique() > 1 else None,
          "calls_by_size_tercile": {str(t): [int((d.qval_l2_sam < Q_ED).sum()), int(len(d))]
                                    for t, d in arms.groupby("size_tercile", observed=True)},
          "targets_frac_z_pos": float((tg.z_l2 > 0).mean()),
          "targets_median_z": float(tg.z_l2.median()),
          "spearman_z_logn_targets":
              float(stats.spearmanr(tg.z_l2, np.log(tg.n_pert_cells)).statistic)
              if tg.n_pert_cells.nunique() > 1 else None}
    # ---------------- R1b drift vs element structure (element_replication.py ntc_structure)
    r1b = (json.load(open(f"{a.elem_dir}/ntc_structure.json"))
           if os.path.exists(f"{a.elem_dir}/ntc_structure.json") else None)
    if r1b is not None:
        ns = pd.read_csv(f"{a.elem_dir}/ntc_structure.tsv", sep="\t")
        ns = ns[ns.kind == "null_arm"].set_index("unit")[["r_ctrl", "r_loo"]]
        arms = arms.join(ns.add_prefix("r1b_"))
        k_el = int(round(r1b["arms_frac_r_loo_above_pseudo_q95"] * r1b["n_arms_tested"]))
        r1b["arms_r_loo_above_pseudo_q95"] = k_el
        r1b["binom_p_vs_5pct"] = (float(stats.binom.sf(k_el - 1, r1b["n_arms_tested"], 0.05))
                                  if r1b["n_arms_tested"] else None)
    # ---------------- R2 gem_group-stratified
    garms = gem[gem.index.str.startswith(NULLP)]
    r2 = gate_g1_g2(garms)
    gt = gem[~gem.index.str.startswith(NULLP)]
    both = tg.index.intersection(gt.index)
    a5, b5 = tg.loc[both, "qval_l2_sam"] < Q_ED, gt.loc[both, "qval_l2_sam"] < Q_ED
    r2.update(targets_kept=int((a5 & b5).sum()), targets_lost=int((a5 & ~b5).sum()),
              targets_gained=int((~a5 & b5).sum()),
              spearman_z_targets=float(stats.spearmanr(tg.loc[both, "z_l2"],
                                                       gt.loc[both, "z_l2"]).statistic))
    # ---------------- R3 empirical p of the null arms
    pe, src = master_p_emp(a.stats, list(arms.index))
    r3 = {"source": src}
    if pe is not None:
        arms["p_emp"] = pe
        r3.update(frac_p_lt_005=float((pe < 0.05).mean()),
                  ks_uniform_p=float(stats.kstest(pe.values, "uniform").pvalue),
                  median_p=float(pe.median()))
    # ---------------- R4 element-level run
    em = pd.read_csv(f"{a.elem_dir}/elem_map.tsv", sep="\t")
    em = em.join(erun[["z_l2", "qval_l2_sam"]], on="label")
    e2 = em[em["rank"] <= 2].pivot(index="gene", columns="rank",
                                   values=["z_l2", "qval_l2_sam", "n_cells"])
    e2.columns = [f"{c}_{'A' if r == 1 else 'B'}" for c, r in e2.columns]
    ok = e2.z_l2_A.notna() & e2.z_l2_B.notna()
    edA, edB = e2.qval_l2_sam_A < Q_ED, e2.qval_l2_sam_B < Q_ED
    earms = erun[erun.index.str.startswith(NULLP)]
    pa = float((earms.qval_l2_sam < Q_ED).mean()) if len(earms) else float("nan")
    r4 = {"genes_both_elements_tested": int(ok.sum()), "both_ED": int((edA & edB & ok).sum()),
          "one_ED": int(((edA ^ edB) & ok).sum()), "none_ED": int((~edA & ~edB & ok).sum()),
          "spearman_zA_zB": (float(stats.spearmanr(e2.z_l2_A[ok], e2.z_l2_B[ok]).statistic)
                             if ok.sum() > 2 else None),
          "null_arms_called_in_element_run": [int((earms.qval_l2_sam < Q_ED).sum()),
                                              int(len(earms))],
          "ntc_pair_both_called_expected": pa ** 2}
    # ---------------- R5 concordance detail
    ntc = pd.read_csv(f"{a.elem_dir}/concordance_ntc_pairs.tsv", sep="\t")
    thr = float(ntc.r.quantile(0.95)) if len(ntc) else float("nan")
    r5 = {"ntc_pairs": int(len(ntc)),
          "ntc_pair_r_median": float(ntc.r.median()) if len(ntc) else None,
          "ntc_pair_r_q95": thr,
          "matched_r_median": float(matched.r_matched.median()) if len(matched) else None,
          "matched_frac_above_ntc_q95":
              float((matched.r_matched > thr).mean()) if len(matched) else None}
    # ---------------- R5b G3 on genes with both elements effective (authors' knockdown)
    r5b, n_eff = effective_g3(matched, R, au)
    matched = matched.assign(n_effective_elements=n_eff)
    # ---------------- R6 authors
    gene_of = ob[~ob.perturbation.str.startswith(NULLP) & (ob.perturbation != CTRL)].groupby(
        "gene_transcript").perturbation.first()
    missing = sorted(set(gene_of.index) - set(au.index))
    if missing:
        sys.exit(f"FATAL: {len(missing)} targeting elements of the file absent from the authors' "
                 f"table, e.g. {missing[:3]}")
    ael = au.loc[gene_of.index].assign(gene=gene_of.values)
    agg = ael.groupby("gene").agg(any_ad10=("call_ad10", "any"), all_ad10=("call_ad10", "all"),
                                  any_ad50=("call_ad50", "any"), any_energy=("call_energy", "any"),
                                  n_elements=("call_ad10", "size"))
    r6 = {"elements_called": {k: int(au.loc[gene_of.index, k].sum())
                              for k in ("call_ad10", "call_ad50", "call_energy")},
          "targeting_elements": int(len(gene_of))}
    rows = []
    for uname, genes in (("model_input_universe", uni),
                         ("pertscan_tested_targets", list(tg.index))):
        gs = [x for x in genes if x in agg.index and x in prod.index]
        ed = prod.loc[gs, "qval_l2_sam"] < Q_ED
        r6[f"genes_{uname}"] = len(gs)
        for call in ("any_ad10", "any_ad50", "any_energy", "all_ad10"):
            au_c = agg.loc[gs, call].astype(bool).values
            t2 = pd.crosstab(pd.Series(au_c, name="authors"),
                             pd.Series(ed.values, name="pertscan_ED"))
            t2 = t2.reindex(index=[False, True], columns=[False, True], fill_value=0)
            orr, fp = stats.fisher_exact(t2.values)
            rows.append({"universe": uname, "authors_call": call, "n": len(gs),
                         "authors_called": int(au_c.sum()),
                         "pertscan_ED": int(ed.sum()), "both": int(t2.loc[True, True]),
                         "authors_only": int(t2.loc[True, False]),
                         "pertscan_only": int(t2.loc[False, True]),
                         "neither": int(t2.loc[False, False]), "fisher_or": float(orr),
                         "fisher_p": float(fp)})
    t22 = pd.DataFrame(rows)
    arms["element"] = arm_el.loc[arms.index, "element"]
    arms["guide_id"] = arm_el.loc[arms.index, "guide_id"]
    arms["authors_energy_p"] = au.reindex(arms.element.values).energy_test_p_value.values
    arms["authors_ad_counts"] = au.reindex(arms.element.values).anderson_darling_counts.values
    okp = arms.authors_energy_p.notna()
    r6["null_arms_with_authors_row"] = int(okp.sum())
    r6["spearman_null_arm_z_vs_minus_log10_authors_energy_p"] = (
        float(stats.spearmanr(arms.z_l2[okp], -np.log10(arms.authors_energy_p[okp])).statistic)
        if okp.sum() > 2 else None)
    r6["null_arms_authors_energy_p_lt_005"] = int((arms.authors_energy_p < 0.05).sum())
    called = arms.qval_l2_sam < Q_ED
    r6["authors_energy_p_lt_005_called_arms"] = [
        int((arms.authors_energy_p[called] < 0.05).sum()), int(called.sum())]
    r6["authors_energy_p_lt_005_uncalled_arms"] = [
        int((arms.authors_energy_p[~called] < 0.05).sum()), int((~called).sum())]
    # ---------------- R7 worst case of the core-control selection
    k7, n7 = g["k_called"] + NONCORE_HALF, g["n"] + NONCORE_HALF
    p7 = float(stats.binom.sf(k7 - 1, n7, 2 * ALPHA))
    r7 = {"k": k7, "n": n7, "p_vs_2x_nominal": p7, "G1_would_be": "PASS" if p7 >= G1_P else "FAIL"}

    # ---------------- write
    os.makedirs(a.out)
    arms_out = arms.join(gem[["z_l2", "qval_l2_sam"]].add_suffix("_gem")).join(
        erun[["z_l2", "qval_l2_sam"]].add_suffix("_elemrun"))
    arms_out.reset_index().to_csv(f"{a.out}/null_arms.tsv", sep="\t", index=False)
    tw = (matched.set_index("gene").join(e2, how="outer")
          .join(prod[["z_l2", "qval_l2_sam"]].add_suffix("_gene")))
    # matched carries n_effective_elements
    tw = tw.join(agg[["any_ad10", "all_ad10", "any_ad50", "any_energy", "n_elements"]])
    tw.reset_index().rename(columns={"index": "gene"}).to_csv(
        f"{a.out}/two_element_genes.tsv", sep="\t", index=False)
    t22.to_csv(f"{a.out}/authors_2x2.tsv", sep="\t", index=False)
    summ = {"verdict": verdict, "G1_G2": g, "G3": g3, "R1": r1, "R1b": r1b, "R2_gem": r2,
            "R3": r3, "R4": r4, "R5": r5, "R5b": r5b, "R6": r6, "R7": r7, "provenance": prov}
    json.dump(summ, open(f"{a.out}/gate_summary.json", "w"), indent=1, default=str)
    L = [f"GATE VERDICT: {verdict}",
         f"Replogle essential element-level calibration gate (PREREGISTRATION.md); production run "
         f"{a.stats}",
         "",
         f"G1 call rate   : {g['k_called']}/{g['n']} per-element NTC arms called at q<{Q_ED} "
         f"({g['rate']:.1%}); P(Bin(n, 0.10) >= k) = {g['p_vs_2x_nominal']:.3g}; fail at k >= "
         f"{g['k_critical']} -> {g['G1']}",
         f"G2 sign test   : {g['k_z_pos']}/{g['n']} arms with z > 0 ({g['frac_z_pos']:.0%}); "
         f"P(Bin(n, 0.5) >= k+) = {g['p_sign']:.3g} (fail < {G2_P}) -> {g['G2']}; median z "
         f"{g['median_z']:+.2f}",
         (f"G3 replication: {g3['n_genes']} two-element genes; matched mean r "
          f"{g3['T_matched_mean']:+.3f} vs derangement null {g3['null_mean']:+.3f} (sd "
          f"{g3['null_sd']:.3f}); p = {g3['p']:.4g} (fail >= {G3_P}) -> {g3['G3']}"
          if g3["G3"] != "NOT EVALUABLE" else f"G3 replication: NOT EVALUABLE ({g3['reason']})"),
         f"called null arms: {', '.join(g['called']) or 'none'}",
         "",
         "FAIL DIAGNOSTICS (reported, NOT gating; read these before any decision -- "
         "PREREGISTRATION R1/R1b/R6/R5b/R7/R2):"]
    L += diagnostics_block(r1, r1b, r2, r5b, r6, r7, g)
    L += ["",
         "REPORTED (not gating):",
         f"R1 SAM-implied null call rate 0.05 x R/m = {r1['sam_implied_null_rate']:.2%} (R {R_:,} "
         f"of m {m_:,}); targets called {r1['targets_called']:,}/{r1['targets_tested']:,}; z "
         f"q05/q25/q50/q75/q95 null arms {r1['z_quantiles_null_arms']}, targets "
         f"{r1['z_quantiles_targets']}; Spearman(z, log n) null arms "
         f"{r1['spearman_z_logn_null_arms']}; calls by arm-size tercile "
         f"{r1['calls_by_size_tercile']}",
         f"R2 gem_group-stratified: arms {r2['k_called']}/{r2['n']} called (G1 {r2['G1']}), z>0 "
         f"{r2['k_z_pos']} (G2 {r2['G2']}); targets kept {r2['targets_kept']}, lost "
         f"{r2['targets_lost']}, gained {r2['targets_gained']}; Spearman z "
         f"{r2['spearman_z_targets']:.4f}",
         f"R3 empirical permutation p of the arms ({r3['source']}): " +
         (f"fraction < 0.05 {r3['frac_p_lt_005']:.1%}, median {r3['median_p']:.3f}, KS vs uniform "
          f"p {r3['ks_uniform_p']:.3g}"
          if "frac_p_lt_005" in r3 else "not available"),
         f"R4 element run: {r4['genes_both_elements_tested']} genes with both elements tested: "
         f"both ED {r4['both_ED']}, one {r4['one_ED']}, none {r4['none_ED']}; Spearman(z_A, z_B) "
         f"{r4['spearman_zA_zB']}; NTC arms called in that run "
         f"{r4['null_arms_called_in_element_run']}; NTC pair both-called expected "
         f"{r4['ntc_pair_both_called_expected']:.4f}",
         f"R5 concordance: matched median r {r5['matched_r_median']}, NTC pairs median "
         f"{r5['ntc_pair_r_median']} / q95 {r5['ntc_pair_r_q95']:.3f} ({r5['ntc_pairs']} pairs); "
         f"matched above NTC q95: {r5['matched_frac_above_ntc_q95']}",
         f"R6 authors: elements called AD>10 {r6['elements_called']['call_ad10']}, AD>=50 "
         f"{r6['elements_called']['call_ad50']}, energy BH<0.05 "
         f"{r6['elements_called']['call_energy']} of {r6['targeting_elements']} targeting "
         f"elements; null arms with authors' energy p<0.05: "
         f"{r6['null_arms_authors_energy_p_lt_005']}/{r6['null_arms_with_authors_row']}; "
         f"Spearman(arm z, -log10 authors' energy p) "
         f"{r6['spearman_null_arm_z_vs_minus_log10_authors_energy_p']}",
         "R6 2x2 authors vs pertscan production ED (gene level; authors = ANY element unless "
         "'all_'):"]
    L += ["    " + r for r in t22.to_string(index=False).splitlines()]
    L += [f"R7 core-control selection worst case: k {r7['k']}/n {r7['n']} -> G1 would be "
          f"{r7['G1_would_be']} (p {r7['p_vs_2x_nominal']:.3g})",
          "", f"provenance: script md5 {prov['script_md5']}; h5ad md5 {prov['h5ad_md5']}; "
              f"authors md5 {prov['authors_md5']}"]
    open(f"{a.out}/GATE_VERDICT.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    print(f"[gate] GATE VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
