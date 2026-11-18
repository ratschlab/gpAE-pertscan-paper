#!/usr/bin/env python3
"""Element-level replication inputs of the Replogle essential calibration gate (G3, R1b and R4).

See PREREGISTRATION.md. The unit is the gene: the 117 genes with >= 76 cells and two library
elements (gene_transcript, one dual-sgRNA vector each; ZNF718 has three) are the replication
check, compared with pairs of non-targeting elements tested as perturbations (NTCelem_*, "null
arms"). The whole label input is read into memory.

  build           writes the element-labelled copy of the file (--elem-h5ad) for a per-element
                  pertscan run, in which every cell of a two-element gene gets the label
                  <gene>__el<library id>, with its exclusion list (each element label's own gene
                  and the gene's neighbour genes); the split-half concordance R[e, f] of the
                  elements (Pearson r of their logFCs against opposite random halves of the 1,000
                  controls on the top-100 genes by pertscan's selection statistic, over 3 splits;
                  matched pairs on the diagonal, the mismatched pairs as the null of G3), also for
                  every pair of null arms; and R1b, a debiased distance of each null arm to the
                  controls and to the other arms, set against 200 size-matched pseudo-arms.
  check-elem-run  after pertscan on the element file: every label with >= 40 cells was tested.
Outputs (--out-dir, refuses to overwrite): elem_map.tsv, elem_exclude_genes.tsv,
concordance_matched.tsv, concordance_matrix.tsv, concordance_ntc_pairs.tsv, ntc_structure.tsv and
.json (R1b) and elemrep_build.json. The exclusion list (--excl-tsv) may carry extra columns and
row kinds; only perturbation and gene are read.

Example:
  python -m labels.replogle_essential_gate.element_replication build \\
      --h5ad replogle_essential_label_input.h5ad --out-dir elemrep \\
      --elem-h5ad elemrep_input.h5ad \\
      --excl-tsv labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

CT, CTRL, NULLP = "K562", "control", "NTCelem_"
MIN_TOTAL, MIN_EL, TOP_N, GENE_S0, N_SPLITS = 76, 40, 100, 5, 3
T0 = time.time()


def log(m):
    print(f"[elemrep {time.time() - T0:7.1f}s] {m}", flush=True)


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def lib_id(gt):
    m = re.match(r"^(\d+)_", str(gt))
    return m.group(1) if m else re.sub(r"[^A-Za-z0-9]+", "-", str(gt)).strip("-")


def read_list(path):
    """The labels' exclusion list -> {perturbation: set(genes)} (pertscan.exclusions rules;
    header-only -> {})"""
    if not path:
        return {}
    d = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)
    if not {"perturbation", "gene"} <= set(d.columns):
        sys.exit(f"FATAL: {path} is not a perturbation<TAB>gene table")
    if "partition" in d.columns and not set(d["partition"].str.strip()) <= {"", CT}:
        sys.exit(f"FATAL: {path} lists a partition other than {CT}")
    out = {}
    for r in d.itertuples(index=False):
        out.setdefault(str(r.perturbation).strip(), set()).add(str(r.gene).strip())
    return out


def group_moments(X, idx):
    """mean and ddof=1 std over rows idx of CSR X (float64), and n -- as
    pertscan.stats.grouped_mean_std_fast"""
    sub = X[np.sort(idx)]
    n = sub.shape[0]
    s1 = np.asarray(sub.sum(0), dtype=np.float64).ravel()
    s2 = np.asarray(sub.multiply(sub).sum(0), dtype=np.float64).ravel()
    m = s1 / n
    var = np.clip((s2 - s1 * s1 / n) / max(n - 1, 1), 0, None)
    return m, np.sqrt(var), n


def select_top(score_fn, m_e, s_e, n_e, mH, sH, nH, blocked):
    mean, std = np.vstack([mH, m_e]), np.vstack([sH, s_e])
    counts = np.array([nH, n_e], dtype=float)
    d = score_fn(mean, std, counts, 0, 1, mH, sH ** 2, float(nH), GENE_S0, False)
    if len(blocked):
        d = d.copy()
        d[blocked] = -np.inf
    return np.argpartition(-d, TOP_N - 1)[:TOP_N]


def corr(a, b):
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def ntc_structure(X, pert, seed, n_pseudo=200, min_cells=MIN_EL):
    """R1b (see the module docstring): per-arm and pseudo-arm debiased distances + the drift
    ratio"""
    import scipy.sparse as sp
    arms = sorted(p_ for p_ in set(pert) if p_.startswith(NULLP))
    ctrl = np.flatnonzero(pert == CTRL)
    idx = [np.flatnonzero(pert == a_) for a_ in arms]
    rows = np.concatenate([ctrl] + idx)
    D = X[rows].toarray().astype(np.float64)
    codes = np.concatenate([np.zeros(len(ctrl), dtype=int)]
                           + [np.full(len(ix), k + 1) for k, ix in enumerate(idx)])
    ng = len(arms) + 1
    n = np.bincount(codes, minlength=ng).astype(float)
    Hm = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                       shape=(ng, len(codes)))
    S = np.asarray(Hm @ D)
    SS = np.asarray(Hm @ (D * D))
    M = S / n[:, None]
    # pooled within-group variance per gene
    V = np.clip((SS - S * M).sum(0), 0, None) / (len(codes) - ng)
    trV = float(V.sum())

    def ratio(m1, n1, m2, n2):
        noise = trV * (1.0 / n1 + 1.0 / n2)
        d = m1 - m2
        return (float(d @ d) - noise) / noise

    S_arms, n_arms = S[1:].sum(0), float(n[1:].sum())
    out = []
    for k, a_ in enumerate(arms):
        nk = n[k + 1]
        rest = (S_arms - S[k + 1]) / (n_arms - nk)
        out.append({"unit": a_, "kind": "null_arm", "n": int(nk),
                    "r_ctrl": ratio(M[k + 1], nk, M[0], n[0]),
                    "r_loo": ratio(M[k + 1], nk, rest, n_arms - nk)})
    rng = np.random.default_rng(seed)
    arm_rows = np.arange(len(ctrl), len(codes))
    sizes = n[1:].astype(int)
    for j in range(n_pseudo):
        s = int(rng.choice(sizes))
        pick = rng.choice(arm_rows, s, replace=False)
        ps = D[pick].sum(0)
        rest = (S_arms - ps) / (n_arms - s)
        out.append({"unit": f"PSEUDO_{j:03d}", "kind": "pseudo_arm", "n": s,
                    "r_ctrl": ratio(ps / s, s, M[0], n[0]),
                    "r_loo": ratio(ps / s, s, rest, n_arms - s)})
    U = pd.DataFrame(out)
    real = U[(U.kind == "null_arm") & (U.n >= min_cells)]
    pse = U[U.kind == "pseudo_arm"]
    q_loo, q_ctrl = float(pse.r_loo.quantile(0.95)), float(pse.r_ctrl.quantile(0.95))
    summ = {"n_arms_tested": int(len(real)), "n_pseudo": int(len(pse)), "trace_within_var": trV,
            "seed": seed,
            "drift_ratio_controls_vs_all_arm_cells": ratio(M[0], n[0], S_arms / n_arms, n_arms),
            "pseudo_q95_r_loo": q_loo, "pseudo_q95_r_ctrl": q_ctrl,
            "arms_frac_r_loo_above_pseudo_q95":
                float((real.r_loo > q_loo).mean()) if len(real) else None,
            "arms_frac_r_ctrl_above_pseudo_q95":
                float((real.r_ctrl > q_ctrl).mean()) if len(real) else None,
            "arms_median_r_ctrl": float(real.r_ctrl.median()),
            "pseudo_median_r_ctrl": float(pse.r_ctrl.median()),
            "arms_median_r_loo": float(real.r_loo.median()),
            "pseudo_median_r_loo": float(pse.r_loo.median())}
    return U, summ


def cmd_build(a):
    import anndata as ad
    import scipy.sparse as sp
    from pertscan.features import _moderated_score
    out = a.out_dir
    if os.path.exists(out) or os.path.exists(a.elem_h5ad):
        sys.exit(f"FATAL: {out} or {a.elem_h5ad} exists -- refusing to overwrite")
    os.makedirs(out)
    log(f"reading {a.h5ad}")
    adata = ad.read_h5ad(a.h5ad)
    for k in list(adata.layers.keys()):
        del adata.layers[k]
    X = sp.csr_matrix(adata.X)          # CSR view of the stored matrix (dense input converted)
    obs = adata.obs
    var = np.asarray(adata.var_names).astype(str)
    gpos = {g: i for i, g in enumerate(var)}
    pert = obs["perturbation"].astype(str).to_numpy()
    gtr = obs["gene_transcript"].astype(str).to_numpy()
    gid = obs["guide_id"].astype(str).to_numpy()
    ct = obs["cell_type"].astype(str).to_numpy()
    if set(ct) != {CT}:
        sys.exit(f"FATAL: partitions {sorted(set(ct))} != ['{CT}']")
    is_t = (pert != CTRL) & ~np.char.startswith(pert.astype(str), NULLP)
    listed = read_list(a.excl_tsv)
    log(f"{X.shape[0]:,} cells x {X.shape[1]:,} genes; neighbour list: {len(listed)} "
        f"perturbations")

    # ---- the two-element genes and their elements
    tdf = pd.DataFrame({"gene": pert[is_t], "element": gtr[is_t], "guide_id": gid[is_t]})
    tot = tdf.groupby("gene").size()
    els = tdf.groupby(["gene", "element", "guide_id"]).size().rename("n_cells").reset_index()
    nel = els.groupby("gene").size()
    two = sorted(g for g in nel.index if nel[g] >= 2 and tot[g] >= MIN_TOTAL)
    em = els[els.gene.isin(two)].sort_values(["gene", "n_cells", "element"],
                                             ascending=[True, False, True]).copy()
    em["rank"] = em.groupby("gene").cumcount() + 1
    em["label"] = [f"{g}__el{lib_id(e)}" for g, e in zip(em.gene, em.element)]
    if em.label.duplicated().any():
        sys.exit(f"FATAL: element labels not unique: "
                 f"{em.label[em.label.duplicated()].tolist()[:5]}")
    if set(em.label) & set(pert):
        sys.exit("FATAL: an element label collides with an existing perturbation label")
    em["gene_total_cells"] = em.gene.map(tot)
    em.to_csv(f"{out}/elem_map.tsv", sep="\t", index=False)
    log(f"two-element genes (>= {MIN_TOTAL} cells, >= 2 elements): {len(two)}; elements "
        f"{len(em)}; pairs with both top-2 elements >= {MIN_EL} cells: "
        f"{int((em[em['rank'] <= 2].groupby('gene').n_cells.min() >= MIN_EL).sum())}")

    # ---- element-labelled file + its exclusion list
    lab_of = dict(zip(em.element, em.label))
    new_pert = pert.copy()
    sel = np.isin(gtr, list(lab_of)) & is_t
    new_pert[sel] = [lab_of[e] for e in gtr[sel]]
    gene_of_label = dict(zip(em.label, em.gene))
    rows = []
    for p_, genes in sorted(listed.items()):
        if p_ in set(two):
            continue
        rows += [(p_, g) for g in sorted(genes)]
    for lab, g in sorted(gene_of_label.items()):
        own = [g] if g in gpos else []
        rows += [(lab, x) for x in sorted(set(own) | listed.get(g, set()))]
    xdf = pd.DataFrame(rows, columns=["perturbation", "gene"]).drop_duplicates()
    bad = sorted(set(xdf.gene) - set(var))
    if bad:
        sys.exit(f"FATAL: element exclusion list names genes absent from var: {bad[:5]}")
    xdf.to_csv(f"{out}/elem_exclude_genes.tsv", sep="\t", index=False)
    eobs = pd.DataFrame({"cell_type": pd.Categorical(ct),
                         "perturbation": pd.Categorical(new_pert),
                         "perturbation_gene": pd.Categorical(pert),
                         "guide_id": pd.Categorical(gid),
                         "gene_transcript": pd.Categorical(gtr),
                         "gem_group": pd.Categorical(obs["gem_group"].astype(str).to_numpy())},
                        index=pd.Index(np.asarray(obs.index).astype(str)))
    vc = pd.Series(new_pert).value_counts()
    elem_file = ad.AnnData(X=X, obs=eobs, var=pd.DataFrame(index=pd.Index(var)))
    os.makedirs(os.path.dirname(os.path.abspath(a.elem_h5ad)), exist_ok=True)
    elem_file.write_h5ad(a.elem_h5ad)
    del elem_file
    n_test = int(((vc >= MIN_EL) & (vc.index != CTRL)).sum())
    log(f"wrote {a.elem_h5ad}: {X.shape[0]:,} cells, {len(vc) - 1:,} non-control labels, "
        f"{n_test:,} with >= {MIN_EL} cells (pertscan-tested); exclusion list {len(xdf):,} rows")

    # ---- split-half concordance
    ctrl_idx = np.flatnonzero(pert == CTRL)
    top2 = em[em["rank"] <= 2]
    pair_ok = top2.groupby("gene").n_cells.min() >= MIN_EL
    genes = sorted(pair_ok.index[pair_ok])
    A = top2[top2["rank"] == 1].set_index("gene").loc[genes]
    B = top2[top2["rank"] == 2].set_index("gene").loc[genes]
    arms = sorted(p_ for p_ in set(pert) if p_.startswith(NULLP))
    arm_n = {p_: int((pert == p_).sum()) for p_ in arms}
    arms = [p_ for p_ in arms if arm_n[p_] >= MIN_EL]
    blk = {g: np.array(sorted(gpos[x] for x in ({g} | listed.get(g, set())) if x in gpos),
                       dtype=int) for g in genes}
    none = np.array([], dtype=int)
    units = [("A", g, np.flatnonzero(gtr == A.loc[g, "element"])) for g in genes] + \
            [("B", g, np.flatnonzero(gtr == B.loc[g, "element"])) for g in genes] + \
            [("N", p_, np.flatnonzero(pert == p_)) for p_ in arms]
    mom = {(r, k): group_moments(X, idx) for r, k, idx in units}
    log(f"concordance: {len(genes)} gene pairs (both elements >= {MIN_EL} cells), {len(arms)} NTC "
        f"arms; moments done")
    nG, nN = len(genes), len(arms)
    R = np.zeros((nG, nG))
    RN = np.full((nN, nN), np.nan)
    per_split = []
    rng = np.random.default_rng(a.seed)
    for s in range(N_SPLITS):
        perm = rng.permutation(ctrl_idx)
        h1, h2 = np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])
        H = {1: group_moments(X, h1), 2: group_moments(X, h2)}

        def prep(role, key, h, blocked):
            m_e, s_e, n_e = mom[(role, key)]
            mH, sH, nH = H[h]
            return select_top(_moderated_score, m_e, s_e, n_e, mH, sH, nH, blocked), m_e - mH
        # A-role units selected / read against H1, B-role against H2
        tA = [prep("A", g, 1, blk[g]) for g in genes]
        tB = [prep("B", g, 2, blk[g]) for g in genes]
        r1 = np.full((nG, nG), np.nan)
        r2 = np.full((nG, nG), np.nan)
        for i in range(nG):
            topA, lA = tA[i]
            topB_i, lB_i = tB[i]
            for j in range(nG):
                keep = topA[~np.isin(topA, blk[genes[j]])]
                r1[i, j] = corr(lA[keep], tB[j][1][keep])   # select on A_i (H1), read B_j (H2)
                topB, lB = tB[j]
                keep2 = topB[~np.isin(topB, blk[genes[i]])]
                r2[i, j] = corr(lB[keep2], lA[keep2])       # select on B_j (H2), read A_i (H1)
        Rs = (r1 + r2) / 2
        R += Rs / N_SPLITS
        per_split.append(np.diag(Rs).copy())
        nA = [prep("N", p_, 1, none) for p_ in arms]
        nB = [prep("N", p_, 2, none) for p_ in arms]
        for k in range(nN):
            for l_ in range(nN):
                if k == l_:
                    continue
                v = (corr(nA[k][1][nA[k][0]], nB[l_][1][nA[k][0]])
                     + corr(nB[l_][1][nB[l_][0]], nA[k][1][nB[l_][0]])) / 2
                RN[k, l_] = (0 if s == 0 else RN[k, l_]) + v / N_SPLITS
        log(f"split {s + 1}/{N_SPLITS} done")
    m = pd.DataFrame({"gene": genes, "element_a": A.element.values, "element_b": B.element.values,
                      "n_a": A.n_cells.values.astype(int), "n_b": B.n_cells.values.astype(int),
                      "r_matched": np.diag(R)})
    for s in range(N_SPLITS):
        m[f"r_split{s + 1}"] = per_split[s]
    m["n_blocked"] = [len(blk[g]) for g in genes]
    m.to_csv(f"{out}/concordance_matched.tsv", sep="\t", index=False)
    ii, jj = np.meshgrid(np.arange(nG), np.arange(nG), indexing="ij")
    pd.DataFrame({"gene_a": np.array(genes)[ii.ravel()], "gene_b": np.array(genes)[jj.ravel()],
                  "r": R.ravel()}).to_csv(f"{out}/concordance_matrix.tsv", sep="\t",
                                          index=False)
    nrows = []
    for k in range(nN):
        for l_ in range(k + 1, nN):
            # the A role goes to the larger arm (ties: the later name), as the larger
            # element is A for the genes
            big, small = ((k, l_) if (arm_n[arms[k]], arms[k]) >= (arm_n[arms[l_]], arms[l_])
                          else (l_, k))
            nrows.append({"arm_a": arms[big], "arm_b": arms[small], "n_a": arm_n[arms[big]],
                          "n_b": arm_n[arms[small]], "r": RN[big, small]})
    pd.DataFrame(nrows, columns=["arm_a", "arm_b", "n_a", "n_b", "r"]).to_csv(
        f"{out}/concordance_ntc_pairs.tsv", sep="\t", index=False)
    U, summ = ntc_structure(X, pert, a.seed)
    U.to_csv(f"{out}/ntc_structure.tsv", sep="\t", index=False)
    json.dump(summ, open(f"{out}/ntc_structure.json", "w"), indent=1)
    log(f"R1b drift vs element structure: arms with r_loo above the pseudo-arm 95th pct "
        f"{summ['arms_frac_r_loo_above_pseudo_q95']:.0%} of {summ['n_arms_tested']} (5% without "
        f"element structure); median r_ctrl arms {summ['arms_median_r_ctrl']:+.2f} vs pseudo "
        f"{summ['pseudo_median_r_ctrl']:+.2f}; drift "
        f"{summ['drift_ratio_controls_vs_all_arm_cells']:+.2f}")
    info = {"h5ad": a.h5ad, "h5ad_md5": md5(a.h5ad), "excl_tsv": a.excl_tsv,
            "excl_tsv_md5": md5(a.excl_tsv) if a.excl_tsv else None, "seed": a.seed,
            "n_splits": N_SPLITS, "top_n": TOP_N, "gene_s0": GENE_S0,
            "min_element_cells": MIN_EL, "min_gene_cells": MIN_TOTAL,
            "n_two_element_genes": len(two), "n_concordance_genes": len(genes),
            "n_ntc_arms_concordance": len(arms), "elem_h5ad": a.elem_h5ad,
            "elem_labels_tested": n_test, "elem_exclude_rows": int(len(xdf)),
            "elem_exclude_md5": md5(f"{out}/elem_exclude_genes.tsv"), "script_md5": md5(__file__),
            "host": os.uname().nodename}
    json.dump(info, open(f"{out}/elemrep_build.json", "w"), indent=1)
    off = R[~np.eye(nG, dtype=bool)] if nG > 1 else np.array([np.nan])
    log(f"matched r median {np.nanmedian(np.diag(R)) if nG else float('nan'):+.3f} (n {nG}); "
        f"mismatched median {np.nanmedian(off):+.3f}; NTC pairs median "
        f"{np.nanmedian([r['r'] for r in nrows]) if nrows else float('nan'):+.3f} (n {len(nrows)})")
    print(f"[elemrep] BUILD DONE: {n_test} labels to test in the element run", flush=True)


def cmd_check(a):
    info = json.load(open(f"{a.out_dir}/elemrep_build.json"))
    s = pd.read_csv(f"{a.stats}/sam_fdr_df.tsv", sep="\t")
    n, want = len(s), int(info["elem_labels_tested"])
    em = pd.read_csv(f"{a.out_dir}/elem_map.tsv", sep="\t")
    tested_el = int(s.perturbation.isin(em.label).sum())
    print(f"[post] tested {n:,} pairs (expected {want:,}); element labels tested {tested_el:,} of "
          f"{len(em):,}; element-run q<0.05: {int((s.qval_l2_sam < 0.05).sum()):,}", flush=True)
    if n != want:
        sys.exit("FATAL: the element run's tested-pair count differs from the element file's "
                 "label count")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--h5ad", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--elem-h5ad", required=True)
    b.add_argument("--excl-tsv", default=None)
    b.add_argument("--seed", type=int, default=20261003)
    c = sub.add_parser("check-elem-run")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--stats", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        if a.excl_tsv and not os.path.getsize(a.excl_tsv):
            sys.exit(f"FATAL: {a.excl_tsv} is empty (not even a header)")
        cmd_build(a)
    else:
        cmd_check(a)


if __name__ == "__main__":
    main()
