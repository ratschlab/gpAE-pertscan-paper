#!/usr/bin/env python
"""Build the composition-shift object of Fig. 5d and Extended Data Fig. 5e from Santinha controls.

Pseudo-perturbations ("arms") differ from their controls in the mix of cell sub-types, with or
without a planted gene programme:
  * The neuronal control cells of santinha_model_input.h5ad are split per sub-type into
    comparison controls (--ctrl-frac) and a disjoint donor pool.
  * Each arm (--arm-size cells) sets the Interneuron share to the controls' share + d for d in
    --levels (total-variation distance |d|), keeping the deep/superficial ratio; donors are
    re-used across arms in a balanced way.
  * Per level, --n-null arms carry no effect and --n-prog arms carry --prog-genes programme genes
    (half up, half down, |log2FC| = lambda; detected in >= --min-detect of the controls, not
    sub-type markers) in a --penetrance share of their cells. The programme is planted by
    count-space binomial thinning (build_tau, thin_counts, from pertscan's simulator); up-genes
    are thinned in all cells without the programme, so controls and no-effect arms do not differ.
  * lambda is the value in --lambdas whose mean TPR at TV 0 with the unweighted s0 Welch test is
    closest to --tpr-target. umi_rank_z is 0, so gpAE's UMI-weighted Welch is the plain Welch.
The paper's object used --min-detect 0.7 and --lambdas 0.75,1.0,1.25,1.5 (lambda* = 1.25), which
are not the defaults: pass them as in the example.

Inputs: --input santinha_model_input.h5ad (md5 checked against --expect-md5). Outputs (refuses
to write into an existing --out-dir): <name>.h5ad, arms.tsv, cells.tsv.gz, programme.tsv,
calibration.tsv, design.json, MD5SUMS.txt.

Example (the paper's build):
    python analyses/composition_shift/build_dataset.py --input santinha_model_input.h5ad \\
        --expect-md5 <md5> --out-dir composition_shift/object \\
        --name santinha_composition_shift --min-detect 0.7 --lambdas 0.75,1.0,1.25,1.5
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

SUBTYPES = ["Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"]
SRC_CT = "cell_types_broad"
PERT = "perturbation"
CTRL = "control"
GROUP_COL = "cortical_neuronal"
EXPECT_CTRL = {"Interneurons": 764, "Deep_layer_neurons": 758, "Supp_layer_neurons": 633}


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---- from pertscan's simulator (src/pertscan/simulate/thin.py) -----------------------------------
def build_tau(n_genes, effects, n_planted):
    tau = np.ones((1 + n_planted, n_genes), dtype=np.float64)
    for j, gene, lam in effects:                       # j is the 1-based penetrant row
        tau[j, gene] *= 2.0 ** lam
        if lam > 0:                                    # exempt row j from the global thin
            tau[:, gene] *= 2.0 ** (-lam)
    tau /= tau.max(axis=0, keepdims=True)              # least-lossy; ratios unchanged
    return tau


def thin_counts(counts, tau_group_of_cell, tau, rng, block_rows=4096):
    counts = counts.tocsr()
    n_cells = counts.shape[0]
    out = counts.copy()
    out.data = out.data.astype(np.int32, copy=True)
    for lo in range(0, n_cells, block_rows):
        hi = min(lo + block_rows, n_cells)
        s, e = counts.indptr[lo], counts.indptr[hi]
        if e == s:
            continue
        nnz_per_row = np.diff(counts.indptr[lo:hi + 1])
        grp = np.repeat(tau_group_of_cell[lo:hi], nnz_per_row)
        p = tau[grp, counts.indices[s:e]]
        m = p < 1.0
        if not m.any():
            continue
        vals = out.data[s:e]
        vals[m] = rng.binomial(vals[m].astype(np.int64), p[m]).astype(np.int32)
        out.data[s:e] = vals
    out.eliminate_zeros()
    return out
# --------------------------------------------------------------------------------------------------


def lognorm(counts):
    """log1p(1e4 * counts / library) as float32 CSR (normalize_total(1e4) + log1p)."""
    counts = counts.tocsr()
    lib = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    X = sp.diags(1e4 / np.maximum(lib, 1.0)) @ counts.astype(np.float64)
    X = sp.csr_matrix(X)
    X.data = np.log1p(X.data)
    return X.astype(np.float32)


def arm_name(kind, f_i, rep):
    return f"{kind}_I{int(round(100 * f_i)):02d}_r{rep}"


def allocate(arms, donors_by_k, rng):
    """Balanced reuse: each arm takes, per sub-type, the n_k least-used donors (random ties).

    The donors of one arm are unique."""
    usage = {k: np.zeros(len(v), dtype=np.int64) for k, v in donors_by_k.items()}
    rows = {}
    for a_i in rng.permutation(len(arms)):
        arm = arms[a_i]
        picked = []
        for k in SUBTYPES:
            n_k = arm["n_" + k]
            if n_k == 0:
                continue
            pool = donors_by_k[k]
            assert n_k <= len(pool), (arm["arm"], k, n_k, len(pool))
            order = np.lexsort((rng.random(len(pool)), usage[k]))
            take = order[:n_k]
            usage[k][take] += 1
            picked.append(pool[take])
        rows[arm["arm"]] = np.concatenate(picked)
    return rows, usage


def welch_tpr(X, is_ctrl, arm_masks, prog_idx, engine):
    """Unweighted test of gpAE's engine for each arm.

    Returns (arm, TPR at q < .05 over the programme genes, number of other genes called) per arm."""
    out = []
    w = np.ones(X.shape[0], dtype=np.float32)
    for name, m in arm_masks.items():
        res = engine._group_stats_sparse(w, X, m, is_ctrl)
        if res is None:
            out.append((name, np.nan, np.nan))
            continue
        q = res[4]
        called = q < 0.05
        tp = int(called[prog_idx].sum())
        out.append((name, tp / len(prog_idx), int(called.sum()) - tp))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="santinha_model_input.h5ad")
    ap.add_argument("--expect-md5", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="santinha_composition_shift",
                    help="file name of the object (without .h5ad)")
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--arm-size", type=int, default=150)
    ap.add_argument("--ctrl-frac", type=float, default=0.5)
    ap.add_argument("--levels", default="-0.3,-0.2,-0.1,0,0.1,0.2,0.3,0.4,0.5,0.6")
    ap.add_argument("--n-null", type=int, default=3)
    ap.add_argument("--n-prog", type=int, default=2)
    ap.add_argument("--prog-genes", type=int, default=100)
    ap.add_argument("--penetrance", type=float, default=0.6)
    ap.add_argument("--lambdas", default="0.5,0.75,1.0,1.25",
                    help="the paper's build: 0.75,1.0,1.25,1.5")
    ap.add_argument("--tpr-target", type=float, default=0.6)
    ap.add_argument("--min-detect", type=float, default=0.25, help="the paper's build: 0.7")
    ap.add_argument("--calibrate-only", action="store_true",
                    help="print the lambda calibration and exit "
                         "(writes nothing; --out-dir may exist)")
    ap.add_argument("--marker-max-log2", default="0.25,0.35,0.5",
                    help="tried in order until >= 4 x --prog-genes genes are eligible")
    a = ap.parse_args()

    t0 = time.time()
    if os.path.exists(a.out_dir) and not a.calibrate_only:
        sys.exit(f"FATAL: {a.out_dir} exists; refusing to overwrite")
    import anndata as ad
    from gpae.utils.utils import WelchTEngine

    got = md5(a.input)
    if got != a.expect_md5:
        sys.exit(f"FATAL: input md5 {got} != expected {a.expect_md5}")
    print(f"[build] input md5 OK {got}", flush=True)
    A = ad.read_h5ad(a.input)
    obs = A.obs
    ctrl_mask = ((obs[PERT].astype(str).values == CTRL)
                 & obs[SRC_CT].astype(str).isin(SUBTYPES).values)
    cidx = np.where(ctrl_mask)[0]
    sub = obs[SRC_CT].astype(str).values[cidx]
    for k, n in EXPECT_CTRL.items():
        assert int((sub == k).sum()) == n, (k, int((sub == k).sum()), n)
    counts_c = sp.csr_matrix(A.layers["counts"][cidx]).astype(np.int32)
    X_c = sp.csr_matrix(A.X[cidx]).astype(np.float32)
    genes = A.var_names.astype(str).values
    G = len(genes)
    names_c = obs.index.astype(str).values[cidx]
    # does the source X equal log1p(CP10K(counts))? (X is recomputed for every output cell
    # either way)
    Xr = lognorm(counts_c)
    x_check = float(np.abs((Xr - X_c)).max())
    print(f"[build] {len(cidx)} controls x {G} genes; "
          f"max |X_src - log1p(CP10K(counts))| = {x_check:.3g}", flush=True)
    del A

    rng = np.random.default_rng(a.seed)
    # ---- disjoint pools, stratified per sub-type
    C_rows, D_by_k = [], {}
    for k in SUBTYPES:
        idx = np.where(sub == k)[0]
        idx = idx[rng.permutation(len(idx))]
        n_c = int(round(a.ctrl_frac * len(idx)))
        C_rows.append(np.sort(idx[:n_c]))
        D_by_k[k] = np.sort(idx[n_c:])
    C_rows = np.concatenate(C_rows)
    nC = {k: int((sub[C_rows] == k).sum()) for k in SUBTYPES}
    pC = {k: nC[k] / len(C_rows) for k in SUBTYPES}
    deep_share = nC["Deep_layer_neurons"] / (nC["Deep_layer_neurons"] + nC["Supp_layer_neurons"])
    print(f"[build] control arm C = {len(C_rows)} {nC}; donor pool D = "
          f"{ {k: len(v) for k, v in D_by_k.items()} }; "
          f"C Interneuron fraction {pC['Interneurons']:.4f}", flush=True)

    # ---- arms
    levels = [float(x) for x in a.levels.split(",")]
    arms = []
    for d in levels:
        f_i = pC["Interneurons"] + d
        assert 0.0 < f_i < 1.0, (d, f_i)
        n_i = int(round(a.arm_size * f_i))
        n_d = int(round((a.arm_size - n_i) * deep_share))
        n_s = a.arm_size - n_i - n_d
        comp = {"Interneurons": n_i, "Deep_layer_neurons": n_d, "Supp_layer_neurons": n_s}
        tv = 0.5 * sum(abs(comp[k] / a.arm_size - pC[k]) for k in SUBTYPES)
        for kind, n_rep in (("null", a.n_null), ("prog", a.n_prog)):
            for r in range(1, n_rep + 1):
                arms.append(dict(arm=arm_name(kind, f_i, r), kind=kind, rep=r, d_target=d,
                                 f_inter_target=f_i, tv=tv, tv_signed=np.sign(d) * tv,
                                 **{"n_" + k: comp[k] for k in SUBTYPES}))
    names = [x["arm"] for x in arms]
    assert len(set(names)) == len(names), "arm names collide"
    donor_rows, usage = allocate(arms, D_by_k, rng)
    for x in arms:
        rws = donor_rows[x["arm"]]
        assert len(np.unique(rws)) == len(rws) == a.arm_size, x["arm"]
        assert not np.isin(rws, C_rows).any(), "donor drawn from the control arm"
    reuse = {k: dict(min=int(u.min()), median=float(np.median(u)), max=int(u.max()))
             for k, u in usage.items()}
    print(f"[build] {len(arms)} arms; donor reuse per sub-type {reuse}", flush=True)

    # ---- programme genes (all 2,155 controls: CP10K means per sub-type + detection)
    lib = np.asarray(counts_c.sum(axis=1)).ravel().astype(np.float64)
    cp = sp.diags(1e4 / lib) @ counts_c.astype(np.float64)
    m = np.vstack([np.asarray(cp[sub == k].mean(axis=0)).ravel() for k in SUBTYPES])
    detect = np.asarray((counts_c > 0).mean(axis=0)).ravel()
    lr = np.log2(m + 0.05)
    marker = np.max([np.abs(lr[i] - lr[j]) for i in range(3) for j in range(i + 1, 3)], axis=0)
    for thr in (float(v) for v in a.marker_max_log2.split(",")):
        eligible = np.where((detect >= a.min_detect) & (marker <= thr))[0]
        print(f"[build] eligible programme genes: {len(eligible)} "
              f"(detect >= {a.min_detect}, marker <= {thr})", flush=True)
        if len(eligible) >= 4 * a.prog_genes:
            break
    assert len(eligible) >= 4 * a.prog_genes, "too few eligible genes"
    marker_thr = thr
    prog = rng.choice(eligible, a.prog_genes, replace=False)
    half = a.prog_genes // 2
    up, down = np.sort(prog[:half]), np.sort(prog[half:])
    prog_idx = np.sort(prog)

    # ---- penetrant cells of the positive arms (chosen before calibration)
    pen = {}
    n_pen = int(round(a.penetrance * a.arm_size))
    for x in arms:
        if x["kind"] == "prog":
            pen[x["arm"]] = np.sort(rng.choice(a.arm_size, n_pen, replace=False))

    engine = WelchTEngine(min_pos_eff=10.0, min_ctrl_cells=20, min_var=1e-6, weight_gamma=1.0,
                          ctrl_weight_mode="r_matched", variance_moderation="s0",
                          se_moderation_quantile=0.05)

    def assemble(arm_list, lam, rng_thin):
        """Controls C first, then the arms in arm_list order.

        Returns the thinned counts, the groups, the labels, the source rows and tau."""
        src = [C_rows]
        lab = [np.array([CTRL] * len(C_rows), dtype=object)]
        grp = [np.zeros(len(C_rows), dtype=np.int64)]
        for x in arm_list:
            rws = donor_rows[x["arm"]]
            src.append(rws)
            lab.append(np.array([x["arm"]] * len(rws), dtype=object))
            g = np.zeros(len(rws), dtype=np.int64)
            if x["kind"] == "prog":
                g[pen[x["arm"]]] = 1
            grp.append(g)
        src = np.concatenate(src)
        grp = np.concatenate(grp)
        lab = np.concatenate(lab)
        counts = counts_c[src]
        effects = [(1, int(gi), +lam) for gi in up] + [(1, int(gi), -lam) for gi in down]
        tau = build_tau(G, effects, 1)
        thinned = thin_counts(counts, grp, tau, rng_thin)
        return thinned, grp, lab, src, tau

    # ---- calibration of lambda on the TV-0 positive arms, unweighted test only
    tv0 = [x for x in arms if x["kind"] == "prog" and abs(x["d_target"]) < 1e-9]
    cal_rows = []
    for li, lam in enumerate(float(v) for v in a.lambdas.split(",")):
        thinned, grp, lab, src, _ = assemble(tv0, lam, np.random.default_rng([a.seed, 7, li]))
        X = lognorm(thinned)
        is_ctrl = lab == CTRL
        masks = {x["arm"]: (lab == x["arm"]) for x in tv0}
        for name, tpr, fp in welch_tpr(X, is_ctrl, masks, prog_idx, engine):
            cal_rows.append(dict(lam=lam, arm=name, tpr=tpr, other_calls=fp))
    cal = pd.DataFrame(cal_rows)
    cal_mean = cal.groupby("lam").tpr.mean()
    lam_star = float(min(cal_mean.index, key=lambda l: (abs(cal_mean[l] - a.tpr_target), l)))
    print("[build] calibration (mean TPR at TV 0, unweighted s0 Welch):\n"
          + cal.to_string(index=False), flush=True)
    print(f"[build] lambda* = {lam_star} (target TPR {a.tpr_target})", flush=True)
    if a.calibrate_only:
        print(f"[build] calibrate-only: min_detect {a.min_detect}, penetrance {a.penetrance}; "
              f"mean TPR { {float(k): round(float(v), 3) for k, v in cal_mean.items()} }",
              flush=True)
        return

    # ---- full dataset with lambda*
    order = sorted(arms, key=lambda x: (x["d_target"], x["kind"], x["rep"]))
    thinned, grp, lab, src, tau = assemble(order, lam_star, np.random.default_rng([a.seed, 11]))
    X = lognorm(thinned)
    n = thinned.shape[0]
    arm_of = lab.astype(str)
    is_ctrl = arm_of == CTRL
    cell_names = np.empty(n, dtype=object)
    cell_names[is_ctrl] = names_c[src[is_ctrl]]
    cell_names[~is_ctrl] = [f"{names_c[s]}__{arm}"
                            for s, arm in zip(src[~is_ctrl], arm_of[~is_ctrl])]
    assert len(set(cell_names)) == n
    meta = {x["arm"]: x for x in arms}
    obs_out = pd.DataFrame(index=pd.Index(cell_names, name=None))
    obs_out[PERT] = pd.Categorical(arm_of)
    obs_out[GROUP_COL] = pd.Categorical(["cortical_neuronal"] * n)
    obs_out[SRC_CT] = pd.Categorical(sub[src])
    obs_out["source_obs_name"] = names_c[src]
    obs_out["arm_kind"] = pd.Categorical(np.where(
        is_ctrl, "control", [meta[x]["kind"] if x in meta else "control" for x in arm_of]))
    obs_out["tv"] = np.array([meta[x]["tv"] if x in meta else 0.0 for x in arm_of],
                             dtype=np.float64)
    obs_out["tv_signed"] = np.array([meta[x]["tv_signed"] if x in meta else 0.0 for x in arm_of],
                                    dtype=np.float64)
    obs_out["penetrant"] = grp == 1
    obs_out["guide_id"] = pd.Categorical(np.where(is_ctrl, "control_pool", "fake"))
    obs_out["umi_rank_z"] = np.zeros(n, dtype=np.float64)
    obs_out["train_split"] = pd.Categorical(["train"] * n)
    obs_out["ncounts"] = np.asarray(thinned.sum(axis=1)).ravel().astype(np.int64)
    out = ad.AnnData(X=X, obs=obs_out, var=pd.DataFrame(index=pd.Index(genes)))
    out.layers["counts"] = thinned.astype(np.int32)

    arms_df = pd.DataFrame(arms)
    arms_df["n_penetrant"] = [len(pen[x]) if x in pen else 0 for x in arms_df.arm]
    lib_bg = np.asarray(counts_c.sum(axis=1)).ravel()
    design = dict(
        source=a.input, source_md5=got, seed=a.seed, arm_size=a.arm_size, ctrl_frac=a.ctrl_frac,
        levels=levels, n_null=a.n_null, n_prog=a.n_prog, n_arms=len(arms), control_arm=nC,
        control_arm_mix=pC, donor_pool={k: len(v) for k, v in D_by_k.items()}, donor_reuse=reuse,
        deep_share=deep_share,
        programme=dict(n_genes=a.prog_genes, up=genes[up].tolist(), down=genes[down].tolist(),
                       lam=lam_star, penetrance=a.penetrance, n_penetrant=n_pen,
                       min_detect=a.min_detect, marker_max_log2_tried=a.marker_max_log2,
                       marker_max_log2=marker_thr, n_eligible=int(len(eligible))),
        calibration=dict(lambdas=a.lambdas, tpr_target=a.tpr_target,
                         mean_tpr={str(k): float(v) for k, v in cal_mean.items()}),
        x_check_max_abs=x_check,
        library_loss_background=float(1 - np.median(obs_out.ncounts[is_ctrl])
                                      / np.median(lib_bg[C_rows])),
        thin_source="pertscan b1cf595 src/pertscan/simulate/thin.py md5 3cc19c7d (vendored)",
    )
    out.uns["compshift_v2_design"] = json.dumps(design)

    os.makedirs(a.out_dir)
    h5 = os.path.join(a.out_dir, a.name + ".h5ad")
    out.write_h5ad(h5)
    arms_df.to_csv(os.path.join(a.out_dir, "arms.tsv"), sep="\t", index=False)
    pd.DataFrame(dict(obs_name=cell_names, arm=arm_of, sub_type=sub[src],
                      source_obs_name=names_c[src], penetrant=grp == 1)).to_csv(
        os.path.join(a.out_dir, "cells.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(dict(gene=np.concatenate([genes[up], genes[down]]),
                      direction=["up"] * len(up) + ["down"] * len(down),
                      log2fc=[lam_star] * len(up) + [-lam_star] * len(down),
                      detect=np.concatenate([detect[up], detect[down]]),
                      marker_log2=np.concatenate([marker[up], marker[down]]))).to_csv(
        os.path.join(a.out_dir, "programme.tsv"), sep="\t", index=False)
    cal.to_csv(os.path.join(a.out_dir, "calibration.tsv"), sep="\t", index=False)
    with open(os.path.join(a.out_dir, "design.json"), "w") as fh:
        json.dump(design, fh, indent=1)
    with open(os.path.join(a.out_dir, "MD5SUMS.txt"), "w") as fh:
        for f in sorted(os.listdir(a.out_dir)):
            if f != "MD5SUMS.txt":
                fh.write(f"{md5(os.path.join(a.out_dir, f))}  {f}\n")
    print(f"[build] wrote {h5}: {out.n_obs} cells x {out.n_vars} genes; {time.time() - t0:.0f} s",
          flush=True)
    print(open(os.path.join(a.out_dir, "MD5SUMS.txt")).read(), flush=True)


if __name__ == "__main__":
    main()
