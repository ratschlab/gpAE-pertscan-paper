"""The E-test on one pilot of the held-out pilot screens, at 50 and 100 PCs, and the replication of
each perturbation in the E-test's PC space (cluster).

E-test: scanpy PCA of the pilot cells (the evaluable perturbations and the pilot controls; scanpy
defaults, sc.pp.pca(adata, n_comps), as baselines/etest/reference_etest.py), then scPerturb's
statistic (squared Euclidean, sample-corrected) in its exact sufficient-statistic form (as
baselines/etest/sufficient_stat_etest.py), permutation p = max(1, exceedances) / runs (scPerturb's
convention) with uniformly random arm-size subsets of arm + controls, BH within the cell type over
all perturbations (true negatives included). edist_z = (E - null mean) / null SD breaks ties among
perturbations at the p floor (comparable across cell types, unlike E itself).

Held-out replication in the E-test's space (rep_pc<k>): the pilot's mean difference (perturbation -
controls) in the pilot PCA as a unit direction; held-out score per cell = projection of its
expression on that direction (loadings x direction), with the weight of the perturbation's own
target gene set to zero (_nt, _tn) or kept (kt_nt, sensitivity); one-sided permutation test, labels
shuffled within mouse, against the held-out controls (_nt) or against the held-out cells of the
true-negative perturbations, own arm excluded (_tn). The per-mouse permutation moments of _nt and _tn
go to etest_strata.npz for the mouse bootstrap of summarise.py.

Writes etest_pairs.tsv, etest_strata.npz and etest_meta.json into --out, which must not hold a
table yet; summarise.py reads them from <pairs>/etest/shi/<split>/<depth>/<005|052|151>/
(depth: eighth_a, eighth_b, shallow or deep).

    python -m analyses.heldout_pilot.run_etest --h5ad shi_005.h5ad --splits <splits dir> \\
        --split s1 --depth shallow --cell-type "005 L4-5 IT CTX Glut" \\
        --out <pairs>/etest/shi/s1/shallow/005 --n-jobs 16
"""
import argparse
import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests

from analyses.heldout_pilot import pilot_common as H

RUNS_DEFAULT = 100_000


def e_stat(sx, sy, qx, qy, n, m):
    dot = lambda a, b: np.einsum("...i,...i->...", a, b)  # noqa: E731
    return 2 * ((dot(sx, sx) - qx) / (n * (n - 1)) + (dot(sy, sy) - qy) / (m * (m - 1)) - 2 * dot(sx, sy) / (n * m))


def etest_arm(Zp, Zc, runs, seed):
    """Returns (E, exceedances, p, null mean, null SD)."""
    W = np.vstack([Zp, Zc]).astype(np.float64)
    W -= W.mean(0)
    n, m = len(Zp), len(Zc)
    P, d = n + m, W.shape[1]
    norms = np.einsum("ij,ij->i", W, W)
    total, totq = W.sum(0), norms.sum()
    sx, qx = W[:n].sum(0), norms[:n].sum()
    obs = float(e_stat(sx, total - sx, qx, totq - qx, n, m))
    rng = np.random.default_rng(seed)
    batch = int(max(50, min(2000, 2e7 // (n * d))))
    exceed, done, s1, s2 = 0, 0, 0.0, 0.0
    while done < runs:
        b = min(batch, runs - done)
        idx = np.argpartition(rng.random((b, P)), n - 1, axis=1)[:, :n]
        sxb = W[idx].sum(1)
        qxb = norms[idx].sum(1)
        v = e_stat(sxb, total - sxb, qxb, totq - qxb, n, m)
        exceed += int((v >= obs).sum())
        s1 += float(v.sum())
        s2 += float((v * v).sum())
        done += b
    mu = s1 / runs
    sd = float(np.sqrt(max(s2 / runs - mu * mu, 0.0)))
    return obs, exceed, max(1, exceed) / runs, mu, sd


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the cell type's object (prepare_shi.py)")
    ap.add_argument("--splits", required=True, help="folder of shi_universe.tsv and shi_mouse_roles.tsv")
    ap.add_argument("--split", required=True, choices=H.SPLITS)
    ap.add_argument("--depth", required=True, choices=list(H.DEPTHS))
    ap.add_argument("--cell-type", required=True, choices=H.PARTITIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--runs", type=int, default=RUNS_DEFAULT, help="permutations of the E-test")
    args = ap.parse_args()
    ds, split, depth, part, out, runs, n_jobs = H.DATASET, args.split, args.depth, args.cell_type, args.out, args.runs, args.n_jobs
    H.refuse_existing(f"{out}/etest_pairs.tsv")
    os.makedirs(out, exist_ok=True)
    import scanpy as sc
    u = H.universe(args.splits)
    X, o, genes = H.load_partition(args.h5ad, part, u)
    role = H.roles(args.splits, split, o)
    ev = H.evaluable(u, part, o, role, depth)
    ev = ev[ev.evaluable].reset_index(drop=True)
    arms = list(ev.arm)
    tn_arms = set(u.loc[(u.partition == part) & u.tn, "arm"])
    ctrl = H.CTRL
    is_ctrl = o.is_ctrl.values
    pil = role.isin(H.DEPTHS[depth]).values & (is_ctrl | o.pert.isin(set(arms)).values)
    val = role.eq("V").values & (is_ctrl | o.pert.isin(set(arms) | tn_arms).values)
    strata_names, st_code = H.strata_codes(o, role)
    a = ad.AnnData(X=X[pil], var=pd.DataFrame(index=genes))
    assert "highly_variable" not in a.var.columns
    lab_p = o.pert.values[pil]
    rows_v = np.where(val)[0]
    Xv = X[rows_v]
    lab_v = o.pert.values[rows_v]
    s_v = st_code[rows_v]
    gidx = {g: i for i, g in enumerate(genes)}
    tcols = sorted({gidx[a_] for a_ in arms if a_ in gidx})            # own-target columns, extracted once
    tpos = {c: j for j, c in enumerate(tcols)}
    XvT = Xv[:, tcols].tocsc()
    H.log(f"{ds} {split} {depth} {part}: pilot {a.n_obs} cells, {len(arms)} arms, {int((lab_p == ctrl).sum())} pilot / "
          f"{int((lab_v == ctrl).sum())} held-out controls, {int(np.isin(lab_v, list(tn_arms)).sum())} held-out "
          f"true-negative cells; runs {runs}")
    res = ev[["arm", "tn", "n_pilot", "n_val"]].copy()
    xmean = np.asarray(a.X.mean(0)).ravel().astype(np.float64)
    dv = {}
    for k in (50, 100):
        sc.pp.pca(a, n_comps=k)   # overwrites obsm/varm of the previous k; X is not modified
        Z = np.asarray(a.obsm["X_pca"], dtype=np.float64)
        PCs = np.asarray(a.varm["PCs"], dtype=np.float64)
        chk = np.asarray(a.X[:50].todense(), dtype=np.float64) - xmean
        err = float(np.abs(chk @ PCs - Z[:50]).max() / max(1e-12, np.abs(Z[:50]).max()))
        H.log(f"PCA {k}: projection check rel err {err:.2e}; params {a.uns['pca'].get('params', {})}")
        assert err < 1e-3, err
        Zc = Z[lab_p == ctrl]
        jobs = [delayed(etest_arm)(Z[lab_p == arm], Zc, runs, H.seed_of("ET", ds, split, depth, part, arm)) for arm in arms]
        # a fork-based pool: the workers inherit their semaphores (loky respawns idle workers by
        # semaphore name, which fails when /dev/shm is cleaned during a long run)
        out_k = Parallel(n_jobs=n_jobs, backend="multiprocessing", verbose=0)(jobs)
        res[f"edist_{k}"] = [r[0] for r in out_k]
        res[f"exceed_{k}"] = [r[1] for r in out_k]
        res[f"p_{k}"] = [r[2] for r in out_k]
        res[f"edist_z_{k}"] = [(r[0] - r[3]) / r[4] if r[4] > 0 else np.nan for r in out_k]
        res[f"q_{k}"] = multipletests(res[f"p_{k}"].values, method="fdr_bh")[1]
        H.log(f"E-test {k} PCs: {int((res[f'q_{k}'] < .05).sum())} BH calls "
              f"({int(((res[f'q_{k}'] < .05) & res.tn).sum())} true negatives)")
        # held-out replication in the E-test's own space
        Zv = np.asarray(Xv @ PCs)                          # held-out cells in pilot PC coordinates (uncentered)
        mu_c = Zc.mean(0)
        is_c = lab_v == ctrl
        is_t = np.isin(lab_v, list(tn_arms))
        D = {r: np.zeros((len(arms), len(strata_names))) for r in ("nt", "tn")}
        V = {r: np.zeros((len(arms), len(strata_names))) for r in ("nt", "tn")}
        cols = {c: [] for c in ("nt_diff", "nt_p", "nt_pwelch", "kt_nt_p", "tn_diff", "tn_p")}
        for i, arm in enumerate(arms):
            d = Z[lab_p == arm].mean(0) - mu_c
            dh = d / np.linalg.norm(d)
            proj = Zv @ dh
            tgt = gidx.get(arm)
            if tgt is not None:
                w_t = float(PCs[tgt] @ dh)
                x_t = XvT[:, tpos[tgt]].toarray().ravel()
                proj_nt = proj - w_t * x_t
            else:
                proj_nt = proj
            is_a = lab_v == arm
            seed = H.seed_of("PC", k, ds, split, depth, part, arm)
            sel = is_a | is_c
            dd, p, pw = H.perm_test_mean_diff(proj_nt[sel], is_a[sel], s_v[sel], seed=seed)
            D["nt"][i], V["nt"][i] = H.strat_DV(proj_nt[sel], is_a[sel], s_v[sel], len(strata_names))
            _, pk, _ = H.perm_test_mean_diff(proj[sel], is_a[sel], s_v[sel], seed=seed + 1)
            sel2 = is_a | (is_t & (lab_v != arm))
            dd2, p2, _ = H.perm_test_mean_diff(proj_nt[sel2], is_a[sel2], s_v[sel2], n_perm=H.N_PERM_TNREF,
                                               seed=seed + 2)
            D["tn"][i], V["tn"][i] = H.strat_DV(proj_nt[sel2], is_a[sel2], s_v[sel2], len(strata_names))
            for c, v in (("nt_diff", dd), ("nt_p", p), ("nt_pwelch", pw), ("kt_nt_p", pk), ("tn_diff", dd2), ("tn_p", p2)):
                cols[c].append(v)
        for c, v in cols.items():
            res[f"rep_pc{k}_{c}"] = v
        for r in D:
            dv[f"pc{k}_{r}_D"], dv[f"pc{k}_{r}_V"] = D[r].astype(np.float32), V[r].astype(np.float32)
        tg = ~res.tn
        H.log(f"PC{k} replication, targeting: {int((res.loc[tg, f'rep_pc{k}_nt_p'] < .05).sum())}/{int(tg.sum())} "
              f"(target kept {int((res.loc[tg, f'rep_pc{k}_kt_nt_p'] < .05).sum())}, true-negative reference "
              f"{int((res.loc[tg, f'rep_pc{k}_tn_p'] < .05).sum())}); true negatives "
              f"{int((res.loc[~tg, f'rep_pc{k}_nt_p'] < .05).sum())}/{int((~tg).sum())}")
    for c, v in (("partition", part), ("depth", depth), ("split", split), ("dataset", ds)):
        res.insert(0, c, v)
    res.to_csv(f"{out}/etest_pairs.tsv", sep="\t", index=False, float_format="%.6g")
    np.savez_compressed(f"{out}/etest_strata.npz", strata=strata_names.astype(str), arms=np.array(arms, dtype=str), **dv)
    meta = dict(dataset=ds, split=split, depth=depth, partition=part, runs=runs, n_pilot_cells=int(a.n_obs),
                n_arms=len(arms), pca="sc.pp.pca(adata, n_comps=k), scanpy defaults",
                **H.provenance([args.h5ad, __file__, H.__file__] + H.split_files(args.splits)))
    json.dump(meta, open(f"{out}/etest_meta.json", "w"), indent=2, default=str)
    H.log("done")


if __name__ == "__main__":
    main()
