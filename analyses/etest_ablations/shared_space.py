"""The shared-space ablation inside pertscan's permutation and SAM framework (Extended Data Fig. 2a,
2b): one Shi cell type per job (--mode shi), the three Santinha cell types in one job
(--mode santinha), or the partitions of prepare_partitions.py (--mode prep: Frangieh, Replogle
essential).

Metrics per (cell type, perturbation, replicate), all on the same permutations:
  energy_pca50 / l2_pca50          shared 50-PC space, own target kept
  energy_pca100 / l2_pca100        shared 100-PC space, own target kept
  energy_pca100_tx / l2_pca100_tx  100 PCs refitted with the exclusion set deleted (the own target;
                                   Replogle essential also its listed CRISPRi neighbours)
  Santinha only: l2 / l2_tx        pertscan's top-100 l2 without gene-level s0, own target kept /
                                   blocked, as an anchor to pertscan's Santinha labels
Then pertscan.stats.compute_sam_fdr (s0 at the 5th percentile) per metric.

Permutations: --shuffle pertscan uses pertscan's shuffle_pert_labels_within_ct with seeds 1..R;
--shuffle original (for Santinha) uses np.random.seed(rep) and a within-cell-type shuffle of the
whole matrix. Replicate 1 is the observed labelling. Exclusion set per perturbation: the own
target by exact name (or --target-alias), with --exclude-genes-tsv rows added through
pertscan.exclusions. One gene: the fast Rayleigh-Ritz basis; two or more: a direct eigh of the
covariance with the whole set deleted.

    python -m analyses.etest_ablations.shared_space --mode santinha \
        --h5ad SantinhaPlatt2023_strict.h5ad --shuffle original --out spca/santinha
"""
import argparse
import json
import os
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pertscan.distances import l2_centroid_on_means
from pertscan.features import de_top_n_genes
from pertscan.permute import shuffle_pert_labels_within_ct
from pertscan.stats import compute_sam_fdr, grouped_mean_std_fast

# noqa: E402
from analyses.etest_ablations.shared_space_core import (_mean_pairwise, basis_residual,
                                                        basis_residual_set,
                            control_subsample, covariance_eigh, energy_v, excluded_basis,
                            excluded_basis_exact, excluded_basis_exact_set, max_principal_angle,
                            perm_index)

N_CELLS = "full_data"


def slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- inputs

def load_shi(prep, ct):
    s = slug(ct)
    X = np.load(f"{prep}/X_{s}.npy")
    obs = pd.read_csv(f"{prep}/obs_{s}.tsv.gz", sep="\t")
    genes = pd.read_csv(f"{prep}/genes.tsv", sep="\t", header=None)[0].astype(str).values
    return X, obs["cell_type"].astype(str).values, obs["perturbation"].astype(str).values, genes


def load_santinha_original(h5ad, ct_col="cell_types_broad", pert_col="perturbation",
                           cts=("Interneurons", "Deep_layer_neurons", "Supp_layer_neurons"),
                           min_cells=75):
    """X, labels and genes of the Santinha object, filtered and densified as the original Santinha
    script did (significance_testing_distance_fast.py, not in this repository)."""
    import anndata as ad
    import scipy.sparse as sp
    adata = ad.read_h5ad(h5ad)
    o = adata.obs[pert_col]
    mask = (o.notna() & (o != "NaN") & (o != "unassigned") & (o != "multiple")
            & (~o.str.contains(r"\+", na=False)))
    adf = adata[mask].copy()
    perts = adf.obs[pert_col].unique().tolist()
    vc = adf.obs[pert_col].value_counts()
    perts = [p for p in perts if vc[p] >= min_cells]
    m2 = adf.obs[pert_col].isin(perts) & adf.obs[ct_col].isin(list(cts))
    sub = adf[m2.values]
    gc = sub.obs.groupby([ct_col, pert_col]).size()
    valid = gc[gc >= min_cells].index
    combos = pd.Series(list(zip(sub.obs[ct_col], sub.obs[pert_col])), index=sub.obs.index)
    sub = sub[combos.isin(valid).values]
    X = sub.X.toarray() if sp.issparse(sub.X) else np.asarray(sub.X)
    X = np.ascontiguousarray(X, dtype=np.float32)
    lab = pd.DataFrame({pert_col: sub.obs[pert_col].values, ct_col: sub.obs[ct_col].values},
                       index=sub.obs.index)
    return X, lab, np.asarray(sub.var_names).astype(str)


def original_label_draws(lab, ct_col, pert_col, n_reps):
    """Yield (rep, labels as str array): rep 1 is the observed labelling, each later rep a
    within-cell-type shuffle of it after np.random.seed(rep)."""
    warnings.simplefilter("ignore", FutureWarning)      # pandas' observed=False notice, x1000
    orig = lab[pert_col].copy()
    yield 1, orig.astype(str).values
    for seed in range(2, n_reps + 1):
        lab[pert_col] = orig.copy()
        np.random.seed(seed)
        lab[pert_col] = lab.groupby(ct_col)[pert_col].transform(
            lambda s: np.random.permutation(s.values))
        yield seed, lab[pert_col].astype(str).values
    lab[pert_col] = orig


# --------------------------------------------------------------------------- one cell type

class CellType:
    def __init__(self, name, X, pert, genes, ctrl, codes_by_rep, R, a):
        self.name, self.X, self.genes, self.a, self.R = name, X, genes, a, R
        self.group_names, self.codes = np.unique(pert, return_inverse=True)
        self.ctrl = int(np.nonzero(self.group_names == ctrl)[0][0])
        self.arms = np.array([g for g in range(len(self.group_names)) if g != self.ctrl])
        self.order, self.bounds = perm_index(codes_by_rep, len(self.group_names), R, X.shape[0])
        assert np.array_equal(np.sort(self.order[0][self.bounds[0][self.ctrl]:self.bounds[0][
                self.ctrl + 1]]),
                              np.nonzero(self.codes
                                         == self.ctrl)[0]), "rep 1 must be the observed labelling"
        self.gpos = {g: i for i, g in enumerate(genes)}
        self.alias = dict(kv.split("=") for kv in (a.target_alias or []))
        # per-arm exclusion set = own target | listed genes (pertscan's mask)
        self.listed = {}
        if getattr(a, "exclude_genes_tsv", None):
            from pertscan.exclusions import add_listed_genes, normalize_exclude_genes
            ex = normalize_exclude_genes(a.exclude_genes_tsv)
            out, rep = add_listed_genes(None, [str(x) for x in self.group_names], self.ctrl,
                                        [str(x) for x in genes], ex, name)
            self.listed = {int(k): np.asarray(v, dtype=np.int64) for k, v in (out or {}).items()}
            self.listed_report = rep
            log(f"[{name}] exclude_genes: {rep}")

    def target(self, name):
        """var index of an arm's own gene: exact label match (pertscan's rule), or
        --target-alias."""
        return self.gpos.get(self.alias.get(name, name))

    def target_set(self, g):
        """Sorted var indices deleted for group g: own target (if measured) | listed genes."""
        t = self.target(str(self.group_names[g]))
        s = set() if t is None else {int(t)}
        s |= {int(x) for x in self.listed.get(int(g), ())}
        return np.array(sorted(s), dtype=np.int64)

    def cells(self, r, g):
        o, b = self.order[r], self.bounds[r]
        return o[b[g]:b[g + 1]]

    def controls(self, r):
        cidx = self.cells(r, self.ctrl)
        csub = control_subsample(cidx, np.random.RandomState(r + 1), self.a.max_ctrl)
        return cidx, csub


def run_inclusive(ct, Z, klist, n_workers, reps=None):
    """Shared bases: per replicate, one control term per dimension, then every arm.

    ``reps`` (0-based replicate indices) restricts the pass to a chunk; columns follow ``reps``.
    """
    reps = list(range(ct.R)) if reps is None else list(reps)
    def one(r):
        cidx, csub = ct.controls(r)
        out = {}
        for k in klist:
            Zcf = Z[cidx, :k].astype(np.float64)
            mc = Zcf.mean(0)
            Zc = Zcf if csub is cidx else Z[csub, :k].astype(np.float64)
            dcc = _mean_pairwise(Zc)
            e = np.empty(ct.arms.size)
            l2 = np.empty(ct.arms.size)
            for j, g in enumerate(ct.arms):
                Zp = Z[ct.cells(r, g), :k].astype(np.float64)
                e[j] = energy_v(Zp, Zc, dcc)
                l2[j] = float(np.linalg.norm(Zp.mean(0) - mc))
            out[k] = (e, l2)
        return r, out
    col = {r: i for i, r in enumerate(reps)}
    res = {k: (np.empty((ct.arms.size, len(reps))), np.empty((ct.arms.size, len(reps))))
           for k in klist}
    with ThreadPoolExecutor(n_workers) as ex:
        for i, (r, out) in enumerate(ex.map(one, reps)):
            for k in klist:
                res[k][0][:, col[r]], res[k][1][:, col[r]] = out[k]
            if i % 100 == 0:
                log(f"  [{ct.name}] inclusive rep {i + 1}/{len(reps)}")
    return res


def run_excluded(ct, U, lam, C, mu, kx, n_workers, arms=None):
    """Per arm: refit the top-kx basis without the arm's own gene, project, run all replicates.

    ``arms`` (positions in ``ct.arms``) restricts the pass to a chunk; rows follow ``arms``.
    """
    X = ct.X
    arms = list(range(ct.arms.size)) if arms is None else list(arms)
    row = {j: i for i, j in enumerate(arms)}
    def one(j):
        g = ct.arms[j]
        name = str(ct.group_names[g])
        t = ct.target(name)
        S = ct.target_set(g)
        info = {"perturbation": name, "target_present": t is not None, "n_excluded": int(S.size),
                "excluded_genes": ";".join(str(ct.genes[i]) for i in S)}
        t0 = time.time()
        if S.size == 0:
            W = U[:, :kx]
        elif S.size == 1:
            t = int(S[0])           # == the own target unless only a listed gene is measured
            W, ev, inf = excluded_basis(U, lam, t, kx)
            info.update(inf)
            info.update({"method": "fast", "target_index": int(t),
                         "target_share_top_k": float(np.sum(U[t, :kx] ** 2)),
                         "residual_rel": basis_residual(C, W, ev, t) / float(ev[0]),
                         "interlace_ok": bool(np.all(ev <= lam[:kx] * (1 + 1e-10))
                                              and np.all(ev >= lam[1:kx + 1] * (1 - 1e-10))),
                         "angle_to_inclusive": max_principal_angle(U[:, :kx], W),
                         "eig_1": float(ev[0]), "eig_k": float(ev[-1])})
        else:
            s = int(S.size)
            W, ev = excluded_basis_exact_set(C, S, kx)
            info.update({"method": "exact_set", "target_index": np.nan,
                         "target_share_top_k": float(np.sum(U[S, :kx] ** 2)),
                         "residual_rel": basis_residual_set(C, W, ev, S) / float(ev[0]),
                         # Cauchy interlacing for a principal submatrix of order G - s
                         "interlace_ok": bool(np.all(ev <= lam[:kx] * (1 + 1e-10))
                                              and np.all(ev >= lam[s:kx + s] * (1 - 1e-10))),
                         "angle_to_inclusive": max_principal_angle(U[:, :kx], W),
                         "rows_S_zero": bool(np.all(W[S] == 0.0)),
                         "eig_1": float(ev[0]), "eig_k": float(ev[-1])})
        Wf = np.ascontiguousarray(W, dtype=np.float32)
        Z = X @ Wf
        Z -= (mu @ W).astype(np.float32)
        info["basis_seconds"] = round(time.time() - t0, 2)
        e = np.empty(ct.R)
        l2 = np.empty(ct.R)
        for r in range(ct.R):
            cidx, csub = ct.controls(r)
            Zcf = Z[cidx].astype(np.float64)
            Zc = Zcf if csub is cidx else Z[csub].astype(np.float64)
            Zp = Z[ct.cells(r, g)].astype(np.float64)
            e[r] = energy_v(Zp, Zc)
            l2[r] = float(np.linalg.norm(Zp.mean(0) - Zcf.mean(0)))
        info["arm_seconds"] = round(time.time() - t0, 2)
        return j, e, l2, info
    E = np.empty((len(arms), ct.R))
    L = np.empty((len(arms), ct.R))
    infos = [None] * len(arms)
    with ThreadPoolExecutor(n_workers) as ex:
        for i, (j, e, l2, info) in enumerate(ex.map(one, arms)):
            E[row[j]], L[row[j]], infos[row[j]] = e, l2, info
            if i % 50 == 0:
                log(f"  [{ct.name}] excluded arm {i + 1}/{len(arms)} ({info['arm_seconds']}s)")
    return E, L, pd.DataFrame(infos)


def run_topn_l2(ct, n_workers, gene_s0):
    """PertScan's top-100 L2 on the same draws, target kept and target blocked (Santinha anchor)."""
    X64 = ct.X.astype(np.float64)
    X2 = (ct.X * ct.X).astype(np.float64)
    blocked = {g: np.array([ct.target(str(ct.group_names[g]))]) for g in ct.arms
               if ct.target(str(ct.group_names[g])) is not None}
    def one(r):
        codes = np.empty(ct.X.shape[0], dtype=np.int64)
        o, b = ct.order[r], ct.bounds[r]
        for g in range(len(ct.group_names)):
            codes[o[b[g]:b[g + 1]]] = g
        mean, std, counts = grouped_mean_std_fast(X64, X2, codes, len(ct.group_names))
        out = []
        for blk in (None, blocked):
            top = de_top_n_genes(mean, std, counts, ct.ctrl, 100, gene_s0, blocked=blk)
            out.append(np.array([l2_centroid_on_means(mean, ct.ctrl, g, top[g]) for g in ct.arms]))
        return r, out
    K = np.empty((ct.arms.size, ct.R))
    D = np.empty((ct.arms.size, ct.R))
    with ThreadPoolExecutor(n_workers) as ex:
        for r, (k_, d_) in ex.map(one, range(ct.R)):
            K[:, r], D[:, r] = k_, d_
    return K, D, len(blocked)


def validate(ct, U, lam, C, mu, kx, diag, n_val, rng):
    """Direct eigh of the deleted covariance for a few arms (largest target share, median,
    random)."""
    d = diag[diag.target_present].copy()
    if "n_excluded" in d.columns:           # only single-gene arms take the fast path
        d = d[d.n_excluded == 1]
    if d.empty:
        return pd.DataFrame()
    picks = list(d.sort_values("target_share_top_k", ascending=False).index[:max(1, n_val - 2)])
    picks.append(d.index[np.argsort(d.target_share_top_k.values)[len(d) // 2]])
    picks.append(rng.choice(d.index))
    rows = []
    for j in dict.fromkeys(picks):
        t = int(d.loc[j, "target_index"])
        W, ev, _ = excluded_basis(U, lam, t, kx)
        We, eve = excluded_basis_exact(C, t, kx)
        g = ct.arms[j]
        cidx, csub = ct.controls(0)
        vals = {}
        for tag, B in (("fast", W), ("exact", We)):
            Z = (ct.X @ B.astype(np.float32)) - (mu @ B).astype(np.float32)
            Zp = Z[ct.cells(0, g)].astype(np.float64)
            Zc = Z[csub].astype(np.float64)
            vals[f"energy_obs_{tag}"] = energy_v(Zp, Zc)
            vals[f"l2_obs_{tag}"] = float(np.linalg.norm(Zp.mean(0)
                                                         - Z[cidx].astype(np.float64).mean(0)))
        rows.append({"perturbation": str(ct.group_names[g]), "target_share_top_k": d.loc[j,
                "target_share_top_k"],
                     "max_angle_fast_vs_exact": max_principal_angle(W, We),
                     "max_rel_eig_diff": float(np.abs(ev - eve).max() / eve[0]), **vals})
    return pd.DataFrame(rows)


def dcor_check(ct, Z, n, rng):
    """dcor.energy_distance vs energy_v on a few observed arms."""
    import dcor
    rows = []
    cidx, csub = ct.controls(0)
    for g in rng.choice(ct.arms, size=min(n, ct.arms.size), replace=False):
        Zp, Zc = Z[ct.cells(0, g), :50], Z[csub, :50]
        a, b = float(dcor.energy_distance(Zp, Zc)), energy_v(Zp, Zc)
        rows.append({"perturbation": str(ct.group_names[g]), "dcor": a, "ours": b,
                     "rel_diff": abs(a - b) / abs(a)})
    return pd.DataFrame(rows)


def to_long(ct, metrics):
    rep = np.tile(np.arange(1, ct.R + 1), ct.arms.size)
    df = pd.DataFrame({"n_cells": N_CELLS, "cell_type": ct.name,
                       "perturbation": np.repeat(ct.group_names[ct.arms].astype(str), ct.R),
                       "rep": rep})
    for m, arr in metrics.items():
        df[m] = arr.reshape(-1)
    return df


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["shi", "santinha", "prep"], required=True)
    ap.add_argument("--control", default="Non_target",
                    help="prep mode: the control label (shi mode keeps 'Non_target')")
    ap.add_argument("--exclude-genes-tsv", default=None,
                    help="the label run's per-perturbation exclusion list (pertscan format)")
    ap.add_argument("--prep",
                    help="shi: prepare_shi.py output dir; prep: prepare_partitions.py output dir")
    ap.add_argument("--ct", help="shi: literal cell-type label")
    ap.add_argument("--h5ad", help="santinha: SantinhaPlatt2023_strict.h5ad")
    ap.add_argument("--shuffle", choices=["pertscan", "original"], required=True)
    ap.add_argument("--n-reps", type=int, default=1000)
    ap.add_argument("--k-incl", default="50,100")
    ap.add_argument("--k-excl", type=int, default=100)
    ap.add_argument("--max-ctrl", type=int, default=1000)
    ap.add_argument("--s0-percentile", type=float, default=5)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--n-validate", type=int, default=3)
    ap.add_argument("--target-alias", nargs="*", default=None,
                    help="PERT=GENE pairs for arms whose label is an old symbol of a measured gene "
                         "(sensitivity only; the labels match exact names)")
    ap.add_argument("--stage", choices=["all", "eig", "chunk", "merge"], default="all",
                    help="shi only: eig = save the covariance eigendecomposition; chunk = one "
                         "slice "
                         "of replicates (shared bases) and of arms (excluded bases); merge = "
                         "assemble "
                         "the chunks and finish exactly as 'all' does")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--n-chunks", type=int, default=1)
    ap.add_argument("--work",
                    help="staged runs: directory holding the eigendecomposition and chunks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    staged = a.stage != "all"
    assert not staged or (a.mode in ("shi", "prep")
                          and a.work), "staged runs need --mode shi/prep and --work"
    guard = {"all": f"{a.out}/sam_fdr_df.tsv", "merge": f"{a.out}/sam_fdr_df.tsv",
             "eig": f"{a.work}/U.npy",
             "chunk": f"{a.work}/chunk_{a.chunk}_of_{a.n_chunks}.npz"}[a.stage]
    if os.path.exists(guard):
        raise SystemExit(f"refusing to overwrite {guard}")
    os.makedirs(a.out, exist_ok=True)
    if staged:
        os.makedirs(a.work, exist_ok=True)
    klist = [int(k) for k in a.k_incl.split(",")]
    kmax = max(klist + [a.k_excl])
    rng = np.random.default_rng(20261030)
    meta = {"args": vars(a), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    T0 = time.time()

    if a.stage == "eig":
        X = load_shi(a.prep, a.ct)[0]
        with threadpool_limits(a.n_workers):
            mu, lam, U, C = covariance_eigh(X)
        for nm, arr in (("mu", mu), ("lam", lam), ("U", U), ("C", C)):
            np.save(f"{a.work}/{nm}.npy", arr)
        log(
                f"[{a.ct}] eig saved ({time.time() - T0:.0f}s); 1/50/100/101: {lam[0]:.4g} "
                f"{lam[49]:.4g} "
            f"{lam[99]:.4g} {lam[100]:.4g}")
        return

    # ---- inputs + permutation codes per cell type
    cts = []
    if a.mode == "prep":                                # any partition of prepare_partitions.py
        X, ctv, pert, genes = load_shi(a.prep, a.ct)
        assert set(ctv) == {a.ct}
        names, codes = np.unique(pert, return_inverse=True)
        codes = codes.astype(np.int32)                  # as pertscan's driver hands them over
        ctrl = int(np.nonzero(names == a.control)[0][0])
        draws = (codes if s == 1 else shuffle_pert_labels_within_ct(codes, s, ctrl, True)
                 for s in range(1, a.n_reps + 1))
        cts.append(CellType(a.ct, X, pert, genes, a.control, draws, a.n_reps, a))
        meta["n_cells"] = int(X.shape[0])
    elif a.mode == "shi":
        X, ctv, pert, genes = load_shi(a.prep, a.ct)
        assert set(ctv) == {a.ct}
        names, codes = np.unique(pert, return_inverse=True)
        codes = codes.astype(np.int32)                  # as pertscan's driver hands them over
        ctrl = int(np.nonzero(names == "Non_target")[0][0])
        draws = (codes if s == 1 else shuffle_pert_labels_within_ct(codes, s, ctrl, True)
                 for s in range(1, a.n_reps + 1))
        cts.append(CellType(a.ct, X, pert, genes, "Non_target", draws, a.n_reps, a))
        meta["n_cells"] = int(X.shape[0])
    else:
        X, lab, genes = load_santinha_original(a.h5ad)
        ct_col, pert_col = "cell_types_broad", "perturbation"
        ctv = lab[ct_col].astype(str).values
        pert0 = lab[pert_col].astype(str).values
        rows = {c: np.nonzero(ctv == c)[0] for c in pd.unique(ctv)}
        names = {c: np.unique(pert0[r]) for c, r in rows.items()}
        draws = {c: [] for c in rows}
        for rep, labels in original_label_draws(lab, ct_col, pert_col, a.n_reps):
            for c, r in rows.items():
                cd = np.searchsorted(names[c], labels[r])
                assert np.array_equal(names[c][cd], labels[r]), (rep, c)
                draws[c].append(cd)
        for c, r in rows.items():
            cts.append(CellType(c, np.ascontiguousarray(X[r]), pert0[r], genes, "control",
                                draws[c], a.n_reps, a))
        meta["n_cells"] = {c: int(r.size) for c, r in rows.items()}
        meta["ct_order_in_X_norm"] = list(rows)
    log(f"inputs ready: {[(c.name, c.X.shape, c.arms.size) for c in cts]}")

    all_long, all_diag, all_val, all_dc = [], [], [], []
    with threadpool_limits(1):
        for ct in cts:
            with threadpool_limits(a.n_workers):
                if staged:
                    mu, lam, U, C = (np.load(f"{a.work}/{nm}.npy") for nm in ("mu", "lam", "U",
                            "C"))
                    log(f"[{ct.name}] eigendecomposition loaded from {a.work}")
                else:
                    log(f"[{ct.name}] covariance + eigh ...")
                    mu, lam, U, C = covariance_eigh(ct.X)
                Z = (ct.X @ np.ascontiguousarray(U[:, :kmax], dtype=np.float32)) \
                    - (mu @ U[:, :kmax]).astype(np.float32)
            log(
                    f"[{ct.name}] eig 1/50/100/101: {lam[0]:.4g} {lam[49]:.4g} {lam[99]:.4g} "
                    f"{lam[100]:.4g}; "
                f"explained by 50/100: {lam[:50].sum() / lam.sum():.3f} "
                f"{lam[:100].sum() / lam.sum():.3f}")
            n_sub = sum(ct.cells(r, ct.ctrl).size > a.max_ctrl for r in range(ct.R))
            log(
                    f"[{ct.name}] control cells {ct.cells(0, ct.ctrl).size}; reps needing a "
                    f"control subsample: {n_sub}")

            if a.stage == "chunk":
                reps = np.array_split(np.arange(ct.R), a.n_chunks)[a.chunk]
                arms = np.array_split(np.arange(ct.arms.size), a.n_chunks)[a.chunk]
                t1 = time.time()
                inc = run_inclusive(ct, Z, klist, a.n_workers, reps=reps)
                log(
                        f"[{ct.name}] chunk {a.chunk}: inclusive reps {reps[0]}..{reps[-1]} done "
                        f"({time.time() - t1:.0f}s)")
                t1 = time.time()
                E, L, diag = run_excluded(ct, U, lam, C, mu, a.k_excl, a.n_workers, arms=arms)
                log(
                        f"[{ct.name}] chunk {a.chunk}: excluded arms {arms[0]}..{arms[-1]} done "
                        f"({time.time() - t1:.0f}s)")
                diag.insert(0, "cell_type", ct.name)
                diag["n_pert_cells"] = [ct.cells(0, g).size for g in ct.arms[arms]]
                diag.insert(1, "arm_pos", arms)
                diag.to_csv(f"{a.work}/chunk_{a.chunk}_of_{a.n_chunks}_diag.tsv", sep="\t",
                            index=False)
                np.savez(f"{a.work}/chunk_{a.chunk}_of_{a.n_chunks}.npz", reps=reps, arms=arms,
                         **{f"energy_pca{k}": inc[k][0] for k in klist},
                         **{f"l2_pca{k}": inc[k][1] for k in klist},
                         **{f"energy_pca{a.k_excl}_tx": E, f"l2_pca{a.k_excl}_tx": L})
                log(f"[{ct.name}] chunk {a.chunk} saved ({time.time() - T0:.0f}s)")
                return

            metrics = {}
            if a.stage == "merge":
                for k in klist:
                    metrics[f"energy_pca{k}"] = np.full((ct.arms.size, ct.R), np.nan)
                    metrics[f"l2_pca{k}"] = np.full((ct.arms.size, ct.R), np.nan)
                for m in (f"energy_pca{a.k_excl}_tx", f"l2_pca{a.k_excl}_tx"):
                    metrics[m] = np.full((ct.arms.size, ct.R), np.nan)
                diags = []
                for i in range(a.n_chunks):
                    z = np.load(f"{a.work}/chunk_{i}_of_{a.n_chunks}.npz")
                    for k in klist:
                        metrics[f"energy_pca{k}"][:, z["reps"]] = z[f"energy_pca{k}"]
                        metrics[f"l2_pca{k}"][:, z["reps"]] = z[f"l2_pca{k}"]
                    for m in (f"energy_pca{a.k_excl}_tx", f"l2_pca{a.k_excl}_tx"):
                        metrics[m][z["arms"]] = z[m]
                    diags.append(pd.read_csv(f"{a.work}/chunk_{i}_of_{a.n_chunks}_diag.tsv",
                                             sep="\t"))
                missing = {m: int(np.isnan(v).sum()) for m, v in metrics.items()}
                assert not any(missing.values()), f"incomplete chunks: {missing}"
                diag = pd.concat(diags, ignore_index=True).sort_values("arm_pos")
                assert diag.arm_pos.tolist() == list(range(ct.arms.size))
                diag = diag.drop(columns="arm_pos").reset_index(drop=True)
                assert diag.perturbation.tolist() == list(ct.group_names[ct.arms].astype(str))
                log(f"[{ct.name}] merged {a.n_chunks} chunks; max residual_rel "
                    f"{diag.get('residual_rel', pd.Series([np.nan])).max():.2e}")
            else:
                t1 = time.time()
                inc = run_inclusive(ct, Z, klist, a.n_workers)
                for k in klist:
                    metrics[f"energy_pca{k}"], metrics[f"l2_pca{k}"] = inc[k]
                log(f"[{ct.name}] inclusive done ({time.time() - t1:.0f}s)")
                t1 = time.time()
                E, L, diag = run_excluded(ct, U, lam, C, mu, a.k_excl, a.n_workers)
                metrics[f"energy_pca{a.k_excl}_tx"], metrics[f"l2_pca{a.k_excl}_tx"] = E, L
                log(f"[{ct.name}] excluded done ({time.time() - t1:.0f}s); max residual_rel "
                    f"{diag.get('residual_rel', pd.Series([np.nan])).max():.2e}")
                diag.insert(0, "cell_type", ct.name)
                diag["n_pert_cells"] = [ct.cells(0, g).size for g in ct.arms]
            if a.mode == "santinha":
                K, D, nb = run_topn_l2(ct, a.n_workers, None)
                metrics["l2"], metrics["l2_tx"] = K, D
                log(f"[{ct.name}] top-100 L2 keep/drop done ({nb} arms with a blockable target)")
            all_diag.append(diag)
            with threadpool_limits(a.n_workers):
                val = validate(ct, U, lam, C, mu, a.k_excl, diag, a.n_validate, rng)
            val.insert(0, "cell_type", ct.name)
            all_val.append(val)
            dc = dcor_check(ct, Z, 3, rng)
            dc.insert(0, "cell_type", ct.name)
            all_dc.append(dc)
            np.savez_compressed(f"{a.out}/null_arrays_{slug(ct.name)}.npz",
                                perturbation=ct.group_names[ct.arms].astype(str),
                                eig=lam[:kmax + 1], **metrics)
            all_long.append(to_long(ct, metrics))
            del U, C, Z

    master = pd.concat(all_long, ignore_index=True)
    mets = [c for c in master.columns if c not in ("n_cells", "cell_type", "perturbation", "rep")]
    sam, s0 = compute_sam_fdr(master, metrics=mets, s0_percentile=a.s0_percentile,
                              partition_col="cell_type")
    sam.to_csv(f"{a.out}/sam_fdr_df.tsv", sep="\t", index=False)
    pd.concat(all_diag, ignore_index=True).to_csv(f"{a.out}/arms_diagnostics.tsv", sep="\t",
                                                  index=False)
    pd.concat(all_val, ignore_index=True).to_csv(f"{a.out}/validation_exact_eigh.tsv", sep="\t",
                                                 index=False)
    pd.concat(all_dc, ignore_index=True).to_csv(f"{a.out}/dcor_check.tsv", sep="\t", index=False)
    meta.update({"metrics": mets, "s0": {f"{k[1]}|{k[2]}": float(v) for k, v in s0.items()},
                 "calls_q05": {m: {c: int((g[f"qval_{m}_sam"] < 0.05).sum())
                                   for c, g in sam.groupby("cell_type")} for m in mets},
                 "seconds": round(time.time() - T0), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "numpy": np.__version__, "pandas": pd.__version__})
    with open(f"{a.out}/run_meta.json", "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    log(json.dumps(meta["calls_q05"], indent=1))


if __name__ == "__main__":
    main()
