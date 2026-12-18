"""Shared code of the cluster steps of the held-out pilot screens (Shi).

Each cell has one role per split (make_splits.py), given by its mouse: V, held out (never used to
rank, only to test whether a top-ranked perturbation replicates); P1a and P1b, the two halves of the
pilot with a quarter of the mice; P2x, the quarter that the pilot with half of the mice adds. The
pilots (depths) are eighth_a (P1a) and eighth_b (P1b), each with an eighth of the mice, shallow
(P1a + P1b, a quarter) and deep (P1a + P1b + P2x, half). A perturbation of the universe (the tested
pairs of the master table) is evaluable in a split and pilot when it has at least 10 cells in the
pilot and in the held-out part.
"""
import hashlib
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

DATASET = "shi"                # part of every random seed (seed_of) and of the output tables
PARTITION_COL = "predicted_group"
PERT_COL = "gene_target"
CTRL = "Non_target"
STRATUM_COL = "source"         # the mouse
PARTITIONS = ["005 L4-5 IT CTX Glut", "052 Pvalb Gaba", "151 TH Prkcd Grin2c Glut"]
SPLITS = ["s1", "s2", "s3"]
UNIVERSE = "shi_universe.tsv"
MOUSE_ROLES = "shi_mouse_roles.tsv"
N_MIN = 10            # cells per perturbation in the pilot depth and in the held-out part
K_SIG = 100           # genes in the pilot signature
DET_MIN = 0.05        # signature genes: detected in >= 5% of the arm's or of the controls' pilot cells
N_PERM_REP = 2000     # permutations of the held-out replication test (control reference)
N_PERM_TNREF = 1000   # permutations with the true-negative-cell reference (larger reference, slower)
DEPTHS = {"eighth_a": ("P1a",), "eighth_b": ("P1b",), "shallow": ("P1a", "P1b"), "deep": ("P1a", "P1b", "P2x")}

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "little")


def tag_of(partition):
    """The folder of a cell type in the tree of per-pair tables: 005, 052 or 151."""
    return partition[:3]


def split_files(splits_dir):
    return [os.path.join(splits_dir, UNIVERSE), os.path.join(splits_dir, MOUSE_ROLES)]


def universe(splits_dir):
    """The experiment's perturbations: partition, arm, tn (true negative)."""
    u = pd.read_csv(os.path.join(splits_dir, UNIVERSE), sep="\t", dtype={"partition": str, "arm": str})
    u["tn"] = u["tn"].astype(str).eq("True")
    return u


def load_partition(h5ad, partition, u):
    """X (CSR float32) and obs of one cell type (prepare_shi.py's object): the universe's
    perturbations and the controls."""
    import anndata as ad
    a = ad.read_h5ad(h5ad)
    obs = a.obs
    pert = obs[PERT_COL].astype(str).copy()
    arms = set(u.loc[u.partition == partition, "arm"])
    keep = (obs[PARTITION_COL].astype(str) == partition).values & (pert.isin(arms) | pert.eq(CTRL)).values
    X = a.X
    X = sp.csr_matrix(X[np.where(keep)[0]]) if not keep.all() else sp.csr_matrix(X)
    assert X.dtype == np.float32
    o = obs.loc[keep].copy()
    o["obs_name"] = a.obs_names[keep].astype(str)
    o["pert"] = pert[keep].values
    o["is_ctrl"] = o["pert"].eq(CTRL)
    genes = np.asarray(a.var_names.astype(str))
    del a
    missing = arms - set(o.pert)
    if missing:
        raise SystemExit(f"universe arms without cells in {partition}: {sorted(missing)[:5]}")
    return X, o.reset_index(drop=True), genes


def roles(splits_dir, split, o):
    """Role of each cell (V / P1a / P1b / P2x) in one split, from its mouse; every cell has one."""
    mr = pd.read_csv(os.path.join(splits_dir, MOUSE_ROLES), sep="\t", dtype=str)
    mr = mr[mr.split == split]
    r = o[STRATUM_COL].astype(str).map(dict(zip(mr.source, mr.role)))
    if r.isna().any():
        raise SystemExit(f"{int(r.isna().sum())} cells without a role in {split}")
    return r


def evaluable(u, partition, o, role, depth):
    """Universe arms of the cell type with >= N_MIN cells in the pilot depth and in V (cell counts
    only)."""
    t = u.loc[u.partition == partition, ["arm", "tn"]].reset_index(drop=True)
    pil = role.isin(DEPTHS[depth]).values
    val = role.eq("V").values
    np_ = o.loc[pil & ~o.is_ctrl.values].groupby("pert").size()
    nv = o.loc[val & ~o.is_ctrl.values].groupby("pert").size()
    t["n_pilot"] = t.arm.map(np_).fillna(0).astype(int)
    t["n_val"] = t.arm.map(nv).fillna(0).astype(int)
    t["evaluable"] = (t.n_pilot >= N_MIN) & (t.n_val >= N_MIN)
    return t


def strata_codes(o, role):
    """The mice of the held-out part (sorted) and each cell's index among them (-1: not held out)."""
    st_all = o[STRATUM_COL].astype(str).values
    strata_names = np.array(sorted(set(st_all[role.eq("V").values])))
    st_code = pd.Series(np.arange(len(strata_names)), index=strata_names).reindex(st_all).fillna(-1).astype(int).values
    return strata_names, st_code


# ------------------------------------------------------------------------------------------- moments

def group_moments(X, codes, n_groups, detection=False):
    """Per-group n, mean and unbiased variance of every gene (float64); with detection=True also the number
    of cells with a nonzero value. codes: int per row, -1 = skip."""
    rows = np.where(codes >= 0)[0]
    G = sp.csr_matrix((np.ones(len(rows)), (codes[rows], np.arange(len(rows)))), shape=(n_groups, len(rows)))
    n = np.asarray(G.sum(1)).ravel()
    X64 = X[rows].astype(np.float64)
    s1 = np.asarray((G @ X64).todense())
    s2 = np.asarray((G @ X64.multiply(X64)).todense())
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n[:, None]
        var = (s2 / n[:, None] - mean ** 2) * (n / np.maximum(n - 1, 1))[:, None]
    if not detection:
        return n, mean, np.maximum(var, 0)
    X64.data = (X64.data != 0).astype(np.float64)
    det = np.asarray((G @ X64).todense())
    return n, mean, np.maximum(var, 0), det


def welch_t(mp, vp, n_p, mc, vc, n_c):
    """Welch t of each gene, the formula of call_evidence/guide_split.py (Fig. 2c; variance floor 1e-8)."""
    return (mp - mc) / np.sqrt(vp / n_p + vc / n_c + 1e-8)


def pooled_t(mp, vp, n_p, mc, vc, n_c):
    """Two-sample t with the pooled variance (variance floor 1e-8). Under no effect the arm's cells come from
    the control distribution, so the pooled variance is the null variance; unlike Welch's, it does not give
    |t| of about 3.5 to a gene that is rare in the controls and absent from a small arm by chance."""
    vpool = ((n_p - 1) * vp + (n_c - 1) * vc) / np.maximum(n_p + n_c - 2, 1)
    return (mp - mc) / np.sqrt(vpool * (1.0 / n_p + 1.0 / n_c) + 1e-8)


def signature(t, genes, target, k=K_SIG, ok=None):
    """The k genes with the largest |t| among `ok` genes (all if None), own target removed, with their signs."""
    tt = np.abs(t).astype(np.float64).copy()
    tt[genes == target] = -1.0
    if ok is not None:
        tt[~ok] = -1.0
    k = min(k, int((tt >= 0).sum()))
    top = np.argpartition(-tt, k - 1)[:k]
    top = top[np.argsort(-tt[top], kind="mergesort")]
    return top, np.sign(t[top])


# ------------------------------------------------------------------------------------------- tests

def perm_test_mean_diff(y, lab, strata, n_perm=N_PERM_REP, seed=0):
    """One-sided permutation p of mean(y | lab) - mean(y | ~lab) > 0, labels shuffled within strata
    (strata None = one stratum); p = (1 + #{perm >= obs}) / (1 + n_perm). Returns (diff, p_perm, p_welch)."""
    y = np.asarray(y, dtype=np.float64)
    lab = np.asarray(lab, dtype=bool)
    n1, n0 = lab.sum(), (~lab).sum()
    obs = y[lab].mean() - y[~lab].mean()
    p_w = stats.ttest_ind(y[lab], y[~lab], equal_var=False, alternative="greater").pvalue
    rng = np.random.default_rng(seed)
    if strata is None:
        strata = np.zeros(len(y), dtype=int)
    else:
        strata = pd.factorize(np.asarray(strata))[0]
    order = np.argsort(strata, kind="mergesort")
    y_o, lab_o, st_o = y[order], lab[order], strata[order]
    keys = rng.random((n_perm, len(y))) + st_o[None, :]      # sorting keeps each stratum's block
    perm = np.argsort(keys, axis=1, kind="stable")
    L = lab_o[perm].astype(np.float64)                          # permuted labels, within strata
    s1 = L @ y_o
    diffs = s1 / n1 - (y_o.sum() - s1) / n0
    p = (1 + np.sum(diffs >= obs - 1e-12)) / (n_perm + 1)
    return float(obs), float(p), float(p_w)


def strat_DV(y, lab, s, n_strata):
    """Within-stratum permutation moments of S = sum of y over the labeled cells, per stratum: D = S - E[S],
    V = Var[S] (sampling without replacement). z = sum D / sqrt(sum V) is the normal approximation of the
    stratified permutation test; a bootstrap over strata (mice) reweights D and V. s: stratum code per cell."""
    y = np.asarray(y, dtype=np.float64)
    lab = np.asarray(lab, dtype=np.float64)
    N = np.bincount(s, minlength=n_strata).astype(np.float64)
    nA = np.bincount(s, weights=lab, minlength=n_strata)
    sy = np.bincount(s, weights=y, minlength=n_strata)
    syy = np.bincount(s, weights=y * y, minlength=n_strata)
    SA = np.bincount(s, weights=y * lab, minlength=n_strata)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(N > 0, sy / N, 0.0)
        popvar = np.where(N > 0, syy / N - mean ** 2, 0.0)
        V = np.where(N > 1, nA * (N - nA) / (N - 1) * np.maximum(popvar, 0), 0.0)
    return SA - nA * mean, V


def wilcoxon_deg_counts(Xp, codes, n_groups, Xc, genes, targets, q=0.05):
    """Wilcoxon DEG counts of each group against the controls, the paper's convention: Mann-Whitney U of
    the group vs the controls with average ranks, z without tie correction (scanpy rank_genes_groups
    'wilcoxon' with tie_correct=False), p = 2 sf(|z|), BH over all genes, count q < .05 without the
    group's own target gene. Xp: CSR of the groups' cells; Xc: dense controls (m x genes); X >= 0.
    Returns the DEG counts and the smallest p over genes (own target excluded), per group."""
    from statsmodels.stats.multitest import multipletests
    assert Xp.data.size == 0 or Xp.data.min() >= 0, "X must be >= 0 (implicit zeros are ranked as zeros)"
    assert Xc.min() >= 0
    m = Xc.shape[0]
    n = np.bincount(codes, minlength=n_groups).astype(np.float64)
    Xp = sp.csc_matrix(Xp)
    U = np.zeros((n_groups, Xp.shape[1]))
    for g in range(Xp.shape[1]):
        cs = np.sort(Xc[:, g])
        z0 = np.searchsorted(cs, 0.0, "right") - np.searchsorted(cs, 0.0, "left")   # controls equal to 0
        lo, hi = Xp.indptr[g], Xp.indptr[g + 1]
        v, r = Xp.data[lo:hi].astype(np.float64), Xp.indices[lo:hi]
        lt = np.searchsorted(cs, v, "left")
        le = np.searchsorted(cs, v, "right")
        contrib = lt + 0.5 * (le - lt)
        nz = np.bincount(codes[r], minlength=n_groups)
        U[:, g] = np.bincount(codes[r], weights=contrib, minlength=n_groups) + 0.5 * z0 * (n - nz)
    zsc = (U - n[:, None] * m / 2.0) / np.sqrt(n[:, None] * m * (n[:, None] + m + 1) / 12.0)
    p = 2 * stats.norm.sf(np.abs(zsc))
    out = np.zeros(n_groups, dtype=int)
    minp = np.zeros(n_groups)
    for k in range(n_groups):
        qv = multipletests(p[k], method="fdr_bh")[1]
        keep = genes != targets[k]
        out[k] = int(((qv < q) & keep).sum())
        minp[k] = float(p[k][keep].min())
    return out, minp


def provenance(paths):
    """Package versions and the md5 of the input files, for the meta file next to each table."""
    from importlib.metadata import version
    v = {}
    for pkg in ("numpy", "scipy", "pandas", "anndata", "scanpy", "scikit-learn", "pertscan", "statsmodels"):
        try:
            v[pkg] = version(pkg)
        except Exception as e:   # noqa: BLE001
            v[pkg] = f"n/a ({type(e).__name__})"
    return {"versions": v, "md5": {p: md5(p) for p in paths}}


def refuse_existing(path):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; this step does not overwrite its tables")
