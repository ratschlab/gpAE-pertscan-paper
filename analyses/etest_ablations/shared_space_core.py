"""The shared-space ablation of pertscan (Extended Data Fig. 2a, 2b; Supplementary Table 1): the
distance between a perturbation's cells and the controls taken in a PCA space of all genes instead
of on the perturbation's own top genes.

- The PCA is fitted per cell type on all its cells (controls and every tested perturbation),
  centred, not scaled: the exact top-k eigenvectors of the cell type's gene covariance.
- energy = the energy distance (V-statistic of dcor) between the perturbation's cells and the
  control cells in PC space (controls subsampled to 1,000 with RandomState(rep) if more; this never
  binds here); l2 = the norm of (perturbation PC mean - control PC mean).
- Own-target exclusion: the perturbation's own gene is deleted before the PCA, i.e. the basis is the
  top-k eigenvectors of the covariance with that gene's row and column removed. It is computed
  exactly by a Rayleigh-Ritz step in the eigenbasis of the full covariance (head kept exactly, tail
  compressed by Lanczos); every basis is checked by its residual norm, and a few per cell type
  against a direct eigh. `excluded_basis_exact_set` and `basis_residual_set` handle exclusion sets
  of more than one gene (Replogle essential: own target and the listed CRISPRi neighbours).
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla


# --------------------------------------------------------------------------- PCA bases

def covariance_eigh(X, block=16384):
    """Mean, eigenvalues (descending) and eigenvectors of the covariance of the rows of X.

    float64 accumulation over row blocks so a float32 matrix is never copied whole.
    """
    n, G = X.shape
    mu = np.zeros(G)
    for s in range(0, n, block):
        mu += X[s:s + block].sum(axis=0, dtype=np.float64)
    mu /= n
    C = np.zeros((G, G))
    for s in range(0, n, block):
        B = X[s:s + block].astype(np.float64) - mu
        C += B.T @ B
    C /= (n - 1)
    lam, U = sla.eigh(C)
    return mu, lam[::-1].copy(), np.ascontiguousarray(U[:, ::-1]), C


def _lanczos_diag(d, v0, J):
    """Lanczos on diag(d) from v0, full reorthogonalisation. Returns Q (len(d) x j), T (j x j)."""
    n = d.shape[0]
    J = min(J, n)
    Q = np.zeros((n, J))
    alphas = []
    q = v0 / np.linalg.norm(v0)
    for j in range(J):
        Q[:, j] = q
        w = d * q
        a = float(q @ w)
        alphas.append(a)
        w -= Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        w -= Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        b = float(np.linalg.norm(w))
        if j == J - 1 or b <= 1e-13 * max(abs(a), np.abs(d).max(), 1e-300):
            break
        q = w / b
    j = len(alphas)
    Q = Q[:, :j]
    T = Q.T @ (d[:, None] * Q)          # exact Rayleigh quotient (tridiagonal up to rounding)
    return Q, 0.5 * (T + T.T)


def excluded_basis(U, lam, t, k, M=None, J=60, rho=0.5, M_max=2500):
    """Top-k eigenvectors of the covariance with gene t deleted.

    C = U diag(lam) U^T (lam descending). Deleting row/column t leaves A = V diag(lam) V^T with
    V = U minus row t; in eigen-coordinates the problem is diag(lam) restricted to the hyperplane
    orthogonal to z = U[t]. Its eigenvectors are (diag(lam) - mu)^-1 z, so the first M
    coordinates are carried exactly and the tail (lam_{M+1..G}) by a Lanczos basis of
    diag(lam_tail) started at z_tail -- exact to within the polynomial approximation of
    1/(x - mu) on the tail spectrum, which converges fast once lam_{M+1} <= rho * lam_{k+1}.

    Returns W (G x k, row t exactly zero, orthonormal columns) and mu (k,) descending.
    """
    G = U.shape[0]
    if M is None:
        thr = rho * lam[k]
        below = np.nonzero(lam[k:] <= thr)[0]
        M = (k + int(below[0])) if below.size else G
        M = int(min(max(M, 2 * k), M_max, G - 1))
    z = U[t].astype(np.float64)
    zh, zt = z[:M], z[M:]
    bt = float(np.linalg.norm(zt))
    if bt > 1e-14 and J > 0:
        Qt, T = _lanczos_diag(lam[M:], zt, J)
    else:
        Qt, T = np.zeros((G - M, 0)), np.zeros((0, 0))
    jt = Qt.shape[1]
    m = M + jt
    H = np.zeros((m, m))
    H[np.arange(M), np.arange(M)] = lam[:M]
    H[M:, M:] = T
    zB = np.concatenate([zh, np.r_[bt, np.zeros(max(jt - 1, 0))][:jt]])
    zB /= np.linalg.norm(zB)
    # Householder reflector P (symmetric, orthogonal) with P zB = -sign(zB0) e1: columns 1..m-1 of
    # P are an orthonormal basis of the part of span(B) orthogonal to z.
    u = zB.copy()
    u[0] += np.copysign(1.0, zB[0])
    u /= np.linalg.norm(u)
    Hu = H @ u
    PHP = H - 2 * np.outer(u, Hu) - 2 * np.outer(Hu, u) + 4 * float(u @ Hu) * np.outer(u, u)
    Hs = PHP[1:, 1:]
    Hs = 0.5 * (Hs + Hs.T)
    ev, Y = sla.eigh(Hs, subset_by_index=[m - 1 - k, m - 2])
    ev, Y = ev[::-1], Y[:, ::-1]
    Yp = np.vstack([np.zeros((1, k)), Y])
    c = Yp - 2 * np.outer(u, u @ Yp)                       # P @ [0; Y]
    a = np.vstack([c[:M], Qt @ c[M:]]) if jt else c[:M]
    if a.shape[0] < G:                                      # no tail basis: pad with zeros
        a = np.vstack([a, np.zeros((G - a.shape[0], k))])
    W = U @ a
    off = float(np.abs(W[t]).max())
    W[t] = 0.0
    W /= np.linalg.norm(W, axis=0, keepdims=True)
    return W, ev, {"M": M, "J": jt, "t_entry_before_zeroing": off}


def basis_residual(C, W, mu, t):
    """max_i ||A w_i - mu_i w_i|| / lam_1-scale, A = C without row/col t (W[t] == 0)."""
    R = C @ W
    R[t] = 0.0
    R -= W * mu[None, :]
    return float(np.linalg.norm(R, axis=0).max())


def excluded_basis_exact(C, t, k):
    """Reference: direct eigh of the deleted covariance (slow; validation only)."""
    keep = np.r_[0:t, t + 1:C.shape[0]]
    A = C[np.ix_(keep, keep)]
    n = A.shape[0]
    ev, V = sla.eigh(A, subset_by_index=[n - k, n - 1])
    W = np.zeros((C.shape[0], k))
    W[keep] = V[:, ::-1]
    return W, ev[::-1]


def excluded_basis_exact_set(C, S, k):
    """Top-k eigenvectors of the covariance with the genes S (>= 1) deleted: direct eigh.

    For arms whose exclusion set has more than one gene (Replogle essential: the own target and a
    listed CRISPRi neighbour, the label run's ``--exclude-genes-tsv``). Same
    construction as ``excluded_basis_exact`` (which it equals for |S| = 1): rows/columns S removed,
    exact eigh of the remainder, rows S of the basis exactly zero. Returns W (G x k), ev (k,) desc.
    """
    S = np.unique(np.asarray(S, dtype=np.int64))
    keep = np.setdiff1d(np.arange(C.shape[0]), S)
    A = C[np.ix_(keep, keep)]
    n = A.shape[0]
    ev, V = sla.eigh(A, subset_by_index=[n - k, n - 1])
    W = np.zeros((C.shape[0], k))
    W[keep] = V[:, ::-1]
    return W, ev[::-1].copy()


def basis_residual_set(C, W, mu, S):
    """``basis_residual`` for a deleted gene SET S (W[S] == 0)."""
    R = C @ W
    R[np.asarray(S, dtype=np.int64)] = 0.0
    R -= W * mu[None, :]
    return float(np.linalg.norm(R, axis=0).max())


def max_principal_angle(W1, W2):
    """Largest principal angle between two orthonormal bases (sine form, accurate when small)."""
    R = W2 - W1 @ (W1.T @ W2)
    return float(np.arcsin(min(1.0, np.linalg.norm(R, 2))))


# --------------------------------------------------------------------------- distances

def _mean_pairwise(Za, Zb=None):
    """Mean Euclidean distance over all pairs (V-statistic, diagonal included as 0)."""
    if Zb is None:
        sq = np.einsum("ij,ij->i", Za, Za)
        D2 = sq[:, None] + sq[None, :] - 2.0 * (Za @ Za.T)
        np.fill_diagonal(D2, 0.0)
    else:
        sa = np.einsum("ij,ij->i", Za, Za)
        sb = np.einsum("ij,ij->i", Zb, Zb)
        D2 = sa[:, None] + sb[None, :] - 2.0 * (Za @ Zb.T)
    np.maximum(D2, 0.0, out=D2)
    np.sqrt(D2, out=D2)
    return float(D2.mean())


def energy_v(Zp, Zc, dcc=None):
    """dcor.energy_distance(Zp, Zc) (default V-statistic, exponent 1) in float64."""
    Zp = np.asarray(Zp, dtype=np.float64)
    Zc = np.asarray(Zc, dtype=np.float64)
    if dcc is None:
        dcc = _mean_pairwise(Zc)
    return 2.0 * _mean_pairwise(Zp, Zc) - _mean_pairwise(Zp) - dcc


# --------------------------------------------------------------------------- permutations

def perm_index(codes_iter, n_groups, R, n):
    """Per replicate: cells sorted by group code + group boundaries (int32 / int64).

    ``codes_iter`` yields one code vector per replicate (rep 1 first); only the sort order is kept.
    """
    order = np.empty((R, n), dtype=np.int32)
    bounds = np.empty((R, n_groups + 1), dtype=np.int64)
    for r, c in enumerate(codes_iter):
        o = np.argsort(c, kind="stable")
        order[r] = o
        bounds[r, 0] = 0
        bounds[r, 1:] = np.cumsum(np.bincount(c, minlength=n_groups))
    return order, bounds


def control_subsample(ctrl_idx, rng, max_ctrl):
    """The per-(rep, cell type) control subsample for the energy term."""
    if ctrl_idx.shape[0] > max_ctrl:
        return ctrl_idx[rng.choice(ctrl_idx.shape[0], size=max_ctrl, replace=False)]
    return ctrl_idx
