"""Distance and agreement metrics used by the latent scorer and the reconstruction scorer.

Latent space (``benchmark_permutation_null.py``, ``latent_eval.hotelling_neglog10p``):
- ``energy_distance_latent``: energy distance between perturbed and control cells;
- ``pairwise_silhouette``: silhouette of perturbed against control cells;
- ``hotelling_t2``: Hotelling's T^2 between perturbed and control cells.

Reconstruction (``reconstruction/score_reconstruction.py``), on original against reconstructed
expression of the same cells:
- ``compute_1d_wasserstein_per_gene``: per-gene 1-D Wasserstein distance (W1);
- ``mean_pearson_per_cell_posthoc``: per-cell Pearson r over the genes a cell expresses;
- ``icc_A1``, ``icc_31``: intraclass correlations of the per-cell means;
- ``mantel_r``: correlation of the cell-cell correlation matrices;
- ``knn_jaccard``: overlap of the k-nearest-neighbour sets.

Needs numpy, scipy and scikit-learn.
"""
from typing import Tuple

import numpy as np
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score


# ---------------------------------------------------------------------------
# Reconstruction quality
# ---------------------------------------------------------------------------

def compute_1d_wasserstein_per_gene(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    gene_chunk: int = 1000,
) -> np.ndarray:
    """Per-gene 1D Wasserstein distance between real and reconstructed.

    Sorts each gene's values and computes mean absolute difference
    (closed-form W1 for univariate distributions).

    Processes genes in chunks to avoid creating full sorted copies of the
    input arrays (each 800K x 11.7K x 4B = 37.5GB), which would not fit in
    memory on large datasets.

    Parameters
    ----------
    x_real : (n_cells, n_genes) array
    x_recon : (n_cells, n_genes) array
    gene_chunk : number of genes to process at a time (default 1000)

    Returns
    -------
    distances : (n_genes,) array of per-gene W1 distances
    """
    n_genes = x_real.shape[1]
    distances = np.empty(n_genes, dtype=np.float32)
    for g0 in range(0, n_genes, gene_chunk):
        g1 = min(g0 + gene_chunk, n_genes)
        xs = np.sort(x_real[:, g0:g1], axis=0)
        rs = np.sort(x_recon[:, g0:g1], axis=0)
        distances[g0:g1] = np.mean(np.abs(xs - rs), axis=0)
    return distances


def _icc_per_cell_means(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    cell_chunk: int = 50000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-cell masked means for ICC.

    Memory-efficient: avoids creating full float64 copies of the data.
    Uses boolean mask and processes in cell chunks.

    Returns (mu_real, mu_recon) as float64 vectors of shape (n_cells,).
    """
    n = x_real.shape[0]
    mu_real = np.empty(n, dtype=np.float64)
    mu_recon = np.empty(n, dtype=np.float64)

    for i in range(0, n, cell_chunk):
        s = slice(i, min(i + cell_chunk, n))
        xr_chunk = x_real[s]
        nz = xr_chunk != 0  # boolean chunk
        n_nz = nz.sum(axis=1).clip(min=1).astype(np.float64)
        # x_real is zero where nz is False, so direct sum is correct
        mu_real[s] = xr_chunk.sum(axis=1).astype(np.float64) / n_nz
        # x_recon needs masking via nz
        xc_chunk = x_recon[s]
        mu_recon[s] = np.where(nz, xc_chunk, 0).sum(axis=1).astype(np.float64) / n_nz

    return mu_real, mu_recon


def icc_A1(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """ICC(A,1) -- absolute agreement between real and reconstructed.

    Two-way mixed effects model treating cells as subjects and
    real/reconstructed as two raters. Only non-zero genes per cell are used.

    Memory-efficient: the per-cell means are computed in chunks
    (``_icc_per_cell_means``), so no full-size float64 copy of the data is made.

    Parameters
    ----------
    x_real, x_recon : (n_cells, n_genes)

    Returns
    -------
    icc : float
    """
    n = x_real.shape[0]
    k = 2  # two "raters": real and reconstructed

    mu_real, mu_recon = _icc_per_cell_means(x_real, x_recon)
    mu_cell = (mu_real + mu_recon) / 2
    grand_mu = mu_cell.mean()

    SS_B = k * np.sum((mu_cell - grand_mu) ** 2)
    MS_B = SS_B / (n - 1)

    SS_W = np.sum((mu_real - mu_cell) ** 2 + (mu_recon - mu_cell) ** 2)

    rater_mean_real = mu_real.mean()
    rater_mean_recon = mu_recon.mean()
    SS_rater = n * ((rater_mean_real - grand_mu) ** 2 +
                    (rater_mean_recon - grand_mu) ** 2)

    SS_error = SS_W - SS_rater
    MS_error = SS_error / ((n - 1) * (k - 1))

    icc = (MS_B - MS_error) / (MS_B + (k - 1) * MS_error +
                                (k / n) * SS_rater + eps)
    return float(icc)


def icc_31(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    eps: float = 1e-8,
) -> float:
    """ICC(3,1) -- consistency between real and reconstructed.

    Same as icc_A1 but without the systematic rater bias term:
    ICC(3,1) = (MS_B - MS_E) / (MS_B + (k-1)*MS_E)

    Memory-efficient: reuses ``_icc_per_cell_means`` (see icc_A1 docstring).

    Parameters
    ----------
    x_real, x_recon : (n_cells, n_genes)

    Returns
    -------
    icc : float
    """
    n = x_real.shape[0]
    k = 2

    mu_real, mu_recon = _icc_per_cell_means(x_real, x_recon)
    mu_cell = (mu_real + mu_recon) / 2
    grand_mu = mu_cell.mean()

    SS_B = k * np.sum((mu_cell - grand_mu) ** 2)
    MS_B = SS_B / (n - 1)

    SS_W = np.sum((mu_real - mu_cell) ** 2 + (mu_recon - mu_cell) ** 2)

    rater_mean_real = mu_real.mean()
    rater_mean_recon = mu_recon.mean()
    SS_rater = n * ((rater_mean_real - grand_mu) ** 2 +
                    (rater_mean_recon - grand_mu) ** 2)

    SS_error = SS_W - SS_rater
    MS_error = SS_error / ((n - 1) * (k - 1))

    icc = (MS_B - MS_error) / (MS_B + (k - 1) * MS_error + eps)
    return float(icc)


def mantel_r(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    subsample: int = 2000,
    seed: int = 42,
) -> float:
    """Mantel correlation between cell-cell distance matrices.

    Compares the upper-triangle of the cell-cell correlation matrix
    of x_real against that of x_recon using Pearson correlation.
    No permutation test — just the correlation coefficient.

    Always subsamples to ``subsample`` cells (O(n^2) otherwise).

    Parameters
    ----------
    x_real, x_recon : (n_cells, n_genes)
    subsample : max cells to use (subsampled if larger)
    seed : random seed

    Returns
    -------
    mantel_r : float — Pearson correlation between upper triangles
    """
    rng = np.random.RandomState(seed)

    if x_real.shape[0] > subsample:
        idx = rng.choice(x_real.shape[0], subsample, replace=False)
        x_real = x_real[idx]
        x_recon = x_recon[idx]

    C_real = np.corrcoef(x_real)
    C_recon = np.corrcoef(x_recon)

    idx_upper = np.triu_indices(len(C_real), k=1)
    v_real = C_real[idx_upper]
    v_recon = C_recon[idx_upper]

    r_obs, _ = pearsonr(v_real, v_recon)
    return float(r_obs)


def knn_jaccard(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    k: int = 20,
    max_cells: int = 20000,
    seed: int = 42,
) -> float:
    """Mean kNN Jaccard between neighborhoods in real vs reconstructed space.

    For each cell, computes the Jaccard similarity between its k-nearest
    neighbors in original space and its k-nearest neighbors in
    reconstructed space.

    Parameters
    ----------
    x_real, x_recon : (n_cells, n_features)
    k : number of neighbors
    max_cells : subsample to this many cells if dataset is larger (O(n²) safety)
    seed : random seed for subsampling

    Returns
    -------
    mean_jaccard : float in [0, 1]. Higher = better neighborhood preservation.
    """
    n = len(x_real)
    if n > max_cells:
        rng = np.random.RandomState(seed)
        idx = rng.choice(n, max_cells, replace=False)
        x_real = x_real[idx]
        x_recon = x_recon[idx]
        print(f"    [knn_jaccard] subsampled {n} → {max_cells} cells")

    nn_orig = NearestNeighbors(n_neighbors=k + 1).fit(x_real)
    indices_orig = nn_orig.kneighbors(x_real, return_distance=False)

    nn_recon = NearestNeighbors(n_neighbors=k + 1).fit(x_recon)
    indices_recon = nn_recon.kneighbors(x_recon, return_distance=False)

    jaccard_scores = []
    for i in range(len(x_real)):
        set_orig = set(indices_orig[i, 1:])
        set_recon = set(indices_recon[i, 1:])
        intersection = len(set_orig & set_recon)
        union = len(set_orig | set_recon)
        jaccard_scores.append(intersection / union if union > 0 else 0.0)

    return float(np.mean(jaccard_scores))


def mean_pearson_per_cell_posthoc(
    x_real: np.ndarray,
    x_recon: np.ndarray,
    cell_chunk: int = 50000,
) -> float:
    """Mean Pearson correlation per cell over non-zero genes.

    For each cell, computes Pearson r between real and reconstructed
    values considering only genes where the real expression is > 0.
    Returns the mean across cells with >= 2 non-zero genes.

    Memory-efficient: processes cells in chunks to avoid creating
    full-size float64 temporary arrays (which would be 75 GB each for
    800K × 11.7K data).

    Parameters
    ----------
    x_real, x_recon : (n_cells, n_genes)
    cell_chunk : number of cells to process at a time (default 50000)

    Returns
    -------
    mean_r : float
    """
    n = x_real.shape[0]
    r_sum = 0.0
    n_valid = 0

    for i in range(0, n, cell_chunk):
        s = slice(i, min(i + cell_chunk, n))
        xr = x_real[s]   # float32 view, no copy
        xc = x_recon[s]  # float32 view, no copy

        nz = xr != 0  # boolean chunk
        n_nz = nz.sum(axis=1)
        inv_n = np.where(n_nz > 0, 1.0 / n_nz.astype(np.float64), 0.0)

        # Masked means (float32 ops to keep memory low)
        mu_x = xr.sum(axis=1).astype(np.float64) * inv_n
        mu_y = np.where(nz, xc, 0).sum(axis=1).astype(np.float64) * inv_n

        # Centered masked values — stay in float32 for the large arrays
        xm = np.where(nz, xr - mu_x[:, None].astype(np.float32), 0)
        ym = np.where(nz, xc - mu_y[:, None].astype(np.float32), 0)

        cov = (xm * ym).sum(axis=1).astype(np.float64)
        var_x = (xm * xm).sum(axis=1).astype(np.float64)
        var_y = (ym * ym).sum(axis=1).astype(np.float64)

        denom = np.sqrt(var_x * var_y) + 1e-8
        r = cov / denom

        valid = n_nz >= 2
        r_sum += float(r[valid].sum())
        n_valid += int(valid.sum())

    if n_valid == 0:
        return 0.0
    return float(r_sum / n_valid)


# ---------------------------------------------------------------------------
# Latent-space separation
# ---------------------------------------------------------------------------

def hotelling_t2(
    z_pert: np.ndarray,
    z_ctrl: np.ndarray,
    reg: float = 1e-6,
) -> float:
    """Hotelling's T² statistic between perturbation and control cells.

    T² = (n_p * n_c) / (n_p + n_c) * delta^T @ Sigma_pooled^{-1} @ delta

    This is the multivariate generalisation of the two-sample t-test
    statistic.  It accounts for the full covariance structure (not just
    per-dimension variances) and scales with sample size, so perturbations
    with more cells get a more reliable score.

    Parameters
    ----------
    z_pert : (n_pert, latent_dim)
    z_ctrl : (n_ctrl, latent_dim)
    reg : float
        Tikhonov regularisation added to the diagonal of the pooled
        covariance for numerical stability.

    Returns
    -------
    t2 : float
    """
    n_p, n_c = len(z_pert), len(z_ctrl)
    mu_p = z_pert.mean(axis=0)
    mu_c = z_ctrl.mean(axis=0)
    delta = mu_p - mu_c

    # Pooled covariance
    Zp_c = z_pert - mu_p
    Zc_c = z_ctrl - mu_c
    S_p = (Zp_c.T @ Zp_c) / max(n_p - 1, 1)
    S_c = (Zc_c.T @ Zc_c) / max(n_c - 1, 1)
    S_pooled = ((n_p - 1) * S_p + (n_c - 1) * S_c) / max(n_p + n_c - 2, 1)

    # Regularise
    S_pooled += reg * np.eye(S_pooled.shape[0])

    try:
        Sinv_delta = np.linalg.solve(S_pooled, delta)
    except np.linalg.LinAlgError:
        Sinv_delta = np.linalg.lstsq(S_pooled, delta, rcond=None)[0]

    mahal_sq = float(delta @ Sinv_delta)
    t2 = (n_p * n_c) / (n_p + n_c) * max(mahal_sq, 0.0)
    return t2


def pairwise_silhouette(
    z_pert: np.ndarray,
    z_ctrl: np.ndarray,
    max_cells: int = 5000,
    seed: int = 42,
) -> float:
    """Silhouette score for perturbation vs control in latent space.

    Concatenates pert and control cells, assigns binary labels, and
    computes the sklearn silhouette score.

    Parameters
    ----------
    z_pert : (n_pert, latent_dim)
    z_ctrl : (n_ctrl, latent_dim)
    max_cells : subsample total if larger (silhouette is O(n^2))
    seed : random seed

    Returns
    -------
    silhouette : float in [-1, 1]. Higher = better separation.
    """
    rng = np.random.RandomState(seed)

    # Subsample if needed
    n_total = len(z_pert) + len(z_ctrl)
    if n_total > max_cells:
        frac = max_cells / n_total
        n_p = max(2, int(len(z_pert) * frac))
        n_c = max(2, int(len(z_ctrl) * frac))
        idx_p = rng.choice(len(z_pert), n_p, replace=False)
        idx_c = rng.choice(len(z_ctrl), n_c, replace=False)
        z_pert = z_pert[idx_p]
        z_ctrl = z_ctrl[idx_c]

    if len(z_pert) < 2 or len(z_ctrl) < 2:
        return np.nan

    Z = np.vstack([z_pert, z_ctrl])
    labels = np.array([1] * len(z_pert) + [0] * len(z_ctrl))

    return float(silhouette_score(Z, labels))


def energy_distance_latent(
    z_pert: np.ndarray,
    z_ctrl: np.ndarray,
    max_cells: int = 1000,
    seed: int = 42,
) -> float:
    """Energy distance between perturbation and control in latent space.

    E(X, Y) = 2*E[||X-Y||] - E[||X-X'||] - E[||Y-Y'||]

    Computed with scipy.spatial.distance.cdist. Subsamples each group for
    O(n^2) safety.

    Parameters
    ----------
    z_pert : (n_pert, latent_dim)
    z_ctrl : (n_ctrl, latent_dim)
    max_cells : subsample each group if larger
    seed : random seed

    Returns
    -------
    energy_distance : float >= 0. Higher = more separated.
    """
    from scipy.spatial.distance import cdist

    rng = np.random.RandomState(seed)

    if len(z_pert) > max_cells:
        z_pert = z_pert[rng.choice(len(z_pert), max_cells, replace=False)]
    if len(z_ctrl) > max_cells:
        z_ctrl = z_ctrl[rng.choice(len(z_ctrl), max_cells, replace=False)]

    if len(z_pert) < 2 or len(z_ctrl) < 2:
        return np.nan

    d_xy = cdist(z_pert, z_ctrl, metric="euclidean").mean()
    d_xx = cdist(z_pert, z_pert, metric="euclidean").mean()
    d_yy = cdist(z_ctrl, z_ctrl, metric="euclidean").mean()

    return float(2.0 * d_xy - d_xx - d_yy)
