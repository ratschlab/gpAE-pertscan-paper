"""Population energy distance between original and reconstructed cells (reconstruction scoring).

``energy_distance_population`` is the energy distance column of the reconstruction tables
(Fig. 6c, Supplementary Table 12): E(X, Y) = 2 d_XY - d_XX - d_YY with mean pairwise Euclidean
distances in gene space, computed in chunks so that 10,000 x 10,000 pairs fit in memory.
score_reconstruction.py calls it with paired=True.

Needs numpy.
"""
import numpy as np


def energy_distance_population(
    x: np.ndarray,
    y: np.ndarray,
    chunk_size: int = 2048,
    paired: bool = False,
) -> float:
    """Multivariate energy distance between two cell populations (reconstruction benchmark).

    E(X, Y) = 2*d_XY - d_XX - d_YY with mean pairwise Euclidean distances, in U-statistic form:
    d_XX and d_YY average over the n(n-1) pairs of DISTINCT cells (self-pairs EXCLUDED). d_XY
    averages over all n_x*n_y cross pairs (independent samples) or, with ``paired=True`` (row i
    of y is the reconstruction of row i of x; needs n_x == n_y), over the n(n-1) pairs i != j.
    The n matched pairs (x_i, y_i) are not independent draws and sit much closer than typical
    cross pairs; keeping them would bias E by about -2*(d_XY - d_matched)/n, i.e. reward low
    per-cell error. With i=j dropped from all three terms E is unbiased for the population energy
    distance and E(X, X) = 0 exactly. The plain mean over all n^2 pairs (V-statistic, zero
    self-distances included) differs from this form by O(1/n). Being unbiased, E can be slightly
    negative when the populations are alike (not clipped); unpaired, E(X, X) = -2*d_XX,U/n
    exactly.

    Unlike `energy_distance_latent` (full cdist) this is chunked, so 10,000 x 10,000 pairs
    in ~12k genes fit in memory: squared distances come from ||a||^2 + ||b||^2 - 2 a.b with
    a float32 matmul on data centred by the pooled mean (translation-invariant, reduces
    cancellation), float64 accumulation, and tiny negatives clipped to 0 before the sqrt.

    Parameters
    ----------
    x, y : (n_x, n_features), (n_y, n_features) — e.g. original vs reconstructed cells
    chunk_size : rows per matmul block (extra memory ~ chunk_size * max(n_x, n_y) * 12 bytes,
        plus one float32 centred copy of x and y)
    paired : row i of x and row i of y are the same cell (original vs reconstruction); drop
        the matched pairs from d_XY as well

    Returns
    -------
    energy_distance : float. Lower = populations more alike (0 in expectation for identical
        laws; exactly 0 for paired y = x).
    """
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if paired and len(x) != len(y):
        raise ValueError(f"paired=True needs equal sizes, got {len(x)} and {len(y)}")
    if len(x) < 2 or len(y) < 2:
        return np.nan
    center = (x.sum(axis=0, dtype=np.float64) + y.sum(axis=0, dtype=np.float64)) / (len(x) + len(y))
    x = x - center.astype(np.float32)
    y = y - center.astype(np.float32)
    x_sq = np.einsum("ij,ij->i", x, x, dtype=np.float64)
    y_sq = np.einsum("ij,ij->i", y, y, dtype=np.float64)

    def _dist_sum(a, a_sq, b, b_sq, drop_diag):
        total = 0.0
        for i in range(0, len(a), chunk_size):
            blk = a[i:i + chunk_size]
            d2 = (blk @ b.T).astype(np.float64)  # float32 matmul, float64 from here on
            d2 *= -2.0
            d2 += a_sq[i:i + chunk_size, None]
            d2 += b_sq[None, :]
            np.maximum(d2, 0.0, out=d2)
            if drop_diag:  # drop i=j pairs (U-statistic)
                r = np.arange(len(blk))
                d2[r, i + r] = 0.0
            total += np.sqrt(d2, out=d2).sum()
        return total

    nx, ny = len(x), len(y)
    d_xy = _dist_sum(x, x_sq, y, y_sq, paired) / (nx * (nx - 1) if paired else nx * ny)
    d_xx = _dist_sum(x, x_sq, x, x_sq, True) / (nx * (nx - 1))
    d_yy = _dist_sum(y, y_sq, y, y_sq, True) / (ny * (ny - 1))
    return float(2.0 * d_xy - d_xx - d_yy)
