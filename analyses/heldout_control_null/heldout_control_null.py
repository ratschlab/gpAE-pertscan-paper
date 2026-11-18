"""Held-out control null: null moments of the l2 distance, energy distance and silhouette from
groups of held-out control cells.

The reference stays the cell type's controls of the data object. Null groups of an arm's size are
drawn without replacement from held-out control cells, cells outside the data object every model
trained on, encoded by the same model (encode_controls.py). Per size, 200 draws give the null mean
and s.d.; an arm's z is (observed - null mean) / (null s.d. + s0), s0 the 5th percentile of the
null s.d. over the arms of the cell type. Energy distance uses at most 300 cells per group and the
silhouette at most 5,000 cells, subsampled with numpy RandomState(seed), as the benchmark's scorer.
The draws of size n come from numpy default_rng seeded with the first 8 bytes of
sha256("heldout-control-null-v1:<seed>:<statistic>:<n>").
"""
import hashlib
import numpy as np
from scipy.spatial.distance import cdist


def metric_value(perturbation, reference, metric, seed=42,
                 energy_max_cells=300, silhouette_max_cells=5000):
    """Observed statistic, same finite-sample recipe as the cached null."""
    p, r = np.asarray(perturbation,dtype=np.float64), np.asarray(reference,dtype=np.float64)
    if p.ndim != 2 or r.ndim != 2 or p.shape[1] != r.shape[1] or min(len(p),len(r)) < 2:
        raise ValueError('Invalid observed/reference shape')
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError('Non-finite observed/reference coordinates')
    if metric == 'l2':
        delta=p.mean(0)-r.mean(0)
        return float(delta@delta)
    rng=np.random.RandomState(seed)
    if metric == 'energy':
        if len(p)>energy_max_cells: p=p[rng.choice(len(p),energy_max_cells,replace=False)]
        if len(r)>energy_max_cells: r=r[rng.choice(len(r),energy_max_cells,replace=False)]
    elif metric == 'silhouette':
        total=len(p)+len(r)
        if total>silhouette_max_cells:
            frac=silhouette_max_cells/total
            np_,nr=max(2,int(len(p)*frac)),max(2,int(len(r)*frac))
            p=p[rng.choice(len(p),np_,replace=False)];r=r[rng.choice(len(r),nr,replace=False)]
    else:
        raise ValueError(f'Unknown metric {metric!r}')
    pp,rr,pr=cdist(p,p),cdist(r,r),cdist(p,r)
    np.fill_diagonal(pp,0);np.fill_diagonal(rr,0)
    if metric=='energy': return float(2*pr.mean()-pp.mean()-rr.mean())
    a=np.r_[pp.sum(1)/(len(p)-1),rr.sum(1)/(len(r)-1)]
    b=np.r_[pr.mean(1),pr.mean(0)]
    return float(np.divide(b-a,np.maximum(a,b),out=np.zeros_like(a),
                           where=np.maximum(a,b)!=0).mean())


def _ids(values, expected, label):
    out = tuple(map(str, values))
    if len(out) != expected or len(set(out)) != len(out):
        raise ValueError(f'{label}: count mismatch or duplicate cell identifiers')
    return out


def validate_roles(pool, reference, pool_ids, reference_ids, cohort_ids):
    p, r = np.asarray(pool, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if p.ndim != 2 or r.ndim != 2 or p.shape[1] != r.shape[1] or min(len(p), len(r)) < 2:
        raise ValueError('Incompatible or undersized latent matrices')
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError('Non-finite latent coordinates')
    pi, ri = _ids(pool_ids, len(p), 'pool'), _ids(reference_ids, len(r), 'reference')
    ci = tuple(map(str, cohort_ids))
    if len(ci) != len(set(ci)):
        raise ValueError('Duplicate production cohort identifiers')
    if set(pi) & set(ci):
        raise ValueError('Surplus null pool overlaps the production cohort')
    if not set(ri) <= set(ci):
        raise ValueError('Reference cells are not all in the production cohort')
    if set(pi) & set(ri):
        raise ValueError('Reference/null cell overlap')
    return p, r, pi, ri


class CachedNullMetrics:
    """Pairwise cache reproducing official energy/silhouette subsampling."""
    def __init__(self, pool, reference, pool_ids, reference_ids, cohort_ids,
                 energy_max_cells=300, silhouette_max_cells=5000, max_cache_bytes=2**31):
        p, r, self.pool_ids, self.reference_ids = validate_roles(
            pool, reference, pool_ids, reference_ids, cohort_ids)
        self.pool_size, self.ref_size = len(p), len(r)
        self.energy_max_cells = energy_max_cells
        self.silhouette_max_cells = silhouette_max_cells
        self.z = np.concatenate((p, r))
        self.reference = np.arange(len(p), len(p) + len(r))
        nbytes = len(self.z)**2 * np.dtype(np.float64).itemsize
        self.cache_mode = 'full' if nbytes <= max_cache_bytes else 'cross_only'
        self.distances = None
        self.cross_distances = None
        self.reference_distances = None
        if self.cache_mode == 'full':
            self.distances = cdist(self.z, self.z)
            np.fill_diagonal(self.distances, 0)
            self.cache_bytes = self.distances.nbytes
        else:
            # Large surplus pools need not allocate an M-by-M matrix. The
            # reference/cross matrices are reused; sampled within-arm blocks
            # are computed only after metric-specific subsampling.
            cross_bytes = (len(p)*len(r) + len(r)**2)*8
            if cross_bytes > max_cache_bytes:
                raise MemoryError(f'Cross/reference cache requires {cross_bytes} bytes')
            self.cross_distances = cdist(p,r)
            self.reference_distances = cdist(r,r)
            np.fill_diagonal(self.reference_distances,0)
            self.cache_bytes = cross_bytes

    def score(self, indices, metric, seed=42):
        p, r = np.asarray(indices, dtype=np.int64), self.reference
        if len(p) < 2 or len(set(p)) != len(p) or (p < 0).any() or (p >= self.pool_size).any():
            raise ValueError('Invalid without-replacement pool selection')
        if metric == 'l2':
            delta = self.z[p].mean(0) - self.z[r].mean(0)
            return float(delta @ delta)
        rng = np.random.RandomState(seed)
        if metric == 'energy':
            cap = self.energy_max_cells
            if len(p) > cap:
                p = p[rng.choice(len(p), cap, replace=False)]
            if len(r) > cap:
                r = r[rng.choice(len(r), cap, replace=False)]
        elif metric == 'silhouette':
            total = len(p) + len(r)
            if total > self.silhouette_max_cells:
                frac = self.silhouette_max_cells / total
                np_, nr = max(2, int(len(p)*frac)), max(2, int(len(r)*frac))
                p = p[rng.choice(len(p), np_, replace=False)]
                r = r[rng.choice(len(r), nr, replace=False)]
        else:
            raise ValueError(f'Unknown metric {metric!r}')
        if self.distances is not None:
            pp, rr, pr = (self.distances[np.ix_(p,p)], self.distances[np.ix_(r,r)],
                          self.distances[np.ix_(p,r)])
        else:
            local_r = r-self.pool_size
            pp = cdist(self.z[p],self.z[p]); np.fill_diagonal(pp,0)
            rr = self.reference_distances[np.ix_(local_r,local_r)]
            pr = self.cross_distances[np.ix_(p,local_r)]
        if metric == 'energy':
            return float(2*pr.mean()-pp.mean()-rr.mean())
        a = np.r_[pp.sum(1)/(len(p)-1), rr.sum(1)/(len(r)-1)]
        b = np.r_[pr.mean(1), pr.mean(0)]
        return float(np.divide(b-a, np.maximum(a,b), out=np.zeros_like(a),
                               where=np.maximum(a,b) != 0).mean())


def sample_null(cache, metric, n, draws=200, seed=42, progress=None):
    if not 2 <= n <= cache.pool_size:
        raise ValueError(f'Arm size {n} exceeds without-replacement pool size {cache.pool_size}')
    if draws < 2:
        raise ValueError('At least two null draws required')
    namespace = f'heldout-control-null-v1:{seed}:{metric}:{n}'.encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(namespace).digest()[:8], 'little'))
    values, h = np.empty(draws), hashlib.sha256()
    for j in range(draws):
        ix = rng.choice(cache.pool_size, size=n, replace=False)
        h.update(np.asarray(ix, dtype='<i8').tobytes())
        values[j] = cache.score(ix, metric, seed=seed+j)
        if not np.isfinite(values[j]):raise ValueError('Non-finite null statistic')
        if progress and ((j+1)%20==0 or j+1==draws):
            progress(dict(draws_completed=j+1,draws_total=draws,finite=True,
                          selection_prefix_sha256=h.hexdigest()))
    if not np.isfinite(values).all():
        raise ValueError('Non-finite null statistics')
    mean,sd=float(values.mean()),float(values.std(ddof=1))
    numerical_floor=64*np.finfo(np.float64).eps*max(abs(mean),float(np.max(np.abs(values))),
                                                    np.finfo(np.float64).tiny)
    if sd<=numerical_floor:
        raise ValueError(f'Degenerate null variance for {metric}, n={n}: sd={sd}')
    return dict(mean=mean, sd=sd,
                draws=draws, n=int(n), selection_sha256=h.hexdigest(), values=values)


def standardize_observed(observed, sizes, null_by_size, percentile=5):
    obs, ns = np.asarray(observed, dtype=np.float64), np.asarray(sizes, dtype=np.int64)
    if len(obs) != len(ns) or not np.isfinite(obs).all():
        raise ValueError('Observed score coverage or finiteness failure')
    # Full arm-family frequencies are retained in the SAM-style s0 percentile.
    mu = np.array([null_by_size[int(n)]['mean'] for n in ns])
    sd = np.array([null_by_size[int(n)]['sd'] for n in ns])
    if not np.isfinite(mu).all() or not np.isfinite(sd).all():
        raise ValueError('Non-finite null moments')
    if (sd<=0).any():
        raise ValueError('Degenerate per-size null variance: score undefined')
    s0 = float(np.percentile(sd, percentile))
    if ((sd+s0) <= 0).any():
        raise ValueError('Degenerate null variance: score undefined')
    z = (obs-mu)/(sd+s0)
    return z, mu, sd, s0
