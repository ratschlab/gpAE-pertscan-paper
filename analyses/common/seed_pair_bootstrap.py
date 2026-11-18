"""Two-level bootstrap of a difference of five-seed mean AUPRCs (gpAE minus a reference method).

This is the bootstrap of the benchmark's contrast tables (`scoring/benchmark_tables.py`), with its
functions imported from there and its random streams kept, so that the same draws give the same
intervals for further scopes and settings:

- generators: numpy SeedSequence([20261030, k]).spawn(3) -> pair, seed and cluster streams, k the
  dataset's bootstrap word (`bootstrap_key` of the benchmark tables);
- pairs: B = 10,000 replicates, drawn in chunks of 1,000; within each label stratum as many pairs as
  it holds, with replacement; one draw per replicate shared by every method, seed, statistic and
  scope. A tier scope is a mask on the same replicates, so adding a scope changes no draw;
- seeds: per method, 5 of 5 with replacement (multinomial), drawn for every method of the contrast
  list in sorted order;
- interval: 2.5 and 97.5 percentiles of the replicates that have a positive and a negative pair.

Used by the analyses latent_benchmark and responding_half.
"""
import numpy as np

from scoring.benchmark_tables import DECLARED, EXTRA, boot_ap, ci, draw_pair_weights, perm_test

RNG = 20261030
B = 10000


def generators(bootstrap_key, rng=RNG):
    """(pair, seed, cluster) random generators of a dataset."""
    ss = np.random.SeedSequence([rng, bootstrap_key])
    return [np.random.default_rng(x) for x in ss.spawn(3)]


def boot_methods(Z):
    """The methods of the contrast list that the scores hold, in sorted order."""
    con = [c for c in DECLARED + EXTRA if c[0] in Z["l2"] and c[1] in Z["l2"]]
    return sorted({m for c in con for m in c})


def seed_draws(r_seed, Z, B=B):
    """{method: (B, n_seeds) multiplicities} for every boot method, drawn in sorted order, and the
    number of seeds of each method."""
    nseed = {m: len(Z["l2"][m]) for m in boot_methods(Z)}
    K = {m: r_seed.multinomial(nseed[m], [1 / nseed[m]] * nseed[m], size=B) for m in nseed}
    return K, nseed


def pair_replicates(Z, ref, methods, scopes, strata, r_pair, B=B):
    """AUPRC per replicate {(statistic, scope, method): (B, n_seeds)}, pairs resampled within the
    strata (an array of one label per pair, in the order of ref)."""
    strata = np.asarray(strata)
    strata_idx = [np.flatnonzero(strata == k) for k in sorted(set(strata))]
    n = len(ref)
    return boot_ap(Z, ref, methods, scopes,
                   lambda b: draw_pair_weights(r_pair, strata_idx, n, b), B)


def two_level(AP, K, nseed, stat, scope, a, b):
    """Replicates of mean AUPRC(a) - mean AUPRC(b), pairs and seeds resampled."""
    return ((K[a] * AP[(stat, scope, a)]).sum(1) / nseed[a]
            - (K[b] * AP[(stat, scope, b)]).sum(1) / nseed[b])


def contrast(per_seed, stat, scope, a, b, rep):
    """Difference of five-seed means with its two-level CI.

    per_seed  {seed: AUPRC} of a and of b: dict(a=..., b=...)
    rep       the bootstrap replicates of the difference (two_level)
    """
    va = np.array([per_seed["a"][s] for s in sorted(per_seed["a"])])
    vb = np.array([per_seed["b"][s] for s in sorted(per_seed["b"])])
    lo, hi = ci(rep)
    return dict(statistic=stat, scope=scope, contrast=f"{a} - {b}", A=a, B=b, mean_A=va.mean(),
                mean_B=vb.mean(), delta=perm_test(va, vb)[0], ci_lo=lo, ci_hi=hi,
                boot_se=float(np.nanstd(rep, ddof=1)), boot_n_nan=int((~np.isfinite(rep)).sum()),
                wins_cross_seed=f"{int(sum(x > y for x in va for y in vb))}/{len(va) * len(vb)}",
                n_seeds_A=len(va), n_seeds_B=len(vb))
