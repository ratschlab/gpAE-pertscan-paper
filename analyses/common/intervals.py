"""Binomial confidence intervals used by several analyses.

`wilson` is the Wilson score interval of the semi-synthetic power curves (Fig. 1c, Supplementary
Fig. 1e, 1f) and of the pseudo-perturbation rates of Supplementary Table 1. Both figures computed it
with this formula, so the values are the same to the last bit.

Example:
    >>> from analyses.common.intervals import wilson
    >>> wilson(47, 100)
"""
import math

Z95 = 1.959963984540054          # the 97.5% quantile of the standard normal


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n trials, clipped to [0, 1]; (nan, nan) when n
    is 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)
