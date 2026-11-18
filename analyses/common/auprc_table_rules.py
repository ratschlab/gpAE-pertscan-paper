"""Printing rules of the AUPRC tables of the latent benchmark (Fig. 4a, Supplementary Tables 4, 5, 9
and 10).

Per column (dataset x statistic x scope):
- decimals: 2, or 3 when the column maximum ties another row at 2 decimals but not at 3;
- bold: every row whose mean, printed at those decimals, equals the printed maximum; the maximum is
  taken over every row with a value (trained methods, PCA and the foundation models);
- chance: positives / (positives + negatives) of the scope, printed with 3 decimals.

The dagger marks gpAE-NB's Frangieh silhouette, which is partly in-sample: on cells withheld from
training its AUPRC is lower (Supplementary Table 7; the numbers are written by
analyses/heldout_ablation_budget). The mark is set by hand from that table.

Used by the analyses latent_benchmark, heldout_control_null and wilcoxon_labels.
"""

DAGGER = {("gpAE-NB", "frangieh", "silhouette")}      # (method, dataset, statistic)


def decimals(values):
    """2 or 3 decimals for a column of mean AUPRCs (an iterable of floats)."""
    v = list(values)
    best = max(v)
    n2 = sum(f"{x:.2f}" == f"{best:.2f}" for x in v)
    n3 = sum(f"{x:.3f}" == f"{best:.3f}" for x in v)
    return 3 if n2 > n3 else 2


def bold_set(means, nd):
    """The rows (keys of means) whose printed mean equals the printed column maximum."""
    top = f"{max(means.values()):.{nd}f}"
    return {m for m, x in means.items() if f"{x:.{nd}f}" == top}


def chance(n_pos, n_neg):
    return n_pos / (n_pos + n_neg)


def shown(x, nd):
    return f"{x:.{nd}f}"


def shown_sd(sd, nd):
    return f"±{sd:.{nd}f}"


# ------------------------------------------------------------------------------ tables of cells
DATASET_NAME = {"shi": "Shi", "santinha": "Santinha", "frangieh": "Frangieh",
                "replogle_essential": "Replogle essential",
                "replogle_genome_wide": "Replogle genome-wide"}
STAT_NAME = {"l2": "l2 distance", "energy": "energy distance", "silhouette": "silhouette"}
TIER_NAME = {"ALL": "all", "STRONG": "strong", "MID": "mid", "WEAK": "weak"}
STATS = ["l2", "energy", "silhouette"]
SCOPES = ["ALL", "STRONG", "MID", "WEAK"]
COLUMNS = ["dataset", "statistic", "tier", "method", "row_group", "n_seeds", "auprc_mean",
           "auprc_sd", "n_pos", "n_neg", "chance", "decimals", "shown_mean", "shown_sd", "bold",
           "dagger"]


def format_cells(cells, rows, datasets, row_group):
    """The printed table of a set of AUPRC cells.

    cells       one row per dataset (ds), statistic (stat), scope and method, with mean, sd (NaN for
                one fit), n_seeds, n_pos and n_neg
    rows        the table's rows (methods) in order; a row missing from a column prints '–'
    datasets    dataset keys in order
    row_group   method -> the group named in the table (trained, PCA, foundation model)
    """
    import numpy as np
    import pandas as pd

    cells = cells.copy()
    cells["chance"] = cells.n_pos / (cells.n_pos + cells.n_neg)
    parts = []
    for _, g in cells.groupby(["ds", "stat", "scope"], sort=False):
        g = g.copy()
        means = dict(zip(g.method, g["mean"]))
        nd = decimals(means.values())
        best = bold_set(means, nd)
        g["decimals"] = nd
        g["shown_mean"] = [shown(x, nd) for x in g["mean"]]
        g["shown_sd"] = ["" if np.isnan(s) else shown_sd(s, nd) for s in g["sd"]]
        g["bold"] = g.method.isin(best)
        r = g.iloc[0]
        gaps = [dict(ds=r.ds, stat=r.stat, scope=r.scope, method=m, mean=np.nan, sd=np.nan,
                     n_seeds=0, n_pos=r.n_pos, n_neg=r.n_neg, chance=r.chance, decimals=nd,
                     shown_mean="–", shown_sd="", bold=False)
                for m in rows if m not in set(g.method)]
        parts.append(pd.concat([g, pd.DataFrame(gaps)], ignore_index=True) if gaps else g)
    c = pd.concat(parts, ignore_index=True)
    c["dagger"] = [(m, ds, st) in DAGGER for m, ds, st in zip(c.method, c.ds, c.stat)]
    c["order"] = (c.ds.map(datasets.index) * 1000 + c.stat.map(STATS.index) * 100
                  + c.scope.map(SCOPES.index) * 20 + c.method.map(rows.index))
    c = c.sort_values("order")
    c["dataset"] = c.ds.map(DATASET_NAME)
    c["statistic"] = c.stat.map(STAT_NAME)
    c["tier"] = c.scope.map(TIER_NAME)
    c["row_group"] = c.method.map(row_group)
    c = c.rename(columns={"mean": "auprc_mean", "sd": "auprc_sd"})
    return c[COLUMNS].reset_index(drop=True)
