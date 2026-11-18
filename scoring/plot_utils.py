"""Small helpers of the latent scorer: the float32 cast of the latent and its diagnostic plots.

``to_dense`` decides a number: the scorer reads every latent through it, so the latent is cast to
float32 before it is promoted to float64. The other functions only draw the diagnostic plots
(ROC and precision-recall curves, z against arm size, positives against negatives).

Needs numpy and matplotlib.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


# Method color palette (for benchmarking across methods)
METHOD_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]


def to_dense(X):
    """Convert sparse matrix to dense float32 array."""
    if hasattr(X, "toarray"):
        return X.toarray().astype(np.float32)
    return np.asarray(X, dtype=np.float32)


def save_fig(fig, out_dir, name, fmt="pdf", dpi=150):
    """Save figure and close."""
    path = os.path.join(out_dir, f"{name}.{fmt}")
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    print(f"  saved: {path}")


def safe_ct(ct):
    """Sanitize cell type name for filenames."""
    return ct.replace(" ", "_").replace("/", "_")


def nice_violin(ax, data_list, positions, colors, labels):
    """Draw a violin plot with scatter overlay, mean (bold) and median (dashed).

    Parameters
    ----------
    ax : matplotlib Axes
    data_list : list of 1-D arrays
    positions : list of x positions
    colors : list of colors (one per dataset)
    labels : list of x-tick labels
    """
    for i, (vals, pos, color) in enumerate(zip(data_list, positions, colors)):
        if len(vals) == 0:
            continue
        # Violin body
        parts = ax.violinplot([vals], positions=[pos], showmeans=False,
                              showmedians=False, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(0.25)

        # Scatter overlay
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(pos + jitter, vals, color=color, alpha=0.6, s=12,
                   edgecolors="none", zorder=3)

        # Mean -- bold solid line
        mean_val = np.mean(vals)
        ax.hlines(mean_val, pos - 0.3, pos + 0.3, colors="black",
                  linewidths=2.0, zorder=4)
        # Median -- dashed line
        median_val = np.median(vals)
        ax.hlines(median_val, pos - 0.3, pos + 0.3, colors="black",
                  linewidths=1.5, linestyles="dashed", zorder=4)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)


def tp_fp_violins(per_pert, metrics, out_dir, prefix, fmt="pdf", dpi=150,
                  method_col="method", ct_col="cell_type", tp_col="is_tp",
                  eval_col="in_eval", normalized=False):
    """One figure per cell type of TP-vs-FP metric distributions, per method.

    Reads the per-(cell type, perturbation) table of the scorer (with ``is_tp`` / ``in_eval``
    columns). ``metrics`` = metric column names; ``normalized=True`` divides each method's values
    by its FP mean. Writes one file per cell type, ``{prefix}[_norm]_{ct}.{fmt}``, into
    ``out_dir``.
    """
    import os
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [m for m in metrics if m in getattr(per_pert, "columns", [])]
    if not metrics or len(per_pert) == 0:
        return
    df = per_pert[per_pert[eval_col].astype(bool)] if eval_col in per_pert.columns else per_pert
    if len(df) == 0:
        return
    methods = list(dict.fromkeys(df[method_col])) if method_col in df.columns else ["all"]
    cts = sorted(df[ct_col].unique())
    os.makedirs(out_dir, exist_ok=True)
    suffix = "_norm" if normalized else ""

    for ct in cts:
        ct_df = df[df[ct_col] == ct]
        ncols = 2
        nrows = max(1, (len(metrics) + ncols - 1) // ncols)
        panel_w = max(7, 1.8 * max(1, len(methods)))
        fig, axes = plt.subplots(nrows, ncols, figsize=(panel_w * ncols, 5.5 * nrows),
                                 squeeze=False)
        for mi, metric in enumerate(metrics):
            ax = axes[mi // ncols, mi % ncols]
            data_list, positions, colors, labels = [], [], [], []
            pos = 0
            for method in methods:
                m_df = (ct_df if method_col not in ct_df.columns
                        else ct_df[ct_df[method_col] == method])
                fp_vals = m_df[~m_df[tp_col].astype(bool)][metric].dropna().values.astype(float)
                tp_vals = m_df[m_df[tp_col].astype(bool)][metric].dropna().values.astype(float)
                if normalized:
                    denom = np.mean(fp_vals) if (len(fp_vals) and np.mean(fp_vals) != 0) else 1.0
                    fp_vals, tp_vals = fp_vals / denom, tp_vals / denom
                data_list.extend([fp_vals, tp_vals])
                positions.extend([pos, pos + 1])
                colors.extend(["firebrick", "steelblue"])
                labels.extend([f"FP\n{method}", f"TP\n{method}"])
                pos += 3
            nice_violin(ax, data_list, positions, colors, labels)
            ax.set_title(metric + (" (FP-normalized)" if normalized else ""), fontsize=10)
        for mi in range(len(metrics), nrows * ncols):
            axes[mi // ncols, mi % ncols].set_visible(False)
        fig.suptitle(f"{prefix} -- {ct} -- TP vs FP", fontsize=12)
        fig.tight_layout()
        safe = str(ct).replace(" ", "_").replace("/", "_")
        fig.savefig(os.path.join(out_dir, f"{prefix}{suffix}_{safe}.{fmt}"), dpi=dpi)
        plt.close(fig)


def get_method_color(method_idx):
    """Get a consistent color for a method by index."""
    return METHOD_COLORS[method_idx % len(METHOD_COLORS)]
