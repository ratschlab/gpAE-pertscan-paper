# The benchmark against labels that do not use pertscan

The labels of the latent benchmark (Fig. 4a) are pertscan's calls. This folder scores the same
per-pair statistics against labels made without pertscan, where a pair is positive when it has at
least one Wilcoxon DEG. It feeds Supplementary Table 10, which leaves out Santinha (its positives
come from arrayed validation) and the foundation models.

| script | what it does |
|---|---|
| `summarise.py` | AUPRC of each method's l2, energy and silhouette z against the Wilcoxon labels |

```
python scripts/fetch_data.py --out <dir> --only wilcoxon_labels
python -m analyses.wilcoxon_labels.summarise --inputs <dir> --out-dir <out>
```

`summarise.py` writes `supp_table_10.tsv` from the per-pair z of
[`latent_benchmark`](../latent_benchmark/) and the DEG counts of [`labels/`](../../labels/).
