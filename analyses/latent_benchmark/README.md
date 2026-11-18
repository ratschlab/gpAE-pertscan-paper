# The latent-space benchmark

This folder scores how well each method's latent space separates the pairs that pertscan detects
from those it does not, by the AUPRC of the l2 distance, energy distance and silhouette z-scores of
[`scoring/`](../../scoring/), over all pairs and per effect tier. It feeds Fig. 4a–c, Extended Data
Fig. 4a and 4b, Supplementary Fig. 4a, 4b and 6 and Supplementary Tables 4 and 5a–c.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of all these paper items |
| `tiers.py` | the tier contrasts of Fig. 4b and Extended Data Fig. 4b with bootstrap CIs |
| `curves.py` | precision-recall and ROC curves on fixed grids |
| `foundation.py` | reads the per-pair z of the foundation models |

The dagger of Fig. 4a, Extended Data Fig. 4b and Supplementary Tables 4 and 5c comes from
[`heldout_ablation_budget`](../heldout_ablation_budget/).

```
python scripts/fetch_data.py --out <dir> --only latent_benchmark
python -m analyses.latent_benchmark.summarise --inputs <dir> --out-dir <out>
```

Each output is named after its paper item, such as `fig_4a.tsv` or `supp_table_5a.tsv`, and
`text_numbers.tsv` holds the counts behind the main-text claim of Fig. 4a. Most of the run time is
the bootstrap, and a smaller `--n-boot` gives a quick look.
