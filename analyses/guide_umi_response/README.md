# Guide UMI counts and the per-cell response

This folder asks whether a guide-labeled cell's guide UMI count tracks its transcriptional
response. Per (cell type, perturbation) pair, it takes the Spearman correlation between each cell's
cross-fitted perturbation score from [`posterior_response`](../posterior_response/) and its guide
UMI count. It feeds Supplementary Fig. 2a (Santinha) and 2b (Shi), the two datasets with guide UMI
counts.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Supplementary Fig. 2 and the counts of its caption |
| `guide_umi_columns.py` | extracts guide, UMI and library columns from the model inputs (cluster) |

```
python scripts/fetch_data.py --out <dir> --only guide_umi_response
python -m analyses.guide_umi_response.summarise --inputs <dir> --out-dir <out>
```
