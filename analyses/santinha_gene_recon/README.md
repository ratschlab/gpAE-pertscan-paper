# Per-gene reconstructions of Santinha

This folder measures how well each method reconstructs single genes of Santinha, on the seed-42
decodes of the reconstruction benchmark. It computes the QQ plots of Fig. 6a, the per-gene W1 of
Fig. 6b, the per-gene CRPS advantage against the NB misfit of Fig. 6d and the two example genes of
Fig. 6e.

| script | what it does |
|---|---|
| `summarise.py` | writes the tables of Fig. 6a, 6b, 6d and 6e and the numbers they print |
| `extract_genes.py` | quantiles, W1 and NB misfit of gpAE, NB-VAE, CRPS and MSE-AE (cluster) |
| `extract_quantiles.py` | quantiles and W1 of scVI-NB and scVI-ZINB (cluster) |
| `per_gene_w1.py` | per-gene W1 of the methods of Fig. 6b, with its sampling floor (cluster) |

```
python scripts/fetch_data.py --out <dir> --only santinha_gene_recon
python -m analyses.santinha_gene_recon.summarise --inputs <dir> --out-dir <out>
```

The extraction scripts take each fit as `NAME=<decode dir>@<score dir>`, the folders of
[`scoring/reconstruction/`](../../scoring/reconstruction/) named `santinha__<method>__s42` (with
`__renorm` for draws renormalised to 10,000 counts per cell). The PCA decode
`santinha__pca__fixed42` comes from [`reconstruction_metrics`](../reconstruction_metrics/), and
`candidate_genes.txt` lists the genes whose per-cell values are kept.
