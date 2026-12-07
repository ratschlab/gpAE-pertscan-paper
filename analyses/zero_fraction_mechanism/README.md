# Why the hurdle-CRPS decoder reconstructs zero fractions better

The hurdle-CRPS decoder models whether a gene is zero separately from its positive values, while
the negative-binomial (NB) decoder ties the zero mass to the mean and the dispersion. This folder
compares the two per gene on the reconstructions of
[`reconstruction_metrics`](../reconstruction_metrics/), in two contrasts that change only the
likelihood (CRPS against NB-VAE, gpAE-CRPS against gpAE-NB). It feeds Extended Data Fig. 6a–d, the
zero-fraction row of Supplementary Table 13 and the numbers the main text quotes from them.
Extended Data Fig. 6a draws the first contrast and 6b both. 6d shows two genes that NB-VAE
reconstructs better.

| script | what it does |
|---|---|
| `summarise.py` | writes the tables of Extended Data Fig. 6a–d and Supplementary Table 13 |
| `make_manifest.py` | lists every decoded fit with its decode and score folders (cluster) |
| `extract_per_gene.py` | per-gene statistics of each fit and values of candidate genes (cluster) |
| `extract_values.py` | seed-42 values of further candidate genes (cluster) |

```
python scripts/fetch_data.py --out <dir> --only zero_fraction_mechanism
python -m analyses.zero_fraction_mechanism.summarise --inputs <dir> --out-dir <out>
```

The extraction reads the decodes and scores of
[`scoring/reconstruction/`](../../scoring/reconstruction/). `candidate_genes.json` and
`candidate_genes_more.json` list the genes whose values it keeps, and each script's docstring
gives an example command.
