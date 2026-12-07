# Reconstruction fidelity of every method

This folder summarizes how well each method reconstructs the expression of its training cells on
the five datasets. Every fit decodes the same 10,000 cells of its dataset and is scored by
[`scoring/reconstruction/`](../../scoring/reconstruction/). It feeds Fig. 6c and Supplementary
Tables 12a–c and 13, whose zero-fraction row comes from
[`zero_fraction_mechanism`](../zero_fraction_mechanism/).

| script | what it does |
|---|---|
| `summarise.py` | tables of Fig. 6c and Supplementary Tables 12a–c and 13, and the text numbers |
| `pca_reconstruction.py` | reconstructs the benchmark cells from the Fig. 4 PCA fit (cluster) |
| `pca_table.py` | collects the scores of the PCA reconstructions into one table |
| `w1_floor.py` | the finite-sample floor of the per-gene W1, for a side table (cluster) |
| `side_tables.py` | side tables that no number of the paper uses |

```
python scripts/fetch_data.py --out <dir> --only reconstruction_metrics
python -m analyses.reconstruction_metrics.summarise --inputs <dir> --out-dir <out>
```

The main text's "on average 38–53% closer than the other distributional decoders" compares the
bars of Fig. 6c, the geometric means of the five dataset medians. It comes from the rows of
`text_numbers.tsv` marked `main text, Fig. 6c`. Each script's docstring gives an example command.
