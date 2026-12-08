# How much of each perturbation's mean expression change the E-test's PCs retain

The E-test scores every perturbation in the first 50 principal components of its cell type or
condition, while pertscan scores each perturbation on its own top genes. This folder measures, for
every gene-targeting perturbation of Shi, Frangieh and Replogle essential, the fraction of its mean
expression change retained in the E-test's 50-PC space, and compares the call groups. It feeds
Extended Data Fig. 2c and the sentence of the text that pertscan-only calls retained less of their
change in the E-test's PCs than pairs called by both tests.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Extended Data Fig. 2c and the text's medians |
| `pc_capture.py` | retained fractions of each pair and of size-matched control splits (cluster) |

```
python scripts/fetch_data.py --out <dir> --only pc_capture
python -m analyses.pc_capture.summarise --inputs <dir> --out-dir <out>
```

`summarise.py` writes the shares, box statistics and noise levels (`ed_fig2c_*.tsv`) and
`text_numbers.tsv`. It reads the shares from the master tables of
[`pertscan_vs_etest`](../pertscan_vs_etest/), whose `build_tables.py` joins the `pc_capture.py`
runs to the call groups. The docstring of `pc_capture.py` gives an example run.
