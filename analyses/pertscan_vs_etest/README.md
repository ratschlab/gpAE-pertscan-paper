# pertscan against the scPerturb E-test on the five datasets

This folder compares the calls, DEGs, true-negative calls and external recall of pertscan and the
scPerturb E-test on the five datasets. It feeds Fig. 1d, 2a, 2b and 2d, Extended Data Fig. 1e and
2d, the pertscan and E-test bars of Extended Data Fig. 2b, the call groups of Fig. 2c and Extended
Data Fig. 2c, the Wilcoxon labels of Supplementary Table 10 and the real screens of Supplementary
Note 1.

| script | what it does |
|---|---|
| `summarise.py` | writes one table per paper item and `text_numbers.tsv` |
| `calls.py` | the call rules, shared with `call_evidence` and `pc_capture` |
| `build_santinha_pairs.py` | Santinha pair table of Fig. 1d (inputs not deposited) |
| `build_tables.py` | master and panel tables of Shi, Santinha, Frangieh and Replogle essential |
| `annotate_genome_wide.py` | genome-wide table with this paper's runs (inputs not deposited) |
| `genome_wide_calls.py` | calls, true-negative calibration and growth of Replogle genome-wide |
| `same_false_calls.py` | Supplementary Note 1: both tests at the same number of true-negative calls |

```
python scripts/fetch_data.py --out <dir> --only pertscan_vs_etest
python -m analyses.pertscan_vs_etest.summarise --inputs <dir> --out-dir <out>
```

For Supplementary Note 1, `same_false_calls.py` also reads the held-out-half tables of
[`call_evidence`](../call_evidence/), which `--only pertscan_vs_etest` fetches as well.

`build_tables.py` rebuilds the master tables, also read by [`call_evidence`](../call_evidence/)
and [`pc_capture`](../pc_capture/), from the deposit's `analyses/pertscan_vs_etest/build_inputs/`.
It also needs Supplementary Table 2 of the Frangieh screen's publication, saved there as
`frangieh/external/frangieh_supplement.xlsx` (https://doi.org/10.1038/s41588-021-00779-1).
