# pertscan and the E-test on semi-synthetic screens

This folder tests pertscan on screens with effects planted into real control cells, so that every
call can be checked against the truth. Set A varies the effect size and set B the number of
affected genes, both crossed with 25 to 500 cells per perturbation. It computes pertscan's power,
realized FDR and false calls, and the power of the scPerturb E-test at 50 and 100 principal
components, for Fig. 1b, 1c, Extended Data Fig. 1a–d, Supplementary Fig. 1a–f and the simulations
of Supplementary Note 1.

| script | what it does |
|---|---|
| `summarise.py` | writes one table per paper item and `text_numbers.tsv` |
| `extract_cell_pool.py` | extracts the cell pool, one Shi cell type's controls (cluster) |
| `run_screen.py` | builds one screen and runs pertscan at every number of top genes (cluster) |
| `rotate.py` | partial rotation of the null perturbations, for false calls by size (cluster) |
| `aggregate.py` | realized FDR and power per design cell over a set of screens (cluster) |
| `tables_set_a.py` | tables T02–T04 and T09 of set A |
| `tables_set_b.py` | tables T26–T35 of set B |
| `check_screen_identity.py` | checks that a regenerated screen equals the stored one (cluster) |
| `pair_etest.py` | pairs the 50-PC E-test with pertscan on the same screens (T22, T23) |
| `tables_by_level.py` | power and FDR by design level (Q3, Q4) |
| `etest_100_pcs.py` | the E-test at 100 PCs against 50 PCs and pertscan |

```
python scripts/fetch_data.py --out <dir> --only semisynthetic_benchmark
python -m analyses.semisynthetic_benchmark.summarise --inputs <dir> --out-dir <out>
```

The screens are built with `pertscan.simulate`, and the E-test runs use the runners of
[`baselines/etest/`](../../baselines/etest/). The cell pool comes from the Shi data of
[`data_prep/`](../../data_prep/), and [`sim_ladders`](../sim_ladders/) builds its screens from the
same pool. Each script's docstring gives an example command.
