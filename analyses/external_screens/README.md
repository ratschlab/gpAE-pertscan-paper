# pertscan and the E-test in eight further published screens

This folder compares pertscan and the E-test in eight further published CRISPR screens from seven
studies. For each screen it counts the perturbations each test calls, splits them into call groups
and scores both tests against an endpoint measured independently of the screen's transcriptomes.
It feeds Supplementary Table 3.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Supplementary Table 3 |
| `plan_families.py` | checks the testing families and writes the E-test task lists (cluster) |
| `collect_families.py` | stacks the E-test tables of a screen's families into one table (cluster) |
| `score_screens.py` | forms the calls and call groups and scores the independent endpoints |

Both tests run within testing families, the cell types, conditions, donors, GEM groups or libraries
of a screen. The E-test of each family uses the scripts of
[`baselines/etest/`](../../baselines/etest/). The screens and their public data:

| screen | GEO series |
|---|---|
| Datlinger | GSE92872 |
| Jost | GSE132080 |
| Norman | GSE133344 |
| Papalexi | GSE153056 |
| Schmidt | GSE190604 |
| Shifrut | GSE119450 |
| Tian CRISPRi, Tian CRISPRa | GSE152988 |

```
python scripts/fetch_data.py --out <dir> --only external_screens
python -m analyses.external_screens.summarise --inputs <dir> --out-dir <out>
```

`summarise.py` recomputes the calls, call groups and endpoint scores with `score_screens.py`.
