# The E-test and pertscan one component at a time

pertscan and the E-test differ in feature space, statistic, permutation null and calibration. This
folder changes one component at a time on Santinha and runs the shared-space ablation on every
dataset but Replogle genome-wide. It feeds Extended Data Fig. 2a, the shared-space bars of Extended
Data Fig. 2b and Supplementary Table 1.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Extended Data Fig. 2a, 2b and Supplementary Table 1 |
| `santinha_variants.py` | the E-test on Santinha with four PCA settings |
| `prepare_shi.py` | extracts the Shi label input per cell type for the ablation (cluster) |
| `prepare_partitions.py` | the same for Frangieh and Replogle essential (cluster) |
| `shared_space.py` | pertscan's null and FDR on the energy distance in a shared PCA (cluster) |
| `shared_space_core.py` | the shared PCA and the distances that the ablation uses |
| `shared_space_tables.py` | the tables of the ablation on Santinha and Shi |
| `shared_space_tables_frangieh_replogle.py` | the same for Frangieh and Replogle essential |
| `decompose.py` | every combination of basis, statistic and null on Santinha at 100 PCs (cluster) |
| `decomposition_tables.py` | the tables of these combinations for Supplementary Table 1 (cluster) |

The E-test runs come from [`baselines/etest/`](../../baselines/etest/), the pair and master tables
from [`pertscan_vs_etest`](../pertscan_vs_etest/).

```
python scripts/fetch_data.py --out <dir> --only etest_ablations
python -m analyses.etest_ablations.summarise --inputs <dir> --out-dir <out>
```
