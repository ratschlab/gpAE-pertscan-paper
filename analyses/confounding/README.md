# Perturbation labels and sample covariates on Shi

pertscan's null shuffles perturbation labels between the cells of a cell type. It is too narrow if
a perturbation's cells came mainly from some animals, libraries or batches. This folder checks the
Shi labels for this in the three parts of Supplementary Table 14.

| script | what it does |
|---|---|
| `summarise.py` | writes Supplementary Table 14a–c |
| `label_concentration.py` | concentration of each perturbation's cells over the covariates (14a) |
| `within_animal_comparison.py` | compares the two pertscan runs of part b (14b) |
| `adjusted_replication.py` | replication of pertscan-only calls in other cell types (14c) |

Part b compares two pertscan runs (cluster) on TH Prkcd Grin2c Glut with
[`labels/configs/shi.yaml`](../../labels/configs/shi.yaml), the second with `--strata-column source`
(the animal). `within_animal_comparison.py` writes the numbers of part b, which `summarise.py`
reads from `within_animal_permutation.tsv` in this folder or from the file given by `--part-b`.

```
python scripts/fetch_data.py --out <dir> --only confounding
python -m analyses.confounding.summarise --inputs <dir> --out-dir <out>
# part b: the two pertscan runs, then their comparison
pertscan run --config labels/configs/shi.yaml --cell-types "151 TH Prkcd Grin2c Glut" \
    --n-reps 1001 --stats-dir partb/global/stats --significance-dir partb/global/significance
pertscan run --config labels/configs/shi.yaml --cell-types "151 TH Prkcd Grin2c Glut" \
    --n-reps 1001 --strata-column source --stats-dir partb/within_animal/stats \
    --significance-dir partb/within_animal/significance
python -m analyses.confounding.within_animal_comparison \
    --global-run partb/global/stats/sam_fdr_df.tsv \
    --within-run partb/within_animal/stats/sam_fdr_df.tsv --out within_animal_permutation.tsv
```
