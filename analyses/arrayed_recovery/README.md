# Recovery of Santinha's arrayed reference genes

The Santinha study validated three perturbations in arrayed experiments and reported their
differentially expressed genes per cell type. This folder counts how many of these reference genes
gpAE–Welch, Welch and Wilcoxon recover from the pooled screen at a matched empirical FDR, and how
precise their gene rankings are. It feeds Fig. 5b, Supplementary Fig. 5a and 5b and the gene
counts of the main text.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Fig. 5b, Supplementary Fig. 5 and the text's counts |
| `recovery.py` | the reference genes each test recovers at a matched empirical FDR (Fig. 5b) |
| `precision_curves.py` | the precision of each test's top N genes (Supplementary Fig. 5) |

`recovery.py` and `precision_curves.py` read the gpAE–Welch tables of the ten Santinha runs of
[`training/`](../../training/), gpAE-NB and gpAE-CRPS with five seeds each, which are not in the
deposit. The Welch and Wilcoxon tests come from [`labels/deg_counts/`](../../labels/deg_counts/).

```
python scripts/fetch_data.py --out <dir> --only arrayed_recovery
python -m analyses.arrayed_recovery.summarise --inputs <dir> --out-dir <out>
```
