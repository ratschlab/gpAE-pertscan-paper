# Labels

pertscan calls each (cell type, perturbation) pair of the five datasets effect-detected (ED) or
not, and the positives (the ED pairs, or for Santinha the 12 pairs validated in arrayed
experiments) are tiered weak, mid or strong by their number of Wilcoxon DEGs. These labels are the
ground truth of every benchmark (Figs. 3f, 4 and 5a, Extended Data Figs. 3–5, Supplementary
Figs. 2, 4 and 6, Supplementary Tables 4–11) and give Supplementary Table 2. The calls are also the
pertscan results of Fig. 1d, Fig. 2 and Extended Data Figs. 1e and 2.

| folder | what it holds |
|---|---|
| [`configs/`](configs/) | the pertscan config of each dataset |
| [`deg_counts/`](deg_counts/) | the per-gene tests of every pair and the Wilcoxon DEG counts |
| [`tiers/`](tiers/) | the scripts that build the tiers and Supplementary Table 2 |
| [`replogle_essential_gate/`](replogle_essential_gate/) | the Replogle essential calibration gate |
| [`tables/`](tables/) | the label tables the analyses read |

```bash
pertscan run --config labels/configs/frangieh.yaml --write-master
pertscan run --config labels/configs/replogle_essential.yaml --write-master \
    --exclude-genes-tsv labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv
```

Each config reads the label input of [`data_prep/`](../data_prep/) (set `data.h5ad`, or run from
its folder) and writes to `results/labels/<dataset>/`, in the layout of [`tables/`](tables/).
