# Effect tiers

Every positive pair (pertscan ED, or for Santinha one of the 12 arrayed-validated pairs) is weak,
mid or strong by its number of Wilcoxon DEGs, and every other pair is not detected (ND). The tier
tables in [`../tables/`](../tables/) feed Figs. 3f, 4b, 4c and 5a, Extended Data Figs. 3–5,
Supplementary Figs. 2, 4 and 6 and Supplementary Tables 2, 4 and 5.

| script | what it does |
|---|---|
| `tier_rule.py` | the tier rule, and a table from the model input, labels and gene tests |
| `tiers_from_counts.py` | the same table from the labels, the cell counts and a DEG count table |
| `null_element_labels.py` | a Replogle label set with every non-targeting element negative |
| `build_tiers_replogle_genome_wide.py` | the Replogle genome-wide table |
| `build_tiers_santinha.py` | the Santinha table |
| `supp_table_2.py` | Supplementary Table 2 from the five tier tables |

```bash
python -m labels.tiers.tiers_from_counts \
    --sig-dir labels/tables/replogle_essential/significance \
    --cell-counts labels/tables/replogle_essential/stats/cell_counts.tsv \
    --deg-counts labels/tables/replogle_essential/deg_counts.tsv --count-column n_deg_all \
    --partition K562 --null-prefix NTCelem_ --out replogle_essential_tiers.csv
python -m labels.tiers.supp_table_2 --out supp_table_2.tsv
```

Each script's docstring has an example. Shi and Frangieh take `--count-column n_deg_incl`, and
Frangieh takes `--null-prefix ONE_NON-GENE_SITE_`.
