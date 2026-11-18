# Label tables

This folder holds the label tables of the five datasets, as the analyses read them, and
[`labels/`](../), [`deg_counts/`](../deg_counts/) and [`tiers/`](../tiers/) say how they are made.
The calls are the pertscan results of Fig. 1d, Fig. 2 and Extended Data Figs. 1e and 2, the DEG
counts feed Fig. 2b and Supplementary Table 10, and the tiers feed Figs. 3f, 4b, 4c and 5a,
Extended Data Figs. 3–5, Supplementary Figs. 2, 4 and 6 and Supplementary Tables 2, 4 and 5.

| file | what it holds |
|---|---|
| `<dataset>/significance/pval_df_<partition>.tsv` | pertscan's q-value of each tested pair |
| `<dataset>/stats/` | the per-pair statistics and cell counts of the label run |
| `<dataset>/deg_counts.tsv` | the Wilcoxon DEG counts of each pair |
| `<dataset>/tiers.csv`, `tiers_detail.csv` | ED or ND and the tier of each benchmark pair |
| `replogle_*/replogle_*_excluded_genes.tsv` | the genes the labels exclude besides the own target |
| `replogle_genome_wide/benchmark_pairs.tsv` | the benchmark pairs and their cell counts |
| `santinha/validated_pairs.csv` | santinha's positives, the 12 arrayed-validated pairs |
| `santinha/gene_tests.md5` | the md5 of Santinha's 87 gene-test tables |
| `supp_table_2.tsv` | the source data of Supplementary Table 2 |

The partition is the cell type, the Frangieh culture condition or K562, in a column that keeps
pertscan's name `cell_type`. The larger files `santinha/arrayed_truth.csv` (the arrayed reference
genes of Fig. 5b and Supplementary Fig. 5), `santinha/gene_tests/`,
`replogle_genome_wide/wilcoxon_per_arm.tsv` and `replogle_genome_wide/stats/sam_fdr_df.tsv` are in
the data deposit, and `scripts/fetch_data.py` puts them at the same paths under its output folder.

In `shi/stats/`, the q-values are those of the labels, but for L4-5 IT CTX Glut and Pvalb Gaba the
z-scores and null moments come from a run that kept the own target. No reported number uses the
Shi z-scores.
