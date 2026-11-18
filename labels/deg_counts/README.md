# Gene tests and DEG counts

Each (cell type, perturbation) pair is tested gene by gene against the controls of its cell type,
and the Wilcoxon DEG counts give the tiers ([`../tiers/`](../tiers/)). Counted without the own
target, and for the Replogle screens without the excluded genes, they give Fig. 2b and
Supplementary Table 10. The per-pair tables are also the Welch and Wilcoxon baselines of Fig. 5a,
5b and Extended Data Fig. 5a.

| script | what it does |
|---|---|
| `gene_tests.py` | Welch and Wilcoxon tests of every gene of every pair, one table per pair |
| `make_count_table.py` | the DEG count of each table in a folder of gene-test tables |
| `recount_without_target.py` | the counts without the own target (Shi, Santinha, Frangieh) |
| `replogle_essential_deg_counts.py` | the counts without the excluded genes (Replogle essential) |
| `streaming_wilcoxon.py` | library code for one-pass Wilcoxon tests against the controls |
| `streaming_deg_counts.py` | the streamed Wilcoxon tests and DEG counts (Replogle genome-wide) |
| `count_without_listed.py` | the count without the excluded genes (Replogle genome-wide) |

```bash
python -m labels.deg_counts.gene_tests --h5ad frangieh_label_input.h5ad \
    --cell-type-column cell_type --perturbation-column perturbation --control control \
    --cell-types untreated IFNg coculture \
    --variance-moderation s0 --se-moderation-quantile 0.05 --out-dir <dir>
python -m labels.deg_counts.make_count_table --deg-dir <dir>/s0_q0.05 --out frangieh_counts.tsv
python -m labels.deg_counts.recount_without_target --deg-counts frangieh_counts.tsv --out <out>
```

`--variance-moderation` changes the Welch columns only, so no DEG count depends on it.
