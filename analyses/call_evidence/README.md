# Independent support for the calls of each test

This folder measures how often the perturbations of each call group have support from data the
calls did not use. The support is replication on held-out guides or held-out halves of the cells,
a protein-complex partner that both tests call, or a strong growth defect in an independent growth
screen. It feeds Fig. 2c and the numbers of the text next to it.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Fig. 2c and the numbers of the text |
| `make_pair_lists.py` | writes the pair lists of the replication jobs from the master tables |
| `split_cells.py` | splits each (cell type, perturbation) group of a data object 50/50 (cluster) |
| `guide_split.py` | replication on disjoint guide sets of each pair, Shi and Frangieh (cluster) |
| `half_agreement.py` | replication on the two held-out halves of each pair's cells (cluster) |
| `complex_map.py` | the protein complexes of Shi's targets and the complex-partner measure |
| `genome_wide_complex_partners.py` | the complex-partner measure on Replogle genome-wide |

The master and growth tables come from [`pertscan_vs_etest`](../pertscan_vs_etest/). The halves of
`split_cells.py` are also those of [`heldout_ablation_budget`](../heldout_ablation_budget/) and
[`label_coupling`](../label_coupling/). The complexes are the public Complex Portal 2026-10-17 and
CORUM 5.3 releases, whose URLs are in `complex_map.py`. The held-out-half tables of Shi, Frangieh
and Replogle essential also feed Supplementary Note 1, through
[`pertscan_vs_etest`](../pertscan_vs_etest/).

```
python scripts/fetch_data.py --out <dir> --only call_evidence
python -m analyses.call_evidence.summarise --inputs <dir> --out-dir <out>
```
