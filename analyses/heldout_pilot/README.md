# Held-out pilot screens

This folder asks how many of the perturbations that a small pilot screen in Shi ranks highest
replicate in held-out mice. Each of three splits holds out half of the 74 mice. A pilot of an eighth
(two per split), a quarter or half of the mice ranks its perturbations by pertscan, the E-test on 50
or 100 PCs, or the Wilcoxon DEG count, and the held-out mice test each perturbation on the pilot's
gene signature and along the pilot's shift in the E-test's PC space. It also counts how many of a
ranking's top-ranked perturbations had to be followed up to obtain 50 or 100 replicated ones. It
feeds Fig. 2e, Extended Data Fig. 2e, Supplementary Table 15 and the numbers of the text next to
them.

| script | what it does |
|---|---|
| `summarise.py` | writes the analysis tables, one table per paper item and `text_numbers.tsv` |
| `make_splits.py` | assigns each mouse its role in each split and lists the perturbations |
| `prepare_shi.py` | writes one data object per cell type from the Shi label input (cluster) |
| `run_pertscan.py` | pertscan on one pilot (cluster) |
| `run_etest.py` | the E-test on one pilot at 50 and 100 PCs, and the replication in its PC space (cluster) |
| `run_replication.py` | the replication on the pilot's gene signature and the pilot's DEG counts (cluster) |
| `pilot_common.py` | the code that the cluster steps share |

`make_splits.py` reads the cell metadata of the Shi label input, `shi_label_input.h5ad` of
[`data_prep/shi/`](../../data_prep/shi/), and the master table of
[`pertscan_vs_etest`](../pertscan_vs_etest/), whose tested pairs are the perturbations of the
experiment. `run_pertscan.py` and `run_etest.py` run once per split (`s1`, `s2`, `s3`), pilot
depth (`eighth_a` and `eighth_b` for the two pilots with an eighth of the mice, `shallow` for a
quarter, `deep` for half) and cell type (`005`, `052`, `151`). `run_replication.py` runs once per
split and cell type for `shallow` and `deep` together and once for `eighth_a` and `eighth_b`
together (`--depths`). Each docstring shows the command. The tables go to
`<pairs>/pertscan/shi/<split>/<depth>/<cell type>/`,
`<pairs>/etest/shi/<split>/<depth>/<cell type>/`,
`<pairs>/replication/shi/<split>/both/<cell type>/` and
`<pairs>/replication/shi/<split>/eighth_a+eighth_b/<cell type>/`, the layout of the deposit's
`analyses/heldout_pilot/pairs/`.

```
python scripts/fetch_data.py --out <dir> --only heldout_pilot
python -m analyses.heldout_pilot.summarise --inputs <dir> --out-dir <out>
```
