# Held-out pilot screens

This folder asks how many of the perturbations that a small pilot screen in Shi ranks highest
replicate in held-out mice. Each of three splits holds out half of the 74 mice. A pilot of an eighth
(two per split), a quarter or half of the mice ranks its perturbations by pertscan, the E-test on 50
or 100 PCs, the Wilcoxon DEG count, or TRADE's transcriptome-wide impact or its z-score, and the
held-out mice test each perturbation on the pilot's gene signature and along the pilot's shift in
the E-test's PC space. It also counts how many of a ranking's top-ranked perturbations had to be
followed up to obtain 50 or 100 replicated ones. It feeds Fig. 2e, Extended Data Fig. 2e,
Supplementary Table 15 and the numbers of the text next to them.

| script | what it does |
|---|---|
| `summarise.py` | writes the analysis tables, one table per paper item and `text_numbers.tsv` |
| `make_splits.py` | assigns each mouse its role in each split and lists the perturbations |
| `prepare_shi.py` | writes one data object per cell type from the Shi label input (cluster) |
| `run_pertscan.py` | pertscan on one pilot (cluster) |
| `run_etest.py` | the E-test on one pilot at 50 and 100 PCs, and the replication in its PC space (cluster) |
| `run_replication.py` | the replication on the pilot's gene signature and the pilot's DEG counts (cluster) |
| `prepare_pseudobulk.py` | sums one cell type's raw counts per perturbation and mouse, for TRADE (cluster) |
| `run_trade.R` | DESeq2 and TRADE on one pilot, with a jackknife over mice for the impact's standard error (cluster, R) |
| `merge_trade.py` | merges the chunks of a two-stage `run_trade.R` run into one table per pilot and cell type |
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

TRADE ([TRADEtools](https://github.com/ajaynadig/TRADEtools)) starts from raw counts, which the Shi
label input holds when `data_prep/shi/01_select_cells.py` runs with `--label-counts`.
`prepare_pseudobulk.py` runs once per cell type on them, and `run_trade.R` once per split, pilot
depth and cell type with the pilot's pertscan table, which lists its evaluable perturbations. It
needs R 4.4 with DESeq2 and TRADEtools ([`environments/trade_r.yml`](../../environments/trade_r.yml)).
A fit takes 12 to 70 s on one CPU, and the jackknife refits it up to ten times. The deposit's tables
were therefore run in chunks of each pilot's perturbations, first the fit of every chunk
(`--mode ti`), then its jackknife (`--mode jk`), and `merge_trade.py` merged the chunks into
`<pairs>/trade/shi/<split>/<depth>/<cell type>/trade_pairs.tsv`. These tables are in a separate
archive of the deposit, `analyses-heldout_pilot_trade.tar.gz`, which `fetch_data.py` fetches with
the others.

```
python scripts/fetch_data.py --out <dir> --only heldout_pilot
python -m analyses.heldout_pilot.summarise --inputs <dir> --out-dir <out>
```
