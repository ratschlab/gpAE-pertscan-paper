# Held-out halves, weight ablation and training budget

This folder checks gpAE with seed-42 runs scored like the benchmark of Fig. 4. gpAE trained on half
of each pair's cells is scored on both halves (Supplementary Table 7 and the dagger of the latent
benchmark). Other runs turn off gpAE's sampling boosts, alone or with its gene weights permuted or
set to 1 (Supplementary Table 6). Supplementary Tables 11a and 11b compare the training budgets of
every method, with scVI-NB also trained on gpAE-NB's budget or with early stopping.

| script | what it does |
|---|---|
| `summarise.py` | writes Supplementary Tables 6, 7, 11a and 11b and the numbers of the dagger |
| `encode_halves.py` | encodes both halves with the final model of a held-out run (cluster) |
| `readout.py` | AUPRC per run, statistic and tier and bootstrap contrasts, from the deposit's z |

Each run starts from the benchmark's seed-42 config in [`training/`](../../training/). The held-out
runs train on half A of [`call_evidence/split_cells.py`](../call_evidence/) with
`probe.min_cells_per_ctpert: 38`. The runs without boosts set `probe.disable_boosts: true`, and the
weight ablations add `ablation.permute_weights: true` with `ablation.perm_seed: 42`, or
`ablation.uniform_weights: true`. The scVI-NB runs are those of
[`baselines/scvi/`](../../baselines/scvi/). `readout.py` reads the runs of `readout_rows.tsv`, once
for the first four datasets and once for Replogle genome-wide. `summarise.py` also reads the cells,
steps and epochs of Supplementary Table 11 from `training_budgets.tsv` and `scvi_budget_runs.tsv`.

```
python scripts/fetch_data.py --out <dir> --only heldout_ablation_budget
python -m analyses.heldout_ablation_budget.summarise --inputs <dir> --out-dir <out>
```
