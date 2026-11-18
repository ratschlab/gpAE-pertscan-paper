# Planting non-responders into real perturbations

This folder tests causally whether gpAE–Welch gains where many labelled cells do not respond. For
30 detected perturbations each of Replogle essential and Frangieh, it plants control cells that no
model saw into the perturbed group at 0, 25, 50 and 75%, re-runs gpAE's classifiers and measures
how well gpAE–Welch and Welch recover the genes of the perturbation's held-out cells. It feeds
Fig. 5c, drawn with gpAE-NB pseudo-posteriors and five training seeds.

| script | what it does |
|---|---|
| `summarise.py` | gpAE–Welch's gain over Welch per planted fraction, per seed and over seeds |
| `extract_frangieh_controls.py` | frangieh's kept and left-out control cells in one object |
| `prepare_arms.py` | picks the pairs, splits each into halves and plants the controls (cluster) |
| `encode_surplus.py` | encodes the planted control cells with a training run's model (cluster) |
| `classify_arms.py` | re-runs gpAE's classifiers on original and planted groups (cluster, GPU) |
| `recovery.py` | gene rankings of every test and their recovery of the held-out half (cluster) |

```
python scripts/fetch_data.py --out <dir> --only planting
python -m analyses.planting.summarise --inputs <dir> --out-dir <out>
```

`summarise.py` writes `fig5c.tsv`. The upstream scripts read the data objects of
[`data_prep/`](../../data_prep/) and the five-seed gpAE-NB and gpAE-CRPS runs of
[`training/`](../../training/), and each docstring gives an example command.
