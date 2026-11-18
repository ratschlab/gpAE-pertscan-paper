# Penetrance of strong perturbations, measured without gpAE

How many of a perturbation's guide-labelled cells respond? This folder estimates that share for
each dataset's strong perturbations with three measures that do not use gpAE (the Mixscape
knockout fraction, response homogeneity and the share of cells whose own target lies below the
controls). It feeds Extended Data Fig. 5b, the x axis of Fig. 5a (the Mixscape knockout fraction)
and the main text's "about half" (Shi, Santinha), 75% (Replogle essential) and 81% (Frangieh).

| script | what it does |
|---|---|
| `summarise.py` | medians of the three measures over strong perturbations, and Santinha by tier |
| `own_target.py` | own-target penetrance of every pair, from the target gene's counts (cluster) |
| `posteriors.py` | per-cell pseudo-posteriors of seed-42 gpAE-NB and gpAE-CRPS runs (cluster) |
| `penetrance_table.py` | joins all estimates per pair and summarises them by dataset and tier |

```
python scripts/fetch_data.py --out <dir> --only penetrance
python -m analyses.penetrance.summarise --inputs <dir> --out-dir <out>
```

The Mixscape knockout fraction and response homogeneity come from
[`baselines/mixscape/`](../../baselines/mixscape/), and `penetrance_table.py` also reads the
seed-42 per-pair tables of [`rank_ratio`](../rank_ratio/). [`knockdown_dose`](../knockdown_dose/)
reads the per-pair table too. Each script's docstring gives an example command.
