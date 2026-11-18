# The Santinha example

This folder computes the Santinha example of gpAE from one seed-42 training run each of
gpAE-CRPS, CRPS, gpAE-NB and NB-VAE. It gives the UMAPs coloured by pseudo-posterior (Fig. 3d and
the Santinha half of Extended Data Fig. 3a), each pair's latent energy distance as a permutation
z-score (Fig. 3e) and the correlation of pseudo-posterior and perturbation score (Fig. 3f). The
Replogle essential half of Extended Data Fig. 3a is in
[`posterior_response`](../posterior_response/).

| script | what it does |
|---|---|
| `summarise.py` | tables of Fig. 3d–f and of the Santinha half of Extended Data Fig. 3a |
| `cell_scores.py` | perturbation scores, Wilcoxon genes and stored pseudo-posteriors (cluster) |
| `probe_rerun.py` | re-runs gpAE's nnNU classifiers on a latent, for CRPS and NB-VAE (cluster) |
| `cell_table.py` | joins each cell's scores and the pseudo-posteriors of every classifier run |
| `compute_umaps.py` | one UMAP per latent space |

```
python scripts/fetch_data.py --out <dir> --only santinha_example
python -m analyses.santinha_example.summarise --inputs <dir> --out-dir <out>
```

The energy z-scores come from the scorer of [`scoring/`](../../scoring/) on the four latents of
[`training/`](../../training/), and [`posterior_response`](../posterior_response/) also reads the
per-cell table. Each script's docstring gives an example command.
