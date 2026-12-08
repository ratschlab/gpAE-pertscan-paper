# Pseudo-posteriors and the per-cell response

This folder measures how closely the pseudo-posteriors of gpAE and of the unweighted models track
each guide-labeled cell's response, a cross-fitted score that does not use gpAE, in the five
datasets. It feeds Extended Data Fig. 3b and 3c and the Replogle essential half of Extended Data
Fig. 3a, whose Santinha half is in [`santinha_example`](../santinha_example/).

| script | what it does |
|---|---|
| `summarise.py` | writes the tables of Extended Data Fig. 3a (Replogle essential), 3b and 3c |
| `response_score.py` | cross-fitted perturbation score of each guide-labeled cell (cluster) |
| `response_score_genome_wide.py` | the same for Replogle genome-wide, block by block (cluster) |
| `probe_rerun.py` | re-runs gpAE's nnNU classifiers on one model's latent (cluster, GPU) |
| `umap_and_score.py` | uMAPs and perturbation score of Replogle essential (cluster) |
| `pair_metrics.py` | per pair, how closely each model's pseudo-posteriors track the response |

```
python scripts/fetch_data.py --out <dir> --only posterior_response
python -m analyses.posterior_response.summarise --inputs <dir> --out-dir <out>
```

`pair_metrics.py` runs on a laptop from the deposit's per-cell files, except for Replogle
genome-wide. For Santinha it also reads the per-cell table of
[`santinha_example`](../santinha_example/). Each script's docstring gives an example command.
