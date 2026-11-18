# The optional refinement loop

gpAE can re-estimate its gene weights from the pseudo-posteriors and train on, but no main result
uses this refinement. This folder compares it with a single training stage at the same number of
steps and feeds Supplementary Fig. 3a (the contrasts), 3b (the frozen-weights control on Frangieh)
and 3c (how concentrated the gene weights are).

| script | what it does |
|---|---|
| `summarise.py` | writes the tables of Supplementary Fig. 3a–c and the numbers of its caption |
| `contrasts.py` | AUPRC contrasts and their bootstrap intervals, used by `summarise.py` |

```
python scripts/fetch_data.py --out <dir> --only refinement
python -m analyses.refinement.summarise --inputs <dir> --out-dir <out>
```

The simulation rows use the screens, runs and scores of [`sim_ladders`](../sim_ladders/). The Shi
and Frangieh runs train on a GPU with the configs in [`configs/`](configs/) and the gpAE package
([`training/`](../../training/)), from a folder that holds the configs in `conf/experiment/`.

```
gpAE train --experiment shi_gpae_nb_cap15_refinement task_name=shi_gpae_nb_cap15_refinement \
    data.raw_path=<data>/shi_model_input.h5ad data.processed_dir=<data>
```
