# Composition shift in Santinha

This folder builds pseudo-perturbations of Santinha control cells that differ from their controls
only in the share of Interneurons, some with a planted gene programme. gpAE-NB is trained on them
with three seeds, and five gene tests are scored per pseudo-perturbation. It feeds Fig. 5d, the
rows of Extended Data Fig. 5e without Mixscape and the design numbers of the Methods and captions.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Fig. 5d and Extended Data Fig. 5e (without Mixscape) |
| `build_dataset.py` | builds the composition-shift object from the Santinha control cells |
| `score.py` | scores the five gene tests per pseudo-perturbation from the three training runs |

`gpae_nb_config.yaml` is the gpAE-NB config of the training runs. Copy it to
`<runs>/conf/experiment/santinha_composition_shift_gpae_nb.yaml` and fill in its data paths before
training. [`mixscape_tests`](../mixscape_tests/) holds the Mixscape rows of Extended Data Fig. 5e.

```
python scripts/fetch_data.py --out <dir> --only composition_shift
python -m analyses.composition_shift.summarise --inputs <dir> --out-dir <out>
# training, in <runs> with one GPU per seed
for s in 42 1 2; do
  n=santinha_composition_shift_gpae_nb_s$s
  gpAE train --experiment santinha_composition_shift_gpae_nb --seed $s task_name=$n \
      logger.wandb_config.name=$n logger.wandb_config.mode=disabled
done
```
