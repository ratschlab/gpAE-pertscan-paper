# gpAE on simulated screens with planted effects

This folder trains gpAE and its comparators on simulated screens with 20 planted and 117 null
perturbations each. The l2 AUPRC of planted against null perturbations measures how much
perturbation structure a latent space retains. It feeds Fig. 3b and 3c and the main text's numbers
on them, and builds the screens with 40% responding cells that [`refinement`](../refinement/) uses.

| script | what it does |
|---|---|
| `summarise.py` | writes the tables of Fig. 3b and 3c and the main text's numbers |
| `generate_screens.py` | builds the series A and B screens of one seed (cluster) |
| `generate_low_penetrance.py` | builds the series P screens, paired with series A (cluster) |
| `screen_auprc.py` | per-screen AUPRC of every scored latent, for any screens and statistics |

```
python scripts/fetch_data.py --out <dir> --only sim_ladders
python -m analyses.sim_ladders.summarise --inputs <dir> --out-dir <out>
```

In the deposit's file names, series A screens (`ladA_effect_seed<s>`) vary the effect size, series
B screens (`ladB_size_seed<s>`) the cells per perturbation, and series P screens
(`ladP_pen040_seed<s>`) have 40% penetrance. `--only screens` fetches the screens themselves
(5.7 GB), which only a rebuild of the scores needs. Each model trains on a GPU with a config of
[`configs/`](configs/) and the gpAE package ([`training/`](../../training/)), from a folder that
holds the configs in `conf/experiment/`.

```
gpAE train --experiment simulated_screens_gpae_nb task_name=sim_series_a_gpae_nb_seed0 \
    data.raw_path=<screens>/ladA_effect_seed0/prepared.h5ad \
    data.processed_dir=<screens>/ladA_effect_seed0
```

NB-VAE and CRPS add `--unweighted` and use the configs `simulated_screens_nbvae` and
`simulated_screens_crps`. The scorer of [`scoring/`](../../scoring/) gives the per-pair z, and
`analyses/common/simulated_screens.py` maps the `arm_code` values of the tables to the models.
