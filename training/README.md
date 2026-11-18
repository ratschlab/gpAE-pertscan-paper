# Training

`make_configs.py` writes the experiment config of each dataset, backbone and seed with the config
writer of [gpAE](https://github.com/ratschlab/gpAE-release), from `datasets.tsv` and `dataset_stats.tsv`.
`gpAE train` then trains gpAE-NB, gpAE-CRPS, their ablations NB-VAE and CRPS and the baseline
MSE-AE. Their latents feed the latent benchmark (Fig. 4a–c, Extended Data Fig. 4a, 4b,
Supplementary Figs. 4 and 6, Supplementary Tables 4 and 5), and their reconstructions feed Fig. 6c
and Supplementary Tables 12 and 13.

```bash
python training/make_configs.py --data-dir <data> --out-dir <runs>
cd <runs>
for ds in shi santinha frangieh replogle_essential replogle_genome_wide; do
  for seed in 42 1 2 3 4; do
    gpAE train --experiment ${ds}_nb_vae_seed${seed}                   # gpAE-NB
    gpAE train --unweighted --experiment ${ds}_nb_vae_seed${seed}      # NB-VAE
    gpAE train --experiment ${ds}_hurdle_crps_seed${seed}              # gpAE-CRPS
    gpAE train --unweighted --experiment ${ds}_hurdle_crps_seed${seed} # CRPS
    gpAE train --mse --experiment ${ds}_mse_seed${seed}                # MSE-AE
  done
done
```

Each run writes to `<runs>/results/<name>/`, which [`scoring/`](../scoring/) reads. gpAE's gene
weights and pseudo-posteriors feed further [`analyses/`](../analyses/), and the other methods are
in [`baselines/`](../baselines/). For Frangieh and Replogle essential, a second seed-42 run of each
model with the same config gives the reference rows of Supplementary Tables 6 and 11.
