# scVI

`run_scvi.py` trains scVI (scvi-tools 1.3.3) on a model input and writes its latent space.
It ran scVI-NB (`--arm A1`) and scVI-ZINB (`--arm A2`), five seeds per dataset, for the latent
benchmark (Fig. 4, Extended Data Fig. 4, Supplementary Tables 4 and 5), the training-budget
comparison (Supplementary Table 11) and the simulated screens (Fig. 3b,c). The settings are in
the Methods.

```bash
python baselines/scvi/run_scvi.py --arm A1 --seed 42 --train-all --skip-recon \
    --data <dir>/frangieh_model_input.h5ad --out-base <out> --run-prefix frangieh_scvi_nb \
    --cell-type-column cell_type --cell-types untreated IFNg coculture \
    --perturbation-column perturbation --control-condition control
```

For Supplementary Table 11, `--arm A3` adds scVI's early stopping and `--max-epochs` sets
gpAE-NB's training budget. `--recon-only` loads a saved model and writes a sampled
reconstruction of every cell. The reconstruction benchmark
([`scoring/reconstruction/`](../../scoring/reconstruction/)) decodes the saved models.
