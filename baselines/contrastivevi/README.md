# ContrastiveVI

`run_contrastivevi.py` trains ContrastiveVI (`scvi.external.ContrastiveVI`, scvi-tools 1.3.3) on
a model input, with the control cells as the background set, and writes its salient latent space.
It ran five seeds per dataset for the latent benchmark (Fig. 4a–c, Extended Data Fig. 4a, 4b,
Supplementary Tables 4 and 5). The settings are in the Methods.

```bash
python baselines/contrastivevi/run_contrastivevi.py --seed 42 --train-all --skip-recon \
    --data <dir>/frangieh_model_input.h5ad --out-base <out> --run-prefix frangieh \
    --cell-type-column cell_type --cell-types untreated IFNg coculture \
    --perturbation-column perturbation --control-condition control
```

The other datasets take the columns and cell types of
[`training/datasets.tsv`](../../training/datasets.tsv). Without `--skip-recon` the run also writes
a sampled reconstruction of every cell.
