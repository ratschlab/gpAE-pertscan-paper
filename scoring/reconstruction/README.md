# Reconstruction scoring

This folder measures how well each trained model of [`training/`](../../training/) and
[`baselines/`](../../baselines/) reconstructs its training cells. Every fit decodes the same 10,000
cells of its dataset with one predictive draw per cell, and eight metrics compare the draw with the
original expression. The tables feed Fig. 6c and Supplementary Tables 12 and 13, and the decoded
cells and per-gene Wasserstein distances also feed Fig. 6a, 6b, 6d, 6e and Extended Data Fig. 6
(see [`analyses/`](../../analyses/README.md)).

| script | what it does |
|---|---|
| `prep_row.py` | fixes the cells of one fit and writes its decoder manifest |
| `reconstruct_subset.py` | decodes the 10,000 cells of one fit, one predictive draw per cell |
| `crps_renorm.py` | puts the gpAE-CRPS and CRPS draws on the CP10K scale, as a new decode folder |
| `score_reconstruction.py`, `recon_energy.py` | the eight metrics of one decoded fit |
| `build_tables.py` | the per-fit and summary tables |

```bash
python -m scoring.reconstruction.prep_row --key shi__gpae_nb__s42 --dataset shi \
    --method gpAE-NB --seed 42 --kind gpae --data <dir>/shi_model_input.h5ad --latent <latent> \
    --checkpoint <run>/model.pt --config <run>/config.yaml --cell-type-column predicted_group \
    --perturbation-column gene_target --control Non_target --out-dir recon
python -m scoring.reconstruction.reconstruct_subset \
    --manifest recon/manifests/shi__gpae_nb__s42.json --index 0 --out recon/decode/shi__gpae_nb__s42
python -m scoring.reconstruction.crps_renorm --src recon/decode/shi__gpae_crps__s42 \
    --out-root recon --tag shi__gpae_crps__s42
python -m scoring.reconstruction.score_reconstruction \
    --input recon/decode/shi__gpae_nb__s42 --out recon/scores/shi__gpae_nb__s42
python -m scoring.reconstruction.build_tables --scores-dir recon/scores \
    --decode-dir recon/decode --out-dir recon/tables
```

`--kind` is `gpae` (gpAE-NB, gpAE-CRPS, NB-VAE, CRPS), `mse`, `scvi`, `cvi` (ContrastiveVI) or
`cvip` (ContrastiveVI+, which also needs `--training-split` and `--background-count`). Santinha
restricts the cells to its evaluated pairs (`--pairs`, `--cell-types`). `--stream-input` decodes
data objects too large to load (Replogle genome-wide).
