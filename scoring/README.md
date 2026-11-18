# Scoring of latent spaces

This folder scores every latent space of the paper. For each (cell type, perturbation) pair it
compares the perturbed cells with the control cells of the same cell type by ℓ2 (squared centroid
distance), energy distance and silhouette, each calibrated against a permutation null of random
cell groups of the same size. AUPRC then measures how well the z of the pairs separates the
pertscan labels (ED/ND) and the effect-size tiers of [`labels/`](../labels/). The scores feed
Fig. 3b,c, Fig. 4a–c, Extended Data Fig. 4a–c, Supplementary Figs. 3, 4 and 6 and Supplementary
Tables 4–11. The reconstruction scores are in [`reconstruction/`](reconstruction/README.md).

| script | what it does |
|---|---|
| `make_configs.py` | writes the scoring configs and the scorer calls (`commands.txt`) |
| `benchmark_permutation_null.py` | per-pair z, AUROC and AUPRC of one config and one statistic |
| `calibrated_seed_table.py` | per-seed AUPRC pooled over cell types, with mean and s.d |
| `benchmark_tables.py` | the five-seed tables of one dataset, with bootstrap CIs of the contrasts |
| `latent_eval.py`, `evaluate.py`, `plot_utils.py` | the scorers' labels, nulls, metrics and plots |

`latents.tsv` lists every scored latent with its config, its analysis (`family`) and its path
below `--latent-root`, where a trained model's latent is `<dataset>/<method>/seed<N>/latent.h5ad`.
`datasets.tsv` holds the columns, cell types and label folder of each dataset, and
`scorer_settings.yaml` the scorer settings. Run from the repository root.

```bash
python -m scoring.make_configs --latent-root /path/to/latents --data-root /path/to/data \
    --family five_seed_benchmark --out-dir configs --scores-dir scores
python -m scoring.benchmark_permutation_null --config configs/shi_benchmark_seed42.yaml \
    --statistic energy --out-dir scores/shi_benchmark_seed42_cal_energy
python -m scoring.calibrated_seed_table \
    --run l2=scores/shi_benchmark_seed42_cal_l2 --run l2=scores/shi_benchmark_seed1_cal_l2 \
    ... --run energy=... --run silhouette=... \
    --tiers labels/tables/shi/tiers.csv --tier-order WEAK,MID,STRONG \
    --reference labels/tables/shi/tiers.csv --expect-npos 372 --strict --expect-seeds 5 \
    --drop-method NAME --out tables/shi_ednd
python -m scoring.benchmark_tables --dataset shi --latents scoring/latents.tsv \
    --scores-dir scores --out-dir tables/shi
```

`commands.txt` holds one scorer call per config and statistic. `--set KEY=VALUE` changes one
scorer setting, for example `--set null_pool=control`. For Santinha the positives are the
arrayed-validated perturbations (`--tp-perts Dgcr8,Dgcr14,Ufd1l,Gnb1l`,
`--reference labels/tables/santinha/validated_pairs.csv`, `--expect-npos 12`).
