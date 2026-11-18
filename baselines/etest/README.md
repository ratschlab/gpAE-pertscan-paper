# scPerturb E-test

The scPerturb E-test tests each perturbation against the controls of its cell type or condition,
by the E-distance in a PCA space and a permutation p-value. The paper compares pertscan with it on
the label inputs of [`data_prep/`](../../data_prep/) and on semi-synthetic screens, in Fig. 1c, 1d,
2a–d, Extended Data Fig. 1e, 2a, 2b, 2d and Supplementary Fig. 1e, 1f (`pertscan_vs_etest`,
`etest_ablations` and `semisynthetic_benchmark` in [`analyses/`](../../analyses/)).

| script | what it does |
|---|---|
| `reference_etest.py` | `scperturb.etest` on one cell type or condition (Shi, Santinha, Frangieh) |
| `reference_combine.py` | joins the perturbation chunks of a run and corrects them together |
| `sufficient_stat_etest.py` | the same test from sums and sums of squares (both Replogle screens) |
| `exact_pca.py` | an exact PCA, the `prepare` step for Replogle genome-wide |
| `sufficient_stat_combine.py` | joins the test chunks and adds BH, Holm and Holm-Sidak q-values |
| `write_allgene_tables.py` | per-arm tables of the E-test on a PCA of all genes (50 and 100 PCs) |

```bash
python baselines/etest/reference_etest.py --h5ad santinha_label_input.h5ad \
    --cell-type-column cell_types_broad --cell-type Interneurons \
    --perturbation-column perturbation --control control --min-cells-per-pert 75 \
    --n-pcs 50 --pca-mask-var none --runs 10000 --n-jobs 8 --already-normalized \
    --out etest/santinha_Interneurons_allgenes_50pc
python baselines/etest/sufficient_stat_etest.py prepare \
    --input replogle_essential_label_input.h5ad --out <out>/prepared --n-pcs 50
python baselines/etest/sufficient_stat_etest.py test --prepared <out>/prepared \
    --out <out>/test/part0 --chunk 0 --chunks 4 --runs 100000
python baselines/etest/sufficient_stat_combine.py --prepared <out>/prepared --chunks <out>/test \
    --out <out>/combined --runs 100000
```

Run `test` for every chunk (0 to 3) before the combine. Shi and Frangieh run `reference_etest.py`
in perturbation chunks (`--pert-chunk I/K`), which `reference_combine.py` joins. The semi-synthetic
screens hold raw counts, so their `reference_etest.py` runs omit `--already-normalized`.
