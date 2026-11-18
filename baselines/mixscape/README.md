# Mixscape

Mixscape (pertpy) classifies each perturbed cell as knocked out (KO) or not perturbed. The paper
uses the KO fraction of each pair as a measure of penetrance that does not involve gpAE (Fig. 5a,
Extended Data Fig. 5b). It also compares gpAE-Welch with two gene-level tests built on Mixscape,
Mixscape + Wilcoxon and Mixscape-weighted Welch (Extended Data Fig. 5d, 5e). The summaries are in
`penetrance` and `mixscape_tests` of [`analyses/`](../../analyses/).

| script | what it does |
|---|---|
| `mixscape_penetrance.py` | Mixscape class per cell, KO fraction and homogeneity index per pair |
| `mixscape_gene_tests.py` | welch, Wilcoxon and the two Mixscape-based tests per pair |
| `mixscape_composition_shift.py` | Mixscape and the same tests on the composition-shift design |

```bash
python baselines/mixscape/mixscape_penetrance.py --dataset santinha \
    --h5ad santinha_model_input.h5ad --ct-col cell_types_broad --pert-col perturbation \
    --ctrl control --out mixscape/santinha --min-de-genes 5 --psm-genes 50
python baselines/mixscape/mixscape_gene_tests.py --dataset santinha \
    --h5ad santinha_model_input.h5ad --ct-col cell_types_broad --pert-col perturbation \
    --ctrl control --classes-dir mixscape/santinha --moderation none --q 0.05 \
    --out mixscape/gene_tests_santinha
python baselines/mixscape/mixscape_composition_shift.py \
    --dataset <build>/santinha_composition_shift.h5ad --data-dir <build> \
    --min-pos-eff 10 --min-ctrl 20 --moderation s0 --q 0.05 --min-de-genes 5 \
    --out mixscape/composition_shift
```

Shi, Frangieh and Replogle essential take `--moderation s0` and the columns of
[`training/datasets.tsv`](../../training/datasets.tsv). `<build>` is the folder to which
[`analyses/composition_shift/`](../../analyses/composition_shift/) writes its data object.
