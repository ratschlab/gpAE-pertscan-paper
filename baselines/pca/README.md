# PCA

`run_pca.py` fits a 50-component PCA of log-normalized expression (all genes, every cell) to a
model input, once per dataset with seed 42, and writes the projection of every cell. The latent
enters the latent benchmark (Fig. 4a, Extended Data Fig. 4a, Supplementary Tables 4 and 5) and the
benchmark on each pair's top half by perturbation score (Extended Data Fig. 4c). The fitted
components give the PCA reconstruction of the reconstruction benchmark (Fig. 6b, 6c).

```bash
python baselines/pca/run_pca.py --data <dir>/frangieh_model_input.h5ad --out <out>/frangieh \
    --ct-col cell_type --pert-col perturbation --expect-cells 111805
```

The other datasets take the columns of [`training/datasets.tsv`](../../training/datasets.tsv).
`--expect-cells` stops the run unless it uses exactly that many cells (Shi 750644, Santinha 38941,
Replogle essential 281303, Replogle genome-wide 1894175). The run writes `latent_embeddings.h5ad`
for [`scoring/`](../../scoring/), and `pca_model.pkl` and `genes.json` for the PCA reconstruction
in [`analyses/reconstruction_metrics`](../../analyses/reconstruction_metrics/).
