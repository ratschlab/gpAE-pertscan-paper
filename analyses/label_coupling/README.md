# Labels and scores from separate cells

The benchmark's labels and gpAE's gene weights both come from per-pair statistics of the same
cells. If gpAE's weights had absorbed the chance fluctuations behind the labels, gpAE would lose
more AUPRC than its unweighted counterpart on cells that did not make the labels. This folder labels
the pairs with pertscan on one half of each pair's cells and scores every method's full-data latent
on that half and on the other half. It feeds Supplementary Table 8.

| script | what it does |
|---|---|
| `summarise.py` | writes Supplementary Table 8 from the readouts of Shi and Replogle genome-wide |
| `subset_half.py` | restricts the full-data latents to the cells of each half (cluster) |
| `readout.py` | the AUPRC of every method on each half, with bootstrap contrasts, on Shi |
| `readout_genome_wide.py` | the same for Replogle genome-wide |

The halves are those of [`call_evidence/split_cells.py`](../call_evidence/). The labels of half A
come from `pertscan run` with the dataset's config in [`labels/configs/`](../../labels/configs/),
the half-A cells as input and `min_cells_per_perturbation` and `min_cells_per_pert_per_ct` set to
38. Both halves are scored with [`scoring/`](../../scoring/), on Replogle genome-wide with the
configs of the family `label_coupling`. The readouts run from the per-pair z in the deposit.

```
python scripts/fetch_data.py --out <dir> --only label_coupling
python -m analyses.label_coupling.summarise --inputs <dir> --out-dir <out>
```
