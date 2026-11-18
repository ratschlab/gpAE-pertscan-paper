# The benchmark with a held-out control null

This folder calibrates the benchmark's statistics against null groups of held-out control cells,
encoded by each trained model, instead of guide-labelled cells. It feeds Supplementary Table 9 for
Shi, Frangieh and both Replogle screens. Santinha has no held-out controls.

| script | what it does |
|---|---|
| `summarise.py` | writes Supplementary Table 9 from the per-seed AUPRC tables |
| `encode_controls.py` | encodes the held-out controls with a trained model's checkpoint (cluster) |
| `encode_controls_pca.py` | projects the held-out controls with the benchmark's PCA (cluster) |
| `score_control_null.py` | scores one encoded model against the held-out control null (cluster) |
| `heldout_control_null.py` | the null moments and z-scores that `score_control_null.py` uses |
| `control_null_tables.py` | the per-seed AUPRC of a dataset's fits |

The held-out controls are the control cells that [`data_prep/`](../../data_prep/) left out of each
data object, so no model trained on them.

```
python scripts/fetch_data.py --out <dir> --only heldout_control_null
python -m analyses.heldout_control_null.summarise --inputs <dir> --out-dir <out>
```
