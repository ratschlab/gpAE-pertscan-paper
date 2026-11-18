# Replogle essential calibration gate

Before any model was trained on Replogle essential, this pre-registered gate checked whether
pertscan's calls are calibrated at the level of the library element. It failed one of its three
criteria, the agreement of a gene's two elements, but a pre-declared diagnostic traced this to
inactive second elements, so the labels were kept. The gate feeds no figure or table.

| file | what it does |
|---|---|
| `PREREGISTRATION.md` | the criteria and readouts, written before any pertscan output existed |
| `check_inputs.py` | checks the label input and the model input against the pre-registered design |
| `element_replication.py` | the element-labelled label input and the element concordance |
| `calibration_gate.py` | the verdict and the readouts |
| `make_authors_table.py` | `authors_element_table.tsv`, the authors' per-element tests |

```bash
python -m labels.replogle_essential_gate.element_replication build \
    --h5ad replogle_essential_label_input.h5ad --out-dir elemrep --elem-h5ad elemrep_input.h5ad \
    --excl-tsv labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv
python -m labels.replogle_essential_gate.calibration_gate --stats <production>/stats \
    --stats-gem <gem_group run>/stats --elem-dir elemrep --elem-stats elemrep/pertscan_elem/stats \
    --h5ad replogle_essential_label_input.h5ad --model-input replogle_essential_model_input.h5ad \
    --authors labels/replogle_essential_gate/authors_element_table.tsv --out gate
```

The verdict reads the pertscan label run, the same run with `--strata-column gem_group`, and a
pertscan run on the element-labelled file with its list `elemrep/elem_exclude_genes.tsv`.
