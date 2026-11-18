# The benchmark on each pair's responding half

Non-responding guide-labelled cells dilute every method's separation. This folder repeats the
energy-distance benchmark of Fig. 4 on the half of each pair's cells that responds most, chosen by
a cross-fitted perturbation score, against null groups that go through the same selection. It
feeds Extended Data Fig. 4c, the lead of gpAE-NB and gpAE-CRPS over scVI-NB, NB-VAE and CRPS on
all cells and on the responding half, in the five datasets.

| script | what it does |
|---|---|
| `summarise.py` | gpAE's lead in AUPRC on all cells and on the responding half, with CIs |
| `responder_select.py` | selects the responding half of every pair and null draw (cluster) |

```
python scripts/fetch_data.py --out <dir> --only responding_half
python -m analyses.responding_half.summarise --inputs <dir> --out-dir <out>
```

`summarise.py` writes `ed_fig_4c.tsv`. The selections are scored by the responder mode of the
scorer in [`scoring/`](../../scoring/) (family `responding_half`), and the all-cells scores are
those of [`latent_benchmark`](../latent_benchmark/). The docstring of `responder_select.py` gives
an example run.
