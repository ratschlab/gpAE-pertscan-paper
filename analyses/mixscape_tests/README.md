# gpAE–Welch against Mixscape-based gene tests

Mixscape classifies each perturbed cell as knocked out or not perturbed, and is often used to
remove non-responders before differential expression. This folder compares gpAE–Welch with
Mixscape + Wilcoxon and Mixscape-weighted Welch by the ED/ND rank ratio of
[`rank_ratio`](../rank_ratio/) and on the composition shift of
[`composition_shift`](../composition_shift/). It feeds Extended Data Fig. 5d, the Mixscape rows of
Extended Data Fig. 5e and the main-text statement that the Mixscape workflows separate ED from ND
pairs better than gpAE–Welch on every dataset.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Extended Data Fig. 5d, 5e and the main-text statement |
| `mixscape_rank_ratios.py` | the rank ratios with their CIs and the composition-shift summaries |

The Mixscape runs are in [`baselines/mixscape/`](../../baselines/mixscape/).
`mixscape_rank_ratios.py` joins their per-pair tables with those of gpAE–Welch. With `--joined`, it
recomputes the rank ratios from the joined per-pair table in the deposit.

```
python scripts/fetch_data.py --out <dir> --only mixscape_tests
python -m analyses.mixscape_tests.summarise --inputs <dir> --out-dir <out>
```
