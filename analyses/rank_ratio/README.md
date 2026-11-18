# ED/ND rank ratio of gpAE–Welch, Welch and Wilcoxon

This folder measures how much more gene-level signal a test gives perturbations with a detected
effect (ED) than those without (ND), the ED/ND rank ratio of the Methods. It compares gpAE–Welch
(gpAE-NB and gpAE-CRPS, five training seeds) with unweighted Welch and Wilcoxon tests on Shi,
Santinha, Frangieh and Replogle essential. It feeds Fig. 5a, Extended Data Fig. 5a and the main
text's "17 of 18" and "1 of 12".

| script | what it does |
|---|---|
| `summarise.py` | writes the tables of Fig. 5a and Extended Data Fig. 5a and the text's counts |
| `top_k_signal.py` | top-K signal of every per-pair gene table in one folder (cluster) |
| `rank_ratios.py` | rank ratios, AUROC and average precision with bootstrap CIs, for one seed |
| `five_seeds.py` | runs `rank_ratios.py` for each seed and aggregates the five seeds |

```
python scripts/fetch_data.py --out <dir> --only rank_ratio
python -m analyses.rank_ratio.summarise --inputs <dir> --out-dir <out>
```

`five_seeds.py --per-seed-dir` reruns the aggregation from the deposited per-pair tables, and each
script's docstring gives an example command. The Welch and Wilcoxon tables come from
[`labels/deg_counts/`](../../labels/deg_counts/). The per-pair tables also feed
[`mixscape_tests`](../mixscape_tests/), [`knockdown_dose`](../knockdown_dose/) and
[`penetrance`](../penetrance/), the source of the x axis of Fig. 5a.
