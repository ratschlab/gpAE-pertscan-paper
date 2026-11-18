# gpAE–Welch's gain by knockdown fraction in Replogle essential

In Replogle essential, the share of a perturbation's cells whose target is knocked down can be read
from the target's own counts. This folder asks whether gpAE–Welch gains more over unweighted Welch
where that share is low, as the penetrance view of Fig. 5a predicts. It feeds Extended Data
Fig. 5c.

| script | what it does |
|---|---|
| `summarise.py` | writes the source data of Extended Data Fig. 5c over the five training seeds |
| `knockdown_bins.py` | the median gain per bin of knocked-down fraction, per seed and backbone |

`knockdown_bins.py --bins-only` runs from the deposit, on the penetrance table of
[`penetrance`](../penetrance/) and the per-seed tables of [`rank_ratio`](../rank_ratio/).

```
python scripts/fetch_data.py --out <dir> --only knockdown_dose
python -m analyses.knockdown_dose.summarise --inputs <dir> --out-dir <out>
```
