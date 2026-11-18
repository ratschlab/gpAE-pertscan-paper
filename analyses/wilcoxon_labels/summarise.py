"""Source data of Supplementary Table 10: the latent benchmark against labels that do not use
pertscan.

The per-pair statistics are those of Fig. 4a (permutation-calibrated l2 distance, energy distance
and silhouette; five training seeds per method, PCA one fit; the benchmark pairs, those with at
least 76 cells). Only the labels change: a pair is positive when it has at least one Wilcoxon DEG
(Benjamini-Hochberg q < 0.05 against the cell type's controls, the own target removed, and on
Replogle essential and genome-wide also the listed CRISPRi neighbours) and negative when it has
none. AUPRC per seed is scikit-learn's average precision of z; the table holds its mean and s.d.
(ddof 1) over seeds, positives, negatives, chance, and the printed decimals and bold cells of
analyses/common/auprc_table_rules.py, all pairs pooled. Santinha (positives from arrayed
validation) and the foundation models are not in the table.

The DEG counts are those of labels/tables/<dataset>/deg_counts.tsv: n_deg_excl (Shi, Frangieh),
n_deg_ex_tn (Replogle essential) and n_deg_excl_target_list (Replogle genome-wide).

Inputs (deposit root, listed in inputs.tsv): scores/<dataset>/five_seed_benchmark/<statistic>.csv.gz
and the label tables. Output in --out-dir: supp_table_10.tsv.

Example (from the repository root):
    python -m analyses.wilcoxon_labels.summarise --inputs <deposit root> \
        --out-dir out/wilcoxon_labels
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from analyses.common import auprc_table_rules as R
from analyses.common import five_seed_scores as FS
from analyses.common.deposit import Inputs
from scoring.benchmark_tables import ROW_ORDER, STATS, SUPPLEMENTARY

HERE = Path(__file__).resolve().parent
DATASETS = ["shi", "frangieh", "replogle_essential", "replogle_genome_wide"]
DEG_COUNTS = "labels/tables/{dataset}/deg_counts.tsv"
# the DEG count of a pair: own target removed (and the listed CRISPRi neighbours on both Replogle
# screens), q not re-adjusted
DEG_COLUMN = {"shi": "n_deg_excl", "frangieh": "n_deg_excl", "replogle_essential": "n_deg_ex_tn",
              "replogle_genome_wide": "n_deg_excl_target_list"}
ROWS = ROW_ORDER + SUPPLEMENTARY + ["PCA"]
ROW_GROUP = {**{m: "trained, 5 seeds" for m in ROW_ORDER},
             "ContrastiveVI+": "trained, 5 seeds (supplementary row)", "PCA": "PCA, 1 fit"}


def deg_counts(inp, ds, ref):
    """DEG count of every benchmark pair, in the order of ref."""
    d = pd.read_csv(inp.path(DEG_COUNTS.format(dataset=ds)), sep="\t")
    if ds == "replogle_genome_wide":
        d = d.rename(columns={"arm": "perturbation"})
    if "cell_type" not in d.columns:                   # Replogle: one partition, K562
        d["cell_type"] = "K562"
    d["cell_type"] = d.cell_type.astype(str)
    d["perturbation"] = d.perturbation.astype(str)
    d = d.set_index(["cell_type", "perturbation"])[DEG_COLUMN[ds]]
    key = pd.MultiIndex.from_arrays([ref.cell_type, ref.perturbation])
    if len(key.difference(d.index)):
        raise ValueError(f"{ds}: benchmark pairs without a DEG count")
    return d.loc[key].astype(int).to_numpy()


def cells(inp):
    out = []
    for ds in DATASETS:
        ref, Z, _, _ = FS.load(inp, ds)
        y = (deg_counts(inp, ds, ref) >= 1).astype(int)      # at least one DEG
        for st in STATS:
            for m in ROWS:
                seeds = sorted(Z[st][m])
                aps = np.array([average_precision_score(y, Z[st][m][s]) for s in seeds])
                out.append(dict(ds=ds, stat=st, scope="ALL", method=m, mean=float(aps.mean()),
                                sd=np.nan if m == "PCA" else float(aps.std(ddof=1)),
                                n_seeds=len(seeds), n_pos=int(y.sum()), n_neg=int((y == 0).sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = R.format_cells(cells(inp), ROWS, DATASETS, ROW_GROUP)
    table.to_csv(out / "supp_table_10.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
