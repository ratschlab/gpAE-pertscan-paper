"""Source data of Supplementary Table 9: the latent benchmark with a held-out control null.

Each pair's statistic (l2 distance, energy distance, silhouette) is calibrated against null groups
of held-out control cells: control cells outside the data object every method trained on (never
trained on, never part of the reference), encoded by the same model (heldout_control_null.py). The
AUPRC per training seed was computed from those z (control_null_tables.py). This script takes the
mean and s.d. (ddof 1) over the five seeds (PCA: one fit), the chance level, and the printed
decimals and bold cells of analyses/common/auprc_table_rules.py, all pairs pooled.

Not available ('–'): Santinha (no held-out controls), the foundation models, ContrastiveVI+ on Shi
and Replogle genome-wide, and PCA on Shi.

Inputs (deposit root, listed in inputs.tsv): the per-seed AUPRC tables
analyses/heldout_control_null/per_seed/<dataset>[_pca].tsv and the label tables (to check positives
and negatives). Output in --out-dir: supp_table_9.tsv.

Example (from the repository root):
    python -m analyses.heldout_control_null.summarise --inputs <deposit root> \\
        --out-dir out/heldout_control_null
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common import auprc_table_rules as R
from analyses.common.deposit import Inputs
from scoring.benchmark_tables import DATASETS as TABLE_DATASETS
from scoring.benchmark_tables import ROW_ORDER, SUPPLEMENTARY, load_reference

HERE = Path(__file__).resolve().parent
PER_SEED = "analyses/heldout_control_null/per_seed/{name}.tsv"
FILES = {"shi": ["shi"], "frangieh": ["frangieh", "frangieh_pca"],
         "replogle_essential": ["replogle_essential", "replogle_essential_pca"],
         "replogle_genome_wide": ["replogle_genome_wide"]}
DATASETS = list(FILES)
ROWS = ROW_ORDER + SUPPLEMENTARY + ["PCA"]
ROW_GROUP = {**{m: "trained, 5 seeds" for m in ROW_ORDER},
             "ContrastiveVI+": "trained, 5 seeds (supplementary row)", "PCA": "PCA, 1 fit"}
SCOPE = {"pooled": "ALL", "STRONG": "STRONG", "MID": "MID", "WEAK": "WEAK"}


def control_null_cells(inp):
    """Mean and s.d. over seeds of the per-seed AUPRC (column AP) per dataset, statistic, scope and
    method."""
    out = []
    for ds, names in FILES.items():
        for name in names:
            t = pd.read_csv(inp.path(PER_SEED.format(name=name)), sep="\t",
                            float_precision="round_trip")
            t = t[t.scope.isin(SCOPE)]
            if set(t.label_set) != {"ED_ND"}:
                raise ValueError(f"{name}: labels other than ED / ND")
            t = t.assign(method=t.method_label.replace({"PCA (fixed)": "PCA"}),
                         scope=t.scope.map(SCOPE))
            for (stat, sc, m), g in t.groupby(["statistic", "scope", "method"]):
                if not g.seed.is_unique or len(g) != (1 if m == "PCA" else 5):
                    raise ValueError(f"{name} {stat} {sc} {m}: seeds {g.seed.tolist()}")
                if g.n_pos.nunique() != 1 or g.n_neg.nunique() != 1:
                    raise ValueError(f"{name} {stat} {sc} {m}: positives differ between seeds")
                out.append(dict(ds=ds, stat=stat, scope=sc, method=m, mean=float(g.AP.mean()),
                                sd=np.nan if m == "PCA" else float(g.AP.std(ddof=1)),
                                n_seeds=len(g), n_pos=int(g.n_pos.iloc[0]),
                                n_neg=int(g.n_neg.iloc[0])))
    c = pd.DataFrame(out)
    return c[c.method.isin(ROWS)].reset_index(drop=True)


def check_counts(inp, cells):
    """Positives and negatives per scope equal those of the label tables."""
    for ds in DATASETS:
        D = TABLE_DATASETS[ds]
        inp.path(D["reference"])
        ref = load_reference(D, repo=str(inp.root))
        y = ref["y"].to_numpy()
        for sc in R.SCOPES:
            msk = np.ones(len(y), bool) if sc == "ALL" else ((y == 0) | (ref.tier.to_numpy() == sc))
            g = cells[(cells.ds == ds) & (cells.scope == sc)]
            want = (int(y[msk].sum()), int((y[msk] == 0).sum()))
            if set(zip(g.n_pos, g.n_neg)) != {want}:
                raise ValueError(f"{ds} {sc}: positives / negatives differ from the label table")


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
    cells = control_null_cells(inp)
    check_counts(inp, cells)
    table = R.format_cells(cells, ROWS, DATASETS, ROW_GROUP)
    table[table.tier == "all"].to_csv(out / "supp_table_9.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
