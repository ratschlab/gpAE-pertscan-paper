"""Supplementary Table 14a-c: are Shi's labels confounded with animal, library or batch?

  a  per cell type and covariate: the number of perturbations, the median and the share above 2 of
     the concentration z (label_concentration.py), and the mean effective number of levels,
     observed and expected under pertscan's permutation null;
  b  TH Prkcd Grin2c Glut, pertscan with the permutation restricted to cells of the same animal
     against the unrestricted run: the numbers of within_animal_permutation.tsv, which ships with
     this folder (written by within_animal_comparison.py), and the share of calls both runs make;
  c  the pertscan-only coefficient of the two replication models (adjusted_replication.py).

Inputs (deposit root, listed in inputs.tsv): label_covariate_confounding.tsv, the Shi cell metadata
(shi_cell_metadata.npz, for the number of animals, libraries and batches) and
adjusted_replication.tsv. Outputs in --out-dir: supp_table_14a.tsv, supp_table_14b.tsv,
supp_table_14c.tsv.

Example (from the repository root):
    python -m analyses.confounding.summarise --inputs <deposit root> --out-dir out/confounding
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
LABEL_TABLE = "analyses/confounding/label_covariate_confounding.tsv"
METADATA = "analyses/confounding/shi_cell_metadata.npz"
REPLICATION = "analyses/confounding/adjusted_replication.tsv"
PART_B = HERE / "within_animal_permutation.tsv"

# cell type of the data -> name in the paper, in the table's order
CELL_TYPES = {"005 L4-5 IT CTX Glut": "L4-5 IT CTX Glut", "052 Pvalb Gaba": "Pvalb Gaba",
              "151 TH Prkcd Grin2c Glut": "TH Prkcd Grin2c Glut"}
# metadata column -> covariate name in the paper, in the table's order
COVARIATES = {"source": "animal", "sample_label": "library", "batch": "batch"}
# the two replication models, in the order adjusted_replication.py writes them
MODELS = ["category + log cells + cell type", "+ animal / library / batch concentration"]


def n_levels(metadata_npz):
    """Number of animals, libraries and batches in the Shi data (categories of the metadata)."""
    d = np.load(metadata_npz, allow_pickle=True)
    return {cov: len(d[f"{cov}__cats"]) for cov in COVARIATES}


def part_a(conc, levels):
    """Supplementary Table 14a from the per-perturbation concentration table."""
    rows = []
    for ct, name in CELL_TYPES.items():
        for cov, cov_name in COVARIATES.items():
            g = conc[(conc.cell_type == ct) & (conc.covariate == cov)]
            rows.append(dict(cell_type=name, covariate=cov_name, n_levels=levels[cov],
                             n_perturbations=len(g),
                             median_z=g.z.median(), share_z_gt_2=(g.z > 2).mean(),
                             eff_levels_observed=g.eff_levels_obs.mean(),
                             eff_levels_expected=g.eff_levels_null.mean()))
    return pd.DataFrame(rows)


def part_b(t):
    """Supplementary Table 14b from the numbers of the two runs; adds the share of the global
    run's calls that the within-animal run also makes."""
    v = {(r.quantity, r.run): float(r.value) for r in t.itertuples(index=False)}

    def num(key):            # counts stay integers in the table
        x = v[key]
        return int(x) if x.is_integer() and key[0] != "z_correlation_pearson" else x
    shared, called = num(("calls_shared", "both")), num(("calls_q_below_0.05", "global"))
    rows = [("perturbations tested", num(("perturbations_tested", "global")),
             num(("perturbations_tested", "within_animal")), None),
            ("calls at q < 0.05", called, num(("calls_q_below_0.05", "within_animal")), None),
            ("calls shared", None, None, shared),
            ("share of the global calls shared", None, None, shared / called),
            ("z correlation (Pearson)", None, None, num(("z_correlation_pearson", "both"))),
            ("true-negative perturbations called", num(("true_negatives_called", "global")),
             num(("true_negatives_called", "within_animal")), None),
            ("true-negative perturbations tested", num(("true_negatives_tested", "global")),
             num(("true_negatives_tested", "within_animal")), None)]
    return pd.DataFrame(rows, columns=["quantity", "global", "within_animal", "both_runs"],
                        dtype=object)


def part_c(t):
    """Supplementary Table 14c: the pertscan-only coefficient of each model with its 95% CI."""
    assert len(t) == len(MODELS), t
    return pd.DataFrame(dict(model=MODELS, pertscan_only_coefficient=t.psonly_coef.to_numpy(),
                             ci_low=t.lo.to_numpy(), ci_high=t.hi.to_numpy(), p=t.p.to_numpy(),
                             n_arms=t.n.astype(int).to_numpy()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--part-b", default=str(PART_B),
                    help="the numbers of part b, from within_animal_comparison.py "
                         "(default: this folder's)")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    conc = pd.read_csv(inp.path(LABEL_TABLE), sep="\t")
    part_a(conc, n_levels(inp.path(METADATA))).to_csv(out / "supp_table_14a.tsv", sep="\t",
                                                      index=False)
    part_b(pd.read_csv(a.part_b, sep="\t")).to_csv(out / "supp_table_14b.tsv", sep="\t",
                                                   index=False)
    part_c(pd.read_csv(inp.path(REPLICATION), sep="\t")).to_csv(out / "supp_table_14c.tsv",
                                                                sep="\t", index=False)
    print(f"wrote supp_table_14a.tsv, supp_table_14b.tsv, supp_table_14c.tsv to {out}")


if __name__ == "__main__":
    main()
