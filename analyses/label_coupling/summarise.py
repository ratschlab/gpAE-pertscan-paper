"""Source data of Supplementary Table 8: does labelling and scoring on the same cells inflate gpAE's
AUPRC?

pertscan labelled the pairs on half A of each pair's cells (the label half). Every method's
full-data latent (five training seeds) was then scored on the cells of half A and, separately, on
the cells of half B (the independent half), against the half-A labels. Per method, the AUPRC drop
is the mean AUPRC over seeds on the label half minus that on the independent half. The extra drop
for gpAE is gpAE's drop minus its unweighted counterpart's; it would be positive if gpAE's weights
had absorbed the chance fluctuations behind the labels. The table also gives gpAE minus its
counterpart on the independent half. 95% CIs: two-level bootstrap over pairs (within label) and
seeds, B 1,000, numpy default_rng(20261105) (readout.py, readout_genome_wide.py).

Inputs (deposit root, listed in inputs.tsv): the readouts of Shi (AUPRC per view and method,
contrasts) and of Replogle genome-wide (its table, all positives and by tier). Output in --out-dir:
supp_table_8.tsv (all positives, the printed rows).

Example (from the repository root):
    python -m analyses.label_coupling.summarise --inputs <deposit root> --out-dir out/label_coupling
"""
import argparse
from pathlib import Path

import pandas as pd

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
SHI_AUPRC = "analyses/label_coupling/readout/shi/auprc.tsv"
SHI_CONTRASTS = "analyses/label_coupling/readout/shi/contrasts.tsv"
GW_TABLE = "analyses/label_coupling/readout/replogle_genome_wide/table.tsv"
STATS = ["l2", "energy", "silhouette"]
PAIRS = [("gpAE-NB", "NB-VAE"), ("gpAE-CRPS", "CRPS")]
CODE = {"gpAE-NB": "gpae_nb", "NB-VAE": "nb_vae", "gpAE-CRPS": "gpae_crps", "CRPS": "crps"}
COLUMNS = ["dataset", "statistic", "comparison", "label_half_positives", "n_pairs",
           "gpae_auprc_label_half", "gpae_auprc_independent_half", "gpae_drop",
           "counterpart_auprc_label_half", "counterpart_auprc_independent_half", "counterpart_drop",
           "extra_drop_gpae", "extra_drop_ci_lo", "extra_drop_ci_hi", "lead_independent_half",
           "lead_ci_lo", "lead_ci_hi"]


def shi_rows(inp):
    """Shi: views labA (label half) and newB (independent half) of the readout."""
    a = pd.read_csv(inp.path(SHI_AUPRC), sep="\t", float_precision="round_trip")
    c = pd.read_csv(inp.path(SHI_CONTRASTS), sep="\t", float_precision="round_trip")
    a = a[a.dataset == "shi"].set_index(["stat", "view", "method"])
    c = c[c.dataset == "shi"].set_index(["stat", "view", "contrast"])
    rows = []
    for st in STATS:
        for g, b in PAIRS:
            gA, gB = a.loc[(st, "labA", CODE[g])], a.loc[(st, "newB", CODE[g])]
            bA = a.loc[(st, "labA", CODE[b]), "ap_mean"]
            bB = a.loc[(st, "newB", CODE[b]), "ap_mean"]
            name = f"{CODE[g]} - {CODE[b]}"
            ext = c.loc[(st, "inflation (labA - newB)", name)]
            lead = c.loc[(st, "newB", name)]
            rows.append(dict(dataset="Shi", statistic=st, comparison=f"{g} vs {b}",
                             label_half_positives=int(gB.n_pos), n_pairs=int(gB.n_pairs),
                             gpae_auprc_label_half=gA.ap_mean,
                             gpae_auprc_independent_half=gB.ap_mean,
                             gpae_drop=gA.ap_mean - gB.ap_mean, counterpart_auprc_label_half=bA,
                             counterpart_auprc_independent_half=bB, counterpart_drop=bA - bB,
                             extra_drop_gpae=ext.delta, extra_drop_ci_lo=ext.lo,
                             extra_drop_ci_hi=ext.hi, lead_independent_half=lead.delta,
                             lead_ci_lo=lead.lo, lead_ci_hi=lead.hi))
    return rows


def genome_wide_rows(inp):
    t = pd.read_csv(inp.path(GW_TABLE), sep="\t", float_precision="round_trip")
    t = t[t.tier == "all"]
    rows = []
    for st in STATS:
        for g, b in PAIRS:
            r = t[(t.statistic == st) & (t.comparison == f"{g} vs {b}")].iloc[0]
            rows.append(dict(dataset="Replogle genome-wide", statistic=st,
                             comparison=f"{g} vs {b}",
                             label_half_positives=int(r.label_half_positives),
                             n_pairs=int(r.n_pairs),
                             gpae_auprc_label_half=r.gpAE_auprc_label_half,
                             gpae_auprc_independent_half=r.gpAE_auprc_independent_half,
                             gpae_drop=r.gpAE_drop,
                             counterpart_auprc_label_half=r.backbone_auprc_label_half,
                             counterpart_auprc_independent_half=r.backbone_auprc_independent_half,
                             counterpart_drop=r.backbone_drop, extra_drop_gpae=r.extra_drop_gpAE,
                             extra_drop_ci_lo=r.extra_drop_lo, extra_drop_ci_hi=r.extra_drop_hi,
                             lead_independent_half=r.lead_independent_half, lead_ci_lo=r.lead_lo,
                             lead_ci_hi=r.lead_hi))
    return rows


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
    t = pd.DataFrame(shi_rows(inp) + genome_wide_rows(inp))[COLUMNS]
    t.to_csv(out / "supp_table_8.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
