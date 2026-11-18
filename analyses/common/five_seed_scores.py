"""Per-pair z of the five-seed latent benchmark, read from the data deposit.

The benchmark scores every method's latent space (five training seeds; PCA one fit) per
perturbation-cell type pair with the permutation-calibrated l2 distance, energy distance and
silhouette (`scoring/`). The per-pair z of one dataset and statistic are collected in one table,
`scores/<dataset>/five_seed_benchmark/<statistic>.csv.gz`, with the columns `method_base` (the
method as it is named in that dataset's score files), `seed`, `cell_type`, `perturbation`,
`n_pert_cells`, `n_ctrl_cells`, `is_tp`, `in_eval`, `T_obs` and `z`.

`load` maps the method names to the paper's names, reads the dataset's label table and checks the
scores with `scoring.benchmark_tables.build_matrices`: every method, seed and statistic holds
exactly the labelled pairs with the same labels and cell counts, all z are finite, and every method
has its five seeds. Used by the analyses latent_benchmark, responding_half and wilcoxon_labels.

Example:
    >>> from analyses.common.deposit import Inputs
    >>> from analyses.common.five_seed_scores import load
    >>> ref, Z, scores, checks = load(Inputs("analyses/latent_benchmark", root), "shi")
"""
import pandas as pd

from scoring.benchmark_tables import DATASETS as TABLE_DATASETS
from scoring.benchmark_tables import (STATS, _standardise, build_matrices, load_reference,
                                      read_csv_any)

DATASETS = ["shi", "santinha", "frangieh", "replogle_essential", "replogle_genome_wide"]
SCORES = "scores/{dataset}/five_seed_benchmark/{stat}.csv.gz"

# method names of the score files -> the paper's names
_TRAINED = {"gpae_nb": "gpAE-NB", "gpae_crps": "gpAE-CRPS", "nbvae_unw": "NB-VAE",
            "crps_unw": "CRPS", "mse": "MSE-AE", "scvi_nb": "scVI-NB", "scvi_zinb": "scVI-ZINB",
            "cvi": "ContrastiveVI", "pca": "PCA", "cvip_library_heuristic": "ContrastiveVI+"}
_PAPER = {m: m for m in ["gpAE-NB", "gpAE-CRPS", "NB-VAE", "CRPS", "MSE-AE", "scVI-NB",
                         "scVI-ZINB", "ContrastiveVI", "PCA"]}
_PAPER["contrastiveVI+"] = "ContrastiveVI+"
_GENOME_WIDE = {"nbvae_L3_final": "gpAE-NB", "crps_L3_final": "gpAE-CRPS",
                "nbvae_unw27000": "NB-VAE", "crps_unw27000": "CRPS", "scvi_auto_nb": "scVI-NB",
                "scvi_auto_zinb": "scVI-ZINB", "mse_unw27000": "MSE-AE",
                "cvi_auto": "ContrastiveVI", "cvip_library": "ContrastiveVI+", "pca50": "PCA"}
NAMES = {"shi": _TRAINED, "santinha": _TRAINED, "frangieh": _PAPER, "replogle_essential": _PAPER,
         "replogle_genome_wide": _GENOME_WIDE}


def definition(dataset):
    """The dataset's settings in scoring.benchmark_tables: label table(s), pair and positive counts,
    scopes, bootstrap seed word."""
    return TABLE_DATASETS[dataset]


def label_tables(dataset):
    """Repository paths of the label tables `load` reads (they ship in git under labels/tables/)."""
    D = definition(dataset)
    return [D["reference"]] + ([D["ednd_reference"]] if "ednd_reference" in D else [])


def score_paths(dataset):
    return {st: SCORES.format(dataset=dataset, stat=st) for st in STATS}


def read_scores(inp, dataset):
    """The standardised long table of one dataset (all statistics), method names mapped."""
    names = NAMES[dataset]
    parts = []
    for st, rel in score_paths(dataset).items():
        d = read_csv_any(str(inp.path(rel)))
        unknown = set(d["method_base"]) - set(names)
        if unknown:
            raise ValueError(f"{rel}: unknown methods {sorted(unknown)}")
        d["method"] = d["method_base"].map(names)
        d["stat"] = st
        parts.append(d)
    return _standardise(pd.concat(parts, ignore_index=True))


def load(inp, dataset):
    """(ref, Z, scores, checks) of one dataset.

    ref     the label table: sorted pairs, label y, tier (Santinha: POS / NEG and the ED/ND label)
    Z       {statistic: {method: {seed: z in the order of ref}}}
    scores  the long table
    checks  lines that say what was checked
    """
    D = definition(dataset)
    for rel in label_tables(dataset):
        inp.path(rel)                      # listed in inputs.tsv and present
    ref = load_reference(D, repo=str(inp.root))
    scores = read_scores(inp, dataset)
    Z, _, checks = build_matrices(D["label"], scores, ref)
    return ref, Z, scores, checks
