"""Per-pair z of the three foundation models (UCE, TranscriptFormer, STATE), one inference each.

The embeddings (`baselines/foundation_models/`) were scored with the benchmark's scorer, labels and
pairs. Their per-pair z are deposited under `analyses/latent_benchmark/foundation_scores/`, one file
per dataset, model and statistic. On Shi, energy distance and silhouette of UCE and TranscriptFormer
were scored one cell type at a time: three files, read together. Some files also hold a re-scored
row of a trained method (a check of the scoring run, on Replogle genome-wide the seed-42 scVI-NB);
only the foundation model's rows are read.
"""
import numpy as np
import pandas as pd

MODELS = ["UCE", "TranscriptFormer", "STATE"]
MODEL_KEY = {"UCE": "uce", "TranscriptFormer": "transcriptformer", "STATE": "state"}
DATASETS = ["shi", "santinha", "frangieh", "replogle_essential", "replogle_genome_wide"]
ROOT = "analyses/latent_benchmark/foundation_scores"
SHI_SPLIT = ["L45", "Pvalb", "TH"]          # Shi cell types, scored one at a time


def paths(dataset, model, stat):
    """Deposit paths of one model's per-pair z (several files: per-cell-type scoring of Shi)."""
    base = f"{ROOT}/{dataset}/{MODEL_KEY[model]}"
    if dataset == "shi" and model != "STATE" and stat != "l2":
        return [f"{base}/{stat}_{ct}.csv" for ct in SHI_SPLIT]
    return [f"{base}/{stat}.csv"]


def load_z(inp, dataset, model, stat, ref):
    """z of one model and statistic in the order of ref; pairs and labels checked against ref."""
    z = pd.concat([pd.read_csv(inp.path(p), float_precision="round_trip")
                   for p in paths(dataset, model, stat)], ignore_index=True)
    z = z[z.in_eval.astype(str).str.lower().isin({"true", "1"})]
    if "method" in z.columns and z["method"].nunique() > 1:
        fm = sorted(x for x in z["method"].unique() if str(x).startswith("fm_"))
        if len(fm) != 1:
            raise ValueError(f"{dataset} {model} {stat}: cannot tell the model's rows apart")
        z = z[z["method"] == fm[0]]
    z = z.set_index([z.cell_type.astype(str), z.perturbation.astype(str)])
    key = list(zip(ref.cell_type.astype(str), ref.perturbation.astype(str)))
    if z.index.duplicated().any() or set(z.index) != set(key):
        raise ValueError(f"{dataset} {model} {stat}: pairs differ from the label table")
    z = z.loc[key]
    tp = z.is_tp.astype(str).str.lower().isin({"true", "1"}).to_numpy().astype(int)
    lab = ref["ednd"].to_numpy() if "ednd" in ref.columns else ref["y"].to_numpy()
    if not (tp == lab).all():
        raise ValueError(f"{dataset} {model} {stat}: labels differ from the label table")
    out = z["z"].to_numpy(float)
    if not np.isfinite(out).all():
        raise ValueError(f"{dataset} {model} {stat}: non-finite z")
    return out


def all_paths():
    return [p for ds in DATASETS for m in MODELS for st in ("l2", "energy", "silhouette")
            for p in paths(ds, m, st)]
