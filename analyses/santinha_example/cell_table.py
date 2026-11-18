"""The per-cell table of the Santinha example: each guide-labelled cell's perturbation scores and
its pseudo-posteriors from every classifier run (Fig. 3f, Extended Data Fig. 3a, 3c).

Inputs (the outputs of cell_scores.py and probe_rerun.py):
  --scores   pert_scores.tsv.gz (per guide-labelled cell: score_wilcox25, score_arrayed25)
  --cells    cells.tsv.gz (every cell: cell type, perturbation, control flag, pair)
  --stored   posteriors_stored.tsv.gz (the pseudo-posteriors stored with the gpAE latents)
  --rerun    <model>:<source>=<folder written by probe_rerun.py>, repeated. The source names the
             column family, for example probe_rerun_rng42 and probe_rerun_rng43 for the two random
             streams.
Output (--out): santinha_cells_scores_posteriors.tsv.gz with cell_id, pair_id, score_wilcox25,
score_arrayed25, cell_type, perturbation and one column `posterior__<model>__<source>` per
classifier run: the stored outputs (probe_stored), the re-runs in the order given, and per model
the per-cell mean of streams 42 and 43 (`..._mean2`). Values have eight significant digits.

Models: crps_unw = CRPS, crps_gpae = gpAE-CRPS, nb_unw = NB-VAE, nb_gpae = gpAE-NB. The paper's
table has streams 42 and 43 of every model (NB models with the configured classifier input
scaling) and the NB re-runs without that scaling (probe_rerun_noscale_rng42 and
probe_rerun_noscale_rng43), which no figure uses.

Example:
    python -m analyses.santinha_example.cell_table --scores pert_scores.tsv.gz \\
        --cells cells.tsv.gz --stored posteriors_stored.tsv.gz \\
        --rerun crps_unw:probe_rerun_rng42=crps_unw_stream42 \\
        --rerun crps_unw:probe_rerun_rng43=crps_unw_stream43 ... \\
        --out santinha_cells_scores_posteriors.tsv.gz
"""
import argparse
import os

import numpy as np
import pandas as pd

MODELS = ("crps_unw", "crps_gpae", "nb_unw", "nb_gpae")
# (stream 42, stream 43, their per-cell mean) per column family
MEAN2 = (("probe_rerun_rng42", "probe_rerun_rng43", "probe_rerun_mean2"),
         ("probe_rerun_noscale_rng42", "probe_rerun_noscale_rng43", "probe_rerun_noscale_mean2"))


def parse_reruns(items):
    """['model:source=folder', ...] -> {(model, source): folder}, in the order given."""
    out = {}
    for it in items:
        key, sep, folder = it.partition("=")
        model, sep2, source = key.partition(":")
        if not (sep and sep2) or model not in MODELS or not source:
            raise SystemExit(f"--rerun expects <model>:<source>=<folder>, model in {MODELS}; "
                             f"got {it!r}")
        out[(model, source)] = folder
    return out


def posteriors(stored, reruns):
    """{(model, source): Series indexed by cell_id}: stored outputs, re-runs, two-stream means."""
    st = pd.read_csv(stored, sep="\t")
    post = {}
    for m in MODELS:
        if m in set(st.model):
            post[(m, "probe_stored")] = st[st.model == m].set_index("cell_id").posterior
    for (m, src), d in reruns.items():
        r = pd.read_csv(os.path.join(d, "posteriors_rerun.tsv.gz"), sep="\t").set_index("cell_id")
        post[(m, src)] = r.posterior_rerun
        if "posterior_stored" in r.columns and (m, "probe_stored") in post:
            a = post[(m, "probe_stored")].reindex(r.index)
            assert np.allclose(a.values, r.posterior_stored.values, atol=0, rtol=0), m
    # per-cell mean of the two re-runs: a two-stream average (same settings and folds)
    for m in MODELS:
        for s42, s43, smean in MEAN2:
            if (m, s42) in post and (m, s43) in post:
                a = post[(m, s42)]
                post[(m, smean)] = (a + post[(m, s43)].reindex(a.index)) / 2
    return post


def cell_table(scores, cells, post):
    """Per guide-labelled cell: both scores, cell type, perturbation, one column per source."""
    P = pd.read_csv(scores, sep="\t")
    C = pd.read_csv(cells, sep="\t")
    P = P.merge(C[["cell_id", "cell_type", "perturbation"]], on="cell_id", how="left")
    for (m, src), s in post.items():
        P[f"posterior__{m}__{src}"] = P.cell_id.map(s).values
    return P


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--stored", required=True)
    ap.add_argument("--rerun", action="append", default=[], metavar="MODEL:SOURCE=FOLDER")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    post = posteriors(a.stored, parse_reruns(a.rerun))
    P = cell_table(a.scores, a.cells, post)
    P.to_csv(a.out, sep="\t", index=False, float_format="%.8g")
    print(f"[cells] {len(P)} guide-labelled cells, {len(post)} posterior columns -> {a.out}")


if __name__ == "__main__":
    main()
