"""The table of the PCA reconstructions (the PCA rows of Fig. 6c): one row per dataset and variant.

For each dataset, reads the decode records of pca_reconstruction.py
(<decode-dir>/<dataset>__<variant>__fixed42/COMPLETE.json) and the scorer's records of the same
folders (<scores-dir>/<dataset>__<variant>__fixed42/COMPLETE.json). Writes the scorer's eight
metrics with the PCA provenance: the hashes of the fit, the latent replay error, the share of
negative entries before clipping and the variance captured. Variants: pca (clipped at 0, the row of
the paper) and pca_noclip (unclipped).

Output: --out (pca_recon_scores.tsv), numbers to 10 significant digits.

Example:
    python -m analyses.reconstruction_metrics.pca_table --decode-dir recon/decode \\
        --scores-dir recon/scores --datasets santinha shi replogle_essential frangieh \\
        --out pca_recon_scores.tsv
"""
import argparse
import json
import os

import pandas as pd

METRICS = ["wasserstein_all", "wasserstein_median", "mean_pearson_nonzero_genes", "icc_a1",
           "icc_31", "mantel_r", "knn_jaccard", "energy_distance"]
VARIANTS = ("pca", "pca_noclip")


def pca_rows(decode_dir, scores_dir, datasets):
    rows = []
    for ds in datasets:
        for v in VARIANTS:
            tag = f"{ds}__{v}__fixed42"
            dec = json.load(open(os.path.join(decode_dir, tag, "COMPLETE.json")))
            sc = json.load(open(os.path.join(scores_dir, tag, "COMPLETE.json")))
            assert dec["status"] == "COMPLETE" and sc["status"] == "COMPLETE", tag
            assert sc["cells_sha256"] == dec["cells_sha256"], tag
            assert sc["genes_sha256"] == dec["genes_sha256"], tag
            p = dec["pca"]
            d = p["diagnostics"]
            rows.append(dict(
                dataset=ds, variant=v, method=sc["method"], tag=tag, seed=sc["seed"],
                n_cells=sc["n_cells"], n_genes=sc["n_genes"], **{m: sc[m] for m in METRICS},
                readout=sc["readout"], cells_sha256=sc["cells_sha256"],
                genes_sha256=sc["genes_sha256"], pca_latent_sha256=p["latent_sha256"],
                pca_model_sha256=p["pca_model_sha256"], pca_sklearn_fit=p["sklearn_fit"],
                pca_sklearn_load=p["sklearn_load"],
                latent_replay_max_abs_error=p["latent_replay_max_abs_error"],
                frac_entries_negative_before_clip=d["frac_entries_negative_before_clip"],
                min_value_before_clip=d["min_value_before_clip"],
                frac_of_original_zeros_reconstructed_negative=d[
                    "frac_of_original_zeros_reconstructed_negative"],
                frac_variance_of_10k_captured=d["frac_variance_of_10k_captured"],
                explained_variance_ratio_sum_fit=d["explained_variance_ratio_sum_fit"],
                recon_clipped_sum_expm1_median=d["recon_clipped_sum_expm1"]["median"],
                source_decode=p["source_decode"], score_elapsed_s=sc.get("elapsed_seconds")))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--decode-dir", required=True,
                    help="folder of the decode folders of pca_reconstruction.py")
    ap.add_argument("--scores-dir", required=True,
                    help="folder of the scorer's folders of the same tags")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = pca_rows(a.decode_dir, a.scores_dir, a.datasets)
    t.to_csv(a.out, sep="\t", index=False, float_format="%.10g")
    print(t[["dataset", "variant"] + METRICS].to_string(index=False))


if __name__ == "__main__":
    main()
