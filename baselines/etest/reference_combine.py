"""Combine the perturbation chunks of one reference E-test and correct over the full set.

Each chunk of reference_etest.py (--pert-chunk I/K) ran scperturb.etest with the full number of
permutations on a disjoint subset of the perturbations, after a PCA on all cells. Every
perturbation is permuted against the controls on its own, so its raw p-value follows the same
null as in a single run over the whole partition. Only the multiple-testing correction is redone
here, over all perturbations at once (--correction, Holm-Sidak by default, as scperturb's own).
The per-chunk pvalue_adj is discarded. A single unchunked result can be passed as well; it is
then only re-corrected.

The paper's q-values are Benjamini-Hochberg within each partition, computed from the raw
p-values of etest_results.tsv by write_allgene_tables.py; the corrected column written here is
the package's own correction, kept for reference.

Checks: every chunk complete, all chunks with the same number of permutations and the same
split K, K chunks found, no perturbation in two chunks.

Inputs: --chunk-glob matching the chunk folders of one partition.
Outputs in --out: etest_results.tsv (cell_type, perturbation, edist, pvalue, significant,
pvalue_adj, significant_adj; control row dropped) and meta.json.

Example (Shi, one cell type, 10 chunks):
    python baselines/etest/reference_combine.py \\
        --chunk-glob 'etest/shi_L4_5_50pc_chunk*' --out etest/shi_L4_5_50pc_combined
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--correction", default="holm-sidak")
    a = ap.parse_args(argv)

    dirs = sorted(glob.glob(a.chunk_glob))
    if not dirs:
        raise SystemExit(f"no chunks matched {a.chunk_glob}")
    parts, metas = [], []
    for d in dirs:
        f, mf = os.path.join(d, "etest_results.tsv"), os.path.join(d, "meta.json")
        if not (os.path.exists(f) and os.path.exists(mf)):
            raise SystemExit(f"incomplete chunk: {d}")
        m = json.load(open(mf)); metas.append(m)
        r = pd.read_csv(f, sep="\t")
        r = r[r.perturbation != m["control_condition"]]      # the control row is a placeholder
        parts.append(r[["cell_type", "perturbation", "edist", "pvalue"]])

    runs = {m["runs"] for m in metas}
    if len(runs) != 1:
        raise SystemExit(f"chunks disagree on runs: {runs}")
    # A run made without --pert-chunk records pert_chunk = None: one complete result, nothing to
    # reassemble, but re-correcting it here still gives a table with the chosen correction.
    chunked = [m for m in metas if m.get("pert_chunk")]
    if chunked and len(chunked) != len(metas):
        raise SystemExit(f"mixing chunked and unchunked results: "
                         f"{[m.get('pert_chunk') for m in metas]}")
    if chunked:
        ks = {tuple(m["pert_chunk"].split("/")[1:]) for m in metas}
        if len(ks) != 1:
            raise SystemExit(f"chunks disagree on the split: {ks}")
        expect = int(metas[0]["pert_chunk"].split("/")[1])
        if len(dirs) != expect:
            raise SystemExit(f"expected {expect} chunks, found {len(dirs)}")
    elif len(dirs) != 1:
        raise SystemExit(f"{len(dirs)} unchunked results matched; expected exactly one")

    df = pd.concat(parts, ignore_index=True)
    if df.perturbation.duplicated().any():
        dup = df.perturbation[df.perturbation.duplicated()].unique()[:5]
        raise SystemExit(f"perturbations appear in more than one chunk: {list(dup)}")
    df = df.sort_values("perturbation").reset_index(drop=True)

    rej, padj, _, _ = multipletests(df.pvalue.values, alpha=a.alpha, method=a.correction)
    df["significant"] = df.pvalue < a.alpha
    df["pvalue_adj"] = padj
    df["significant_adj"] = rej

    os.makedirs(a.out, exist_ok=True)
    df.to_csv(f"{a.out}/etest_results.tsv", sep="\t", index=False)
    n = len(df); runs = metas[0]["runs"]
    need = int(np.ceil(n / a.alpha))
    json.dump({**{k: metas[0][k] for k in ("cell_type", "n_pcs", "runs", "dist", "sample_correct",
                                           "control_condition", "min_cells_per_perturbation",
                                           "obsm_key", "n_genes_used", "source_h5ad")},
               "implementation": "scperturb.etest (reference), perturbation-chunked",
               "n_chunks": len(dirs), "n_perts_tested": n, "alpha": a.alpha,
               "correction": a.correction, "correction_applied": "globally, over all perturbations",
               "runs_needed_for_holm_sidak": need,
               "runs_sufficient": runs > need,
               "n_significant_adj": int(rej.sum()),
               "min_pvalue": float(df.pvalue.min()), "min_pvalue_adj": float(padj.min()),
               }, open(f"{a.out}/meta.json", "w"), indent=2)
    print(f"[combine] {len(dirs)} chunks, {n} perturbations, runs={runs} "
          f"(need >{need}: {'OK' if runs > need else 'INSUFFICIENT'})")
    print(f"[combine] {int(rej.sum())} significant at {a.correction} alpha={a.alpha}; "
          f"min p {df.pvalue.min():.2e}, min q {padj.min():.4f}")
    print(f"[combine] -> {a.out}")


if __name__ == "__main__":
    main()
