"""Agreement of the two held-out halves of every pair (Fig. 2c, technical evidence; Shi and Replogle
essential).

For each (cell type, perturbation) pair of --pairs: the Welch t of every gene for the pair's half-A
cells against the cell type's half-A controls, and the same for half B against the half-B controls
(the halves of split_cells.py: deterministic per barcode within every group, controls included, so
the halves share no cells and no controls). Scores, the perturbation's own target removed: `r_all`,
the Pearson r of the two halves' t over all genes (the score of Fig. 2c); `rep`, the mean over the
100 genes with the largest |t| in one half of sign(t) x the other half's t, both directions
averaged.
Pairs with fewer than 10 cells in a half are not scored. Groups come from the calls on all cells, so
the measure treats the two tests alike.

--exclude (optional) names further genes to leave out of a perturbation's signatures (columns
perturbation, gene; genes as var names). Replogle essential uses it with pertscan's exclusion table
(the two target aliases and the nearest gene that CRISPR interference repressed with 317 targets),
so that the signatures use the genes pertscan tested. The output then has the column `n_excluded`,
the genes left out besides the target.

    python -m analyses.call_evidence.half_agreement --h5ad shi_label_input.h5ad \
        --split shi_model_input_halves.tsv --pairs guide_split_pairs.tsv --control Non_target \
        --cell-type-column predicted_group --perturbation-column gene_target \
        --out half_agreement_shi.tsv
    python -m analyses.call_evidence.half_agreement --h5ad replogle_essential_label_input.h5ad \
        --split replogle_essential_model_input_halves.tsv --pairs half_agreement_pairs_k562.tsv \
        --control control --cell-type-column cell_type --perturbation-column perturbation \
        --exclude labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv \
        --out half_agreement_k562.tsv
"""
import argparse
import sys, time
import numpy as np, pandas as pd, anndata as ad
from scipy import sparse
K = 100


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the dataset (log-normalised X)")
    ap.add_argument("--split", required=True, help="the split table of split_cells.py")
    ap.add_argument("--pairs", required=True, help="pairs to score: cell_type, perturbation, grp")
    ap.add_argument("--control", required=True, help="control label of the perturbation column")
    ap.add_argument("--cell-type-column", required=True)
    ap.add_argument("--perturbation-column", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", help="further genes to leave out per perturbation: perturbation, gene")
    a = ap.parse_args()
    src, split_f, pairs_f, out_f, excl_f = a.h5ad, a.split, a.pairs, a.out, a.exclude
    CTRL, CTC, PC = a.control, a.cell_type_column, a.perturbation_column
    t0 = time.time()
    S = pd.read_csv(split_f, sep="\t", dtype=str)
    P = pd.read_csv(pairs_f, sep="\t", dtype={"cell_type": str, "perturbation": str})
    import os
    # files under 20 GB are read into memory in one sequential pass: backed row indexing of a large
    # share of a chunked CSR re-reads the same compressed chunks many times (the Replogle file: ~200
    # GB read in 47 min for ~9 GB of data)
    a = ad.read_h5ad(src) if os.path.getsize(src) < 20e9 else ad.read_h5ad(src, backed="r")
    names = pd.Index(a.obs_names)
    genes = np.asarray(a.var_names)
    print(
            f"[load] {a.n_obs} cells x {a.n_vars} genes; split {len(S)} cells; {len(P)} pairs; "
            f"{time.time()-t0:.0f}s", flush=True)
    EXCL = {}
    if excl_f:
        E = pd.read_csv(excl_f, sep="\t", dtype=str)
        missing = sorted(set(E.gene) - set(genes))
        assert not missing, f"{len(missing)} genes to exclude are not in {src}: {missing[:5]}"
        EXCL = {p: np.isin(genes, sorted(set(q.gene))) for p, q in E.groupby("perturbation")}
        print(f"[exclude] {len(E)} genes for {len(EXCL)} perturbations from {excl_f}", flush=True)
    rows = []
    for ct, Pc in P.groupby("cell_type"):
        s = S[(S.cell_type == ct) & (S.perturbation.isin(set(Pc.perturbation) | {CTRL}))]
        pos = names.get_indexer(s.obs_name)
        assert (pos >= 0).all(), f"{int((pos < 0).sum())} split barcodes missing in {src}"
        order = np.argsort(pos)
        idx = pos[order]; s = s.iloc[order].reset_index(drop=True)
        X = a.X[idx]
        X = X.to_memory() if hasattr(X, "to_memory") else X
        X = sparse.csr_matrix(X, dtype=np.float32)
        print(f"[{ct}] {len(idx)} cells, X max {float(X[:2000].max()):.2f}, {time.time()-t0:.0f}s",
              flush=True)
        ctrl = {h: np.where((s.perturbation.values == CTRL) & (s.half.values == h))[0]
                for h in "AB"}
        CS = {}
        for h in "AB":
            Xc = X[ctrl[h]]
            mc = np.asarray(Xc.mean(0)).ravel()
            vc = (np.asarray(Xc.multiply(Xc).mean(0)).ravel()
                  - mc ** 2) * len(ctrl[h]) / max(len(ctrl[h]) - 1, 1)
            CS[h] = (mc, vc, len(ctrl[h]))

        def welch(rows_, h):
            mc, vc, nc = CS[h]
            Sx = X[rows_]; n = len(rows_)
            m = np.asarray(Sx.mean(0)).ravel()
            v = (np.asarray(Sx.multiply(Sx).mean(0)).ravel() - m ** 2) * n / max(n - 1, 1)
            return (m - mc) / np.sqrt(v / n + vc / nc + 1e-8)

        for r in Pc.itertuples(index=False):
            cells = {h: np.where((s.perturbation.values == r.perturbation) & (s.half.values
                    == h))[0] for h in "AB"}
            rec = dict(cell_type=ct, perturbation=r.perturbation, grp=r.grp, n_A=len(cells["A"]),
                       n_B=len(cells["B"]),
                       n_ctrl_A=len(ctrl["A"]), n_ctrl_B=len(ctrl["B"]))
            if min(len(cells["A"]), len(cells["B"])) < 10:
                rows.append({**rec, "status": "half below 10 cells"}); continue
            keep = genes != r.perturbation
            if excl_f:
                drop = EXCL.get(r.perturbation, np.zeros(len(genes), bool)) & keep
                keep = keep & ~drop
                rec["n_excluded"] = int(drop.sum())
            tA, tB = welch(cells["A"], "A")[keep], welch(cells["B"], "B")[keep]

            def rep(ta, tb):
                top = np.argsort(-np.abs(ta))[:K]
                return float(np.mean(np.sign(ta[top]) * tb[top]))
            rows.append({**rec, "status": "ok", "rep": (rep(tA, tB) + rep(tB, tA)) / 2,
                         "r_all": float(np.corrcoef(tA, tB)[0, 1])})
        print(f"[{ct}] {len(Pc)} pairs done, {time.time()-t0:.0f}s", flush=True)
        del X
    pd.DataFrame(rows).to_csv(out_f, sep="\t", index=False, float_format="%.5g")
    print(f"[done] {len(rows)} pairs -> {out_f}, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
