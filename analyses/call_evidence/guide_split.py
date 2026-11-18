"""Replication on held-out guides (Fig. 2c, technical evidence; Shi and Frangieh).

For each (cell type, perturbation) pair of --pairs: the pair's guides with at least 3 cells are
split
into two sets with similar cell counts (greedy: the largest guide goes to the smaller set; at least
10
cells per set); per set, the Welch t of every gene against the cell type's controls (log-normalised
X; the perturbation's own target removed). With --split-controls the controls are split at random
(numpy.random.default_rng(0)) into two halves and each guide set is compared with its own half, so
the two sets' t share no control cells. Scores, both directions averaged: `rep`, the mean of
sign(t_set1) x t_set2 over the 100 genes with the largest |t| in one set; `r_all`, the Pearson r of
the two sets' t over all genes (the score of Fig. 2c). A real knockout effect replicates across
guides (different reagents, different cells).

Writes one row per pair with its status, cells per set, the guides of each set and both scores.

    python -m analyses.call_evidence.guide_split --h5ad shi_label_input.h5ad \
        --pairs guide_split_pairs.tsv --out guide_split_replication_splitctrl.tsv \
        --control Non_target --cell-type-column predicted_group --perturbation-column gene_target \
        --guide-column guide_call --split-controls
"""
import argparse
import sys, time
import numpy as np, pandas as pd, anndata as ad
from scipy import sparse
K, MIN_SET = 100, 10


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the dataset (log-normalised X)")
    ap.add_argument("--pairs", required=True, help="pairs to score: cell_type, perturbation, grp")
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", required=True, help="control label of the perturbation column")
    ap.add_argument("--cell-type-column", required=True)
    ap.add_argument("--perturbation-column", required=True)
    ap.add_argument("--guide-column", required=True)
    ap.add_argument("--split-controls", action="store_true",
                    help="compare each guide set with its own random half of the controls")
    a = ap.parse_args()
    src, pairs_f, out_f = a.h5ad, a.pairs, a.out
    CTRL, CTC, PC, GC = a.control, a.cell_type_column, a.perturbation_column, a.guide_column
    SPLITCTRL = a.split_controls
    t0 = time.time()
    P = pd.read_csv(pairs_f, sep="\t", dtype={"cell_type": str, "perturbation": str})
    a = ad.read_h5ad(src, backed="r")
    obs = a.obs[[CTC, PC, GC]].astype(str).set_axis(["predicted_group", "gene_target",
                                                     "guide_call"], axis=1)
    genes = np.asarray(a.var_names)
    print(f"[load] {a.n_obs} cells x {a.n_vars} genes; obs read in {time.time()-t0:.0f}s",
          flush=True)
    rows = []
    for ct, Pc in P.groupby("cell_type"):
        in_ct = (obs.predicted_group == ct).values
        sel = in_ct & (obs.gene_target.isin(set(Pc.perturbation) | {CTRL})).values
        idx = np.sort(np.where(sel)[0])
        X = a.X[idx]
        X = X.to_memory() if hasattr(X, "to_memory") else X
        X = sparse.csr_matrix(X, dtype=np.float32)
        o = obs.iloc[idx].reset_index(drop=True)
        xmax = float(X[: min(2000, X.shape[0])].max())
        ctrl_all = np.where(o.gene_target.values == CTRL)[0]
        halves = [ctrl_all]
        if SPLITCTRL:
            perm = np.random.default_rng(0).permutation(ctrl_all)
            halves = [np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:])]
        CS = []
        for ctrl in halves:
            Xc = X[ctrl]
            mc = np.asarray(Xc.mean(0)).ravel()
            vc = (np.asarray(Xc.multiply(Xc).mean(0)).ravel()
                  - mc ** 2) * len(ctrl) / max(len(ctrl) - 1, 1)
            CS.append((mc, vc, len(ctrl)))
        print(
                f"[{ct}] {len(idx)} cells loaded ({len(ctrl_all)} controls, split {SPLITCTRL}), X "
                f"max {xmax:.2f}, "
              f"{time.time()-t0:.0f}s", flush=True)

        def welch(rows_, h=0):
            mc, vc, nc = CS[h if SPLITCTRL else 0]
            S = X[rows_]
            n = len(rows_)
            m = np.asarray(S.mean(0)).ravel()
            v = (np.asarray(S.multiply(S).mean(0)).ravel() - m ** 2) * n / max(n - 1, 1)
            se = np.sqrt(v / n + vc / nc + 1e-8)
            return (m - mc) / se

        for r in Pc.itertuples(index=False):
            cells = np.where(o.gene_target.values == r.perturbation)[0]
            gc = o.guide_call.values[cells]
            cnt = pd.Series(gc).value_counts()
            cnt = cnt[cnt >= 3]
            rec = dict(cell_type=ct, perturbation=r.perturbation, grp=r.grp, n_cells=len(cells),
                       n_guides=len(cnt))
            if len(cnt) < 2:
                rows.append({**rec, "status": "fewer than 2 guides"}); continue
            # greedy balance: largest guide to the smaller set
            s1, s2, c1, c2 = [], [], 0, 0
            for g, c in cnt.sort_values(ascending=False).items():
                if c1 <= c2: s1.append(g); c1 += c
                else: s2.append(g); c2 += c
            if min(c1, c2) < MIN_SET:
                rows.append({**rec, "status": f"set below {MIN_SET} cells", "n_set1": c1,
                             "n_set2": c2}); continue
            t1 = welch(cells[np.isin(gc, s1)], 0); t2 = welch(cells[np.isin(gc, s2)], 1)
            keep = genes != r.perturbation
            t1, t2 = t1[keep], t2[keep]
            def rep(ta, tb):
                top = np.argsort(-np.abs(ta))[:K]
                return float(np.mean(np.sign(ta[top]) * tb[top]))
            rows.append({**rec, "status": "ok", "n_set1": c1, "n_set2": c2,
                         "guides_set1": ",".join(s1), "guides_set2": ",".join(s2),
                         "rep_1to2": rep(t1, t2), "rep_2to1": rep(t2, t1), "rep": (rep(t1, t2)
                                 + rep(t2, t1)) / 2,
                         "r_all": float(np.corrcoef(t1, t2)[0, 1])})
        print(f"[{ct}] {len(Pc)} pairs done, {time.time()-t0:.0f}s", flush=True)
        del X
    pd.DataFrame(rows).to_csv(out_f, sep="\t", index=False, float_format="%.5g")
    print(f"[done] {len(rows)} pairs -> {out_f}, {time.time()-t0:.0f}s", flush=True)
    print(f"[done] {len(rows)} pairs -> {out_f}, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
