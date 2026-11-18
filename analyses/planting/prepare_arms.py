#!/usr/bin/env python
"""Planting design, step 1: choose the pairs, build the arms and extract their expression.

Fig. 5c plants non-responding cells into real perturbations of Replogle essential and Frangieh and
measures how much gpAE-Welch gains over Welch in recovering the genes of each perturbation's
held-out cells. This script fixes the design that every training seed uses: 10 detected (ED) pairs
per tier and dataset (no non-targeting or intergenic arms), each split at random into halves A and
B (one tested, the other held out as the yardstick, and the reverse), and per arm the planting of
surplus controls (left out by the control cap, so never seen by gpAE) at fractions f = 0, 0.25,
0.5 and 0.75 of the planted group, nested across f. Arms are tested against the model input's
controls of their cell type (gpAE's control set), the yardstick against 500 held-out surplus
controls per cell type. Every draw is seeded from the md5 of the dataset key (--dataset: k562 =
Replogle essential, frangiehD = Frangieh), the step and the pair or cell type, so the design does
not depend on order; the key also enters every arm id.

Inputs: --model-input, --base-controls (an h5ad with the kept and surplus controls:
replogle_essential_all_cells.h5ad, or the output of extract_frangieh_controls.py), the control
lists of data_prep/<dataset>/ (--kept-tsv, --surplus-tsv), the tier table (--labels) and the
seed-42 latents of gpAE-CRPS and gpAE-NB (only their cell order is checked); each --*-md5 is the
expected md5 of its file. Outputs in --out (refuses to overwrite): design_pairs.tsv,
design_arms.tsv, design_cells.tsv.gz, design_yardstick.tsv.gz, design_surplus_roles.tsv,
expr.h5ad (X = log1p CP10K and layers['counts'] of every cell used) and checks.json.

Example (Replogle essential; the latents are the seed-42 runs' encoded_cells_*__all_iter1.h5ad):
    python analyses/planting/prepare_arms.py --dataset k562 \\
        --model-input replogle_essential_model_input.h5ad --model-input-md5 <md5> \\
        --base-controls replogle_essential_all_cells.h5ad --base-md5 <md5> \\
        --kept-tsv replogle_essential_kept_controls.tsv \\
        --surplus-tsv replogle_essential_left_out_controls.tsv \\
        --labels labels/tables/replogle_essential/tiers.csv --labels-md5 <md5> \\
        --latent-crps <crps latent> --latent-nb <nb latent> --out planting/k562/design
"""
import argparse
import hashlib
import json
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

TIERS = ["WEAK", "MID", "STRONG"]
N_PER_TIER = 10
FRACS = [0.0, 0.25, 0.5, 0.75]
N_HOLD = 500


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def seed_of(*parts):
    return int(hashlib.md5("||".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def rows_of(backed, names):
    """In-memory AnnData of `names` (any order) from a backed AnnData, returned in `names` order."""
    idx = backed.obs_names.get_indexer(names)
    if (idx < 0).any():
        raise SystemExit(f"FATAL: {(idx < 0).sum()} names missing")
    order = np.argsort(idx)
    sub = backed[idx[order]].to_memory()
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    return sub[inv].copy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True, choices=["k562", "frangiehD"],
                    help="k562 = Replogle essential, frangiehD = Frangieh (enters every seed)")
    ap.add_argument("--model-input", dest="frozen", required=True,
                    help="the dataset's model input (<key>_model_input.h5ad)")
    ap.add_argument("--model-input-md5", dest="frozen_md5", required=True)
    ap.add_argument("--base-controls", required=True,
                    help="h5ad holding the kept + surplus controls (Replogle essential: the object "
                         "before the control cap; Frangieh: extract_frangieh_controls.py)")
    ap.add_argument("--base-md5", required=True)
    ap.add_argument("--kept-tsv", required=True)
    ap.add_argument("--surplus-tsv", required=True)
    ap.add_argument("--labels", required=True, help="labels/tables/<dataset>/tiers.csv")
    ap.add_argument("--labels-md5", required=True)
    ap.add_argument("--latent-crps", required=True, help="seed-42 gpAE-CRPS all_iter1 latent")
    ap.add_argument("--latent-nb", required=True, help="seed-42 gpAE-NB all_iter1 latent")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if os.path.exists(a.out):
        sys.exit(f"FATAL: {a.out} exists (never overwrite)")
    os.makedirs(a.out)
    checks = {"dataset": a.dataset}

    for p, m, k in [(a.frozen, a.frozen_md5, "frozen"),
                    (a.base_controls, a.base_md5, "base_controls"),
                    (a.labels, a.labels_md5, "labels")]:
        got = md5(p)
        log(k, p, got)
        if got != m:
            sys.exit(f"FATAL: md5 {k} {got} != {m}")
        checks[f"{k}_md5"] = got
    for p, k in [(a.kept_tsv, "kept_tsv"), (a.surplus_tsv, "surplus_tsv"),
                 (a.latent_crps, "latent_crps"), (a.latent_nb, "latent_nb")]:
        checks[f"{k}_md5"] = md5(p)
        checks[f"{k}_path"] = p

    fz = ad.read_h5ad(a.frozen, backed="r")
    obs = fz.obs
    pert = obs["perturbation"].astype(str).values
    ct = obs["cell_type"].astype(str).values
    log("frozen", fz.shape)

    # ---------- latent order == model-input order (the classifier's cell order) ----------
    for k, p in [("crps", a.latent_crps), ("nb", a.latent_nb)]:
        lat = ad.read_h5ad(p, backed="r")
        same = (lat.n_obs == fz.n_obs) and bool((lat.obs_names == fz.obs_names).all())
        checks[f"latent_{k}_order_equals_frozen"] = same
        log(f"latent {k}: {lat.shape}, order equals frozen: {same}")
        if not same:
            sys.exit(f"FATAL: latent {k} cells/order differ from the frozen file")
        del lat

    # ---------------- controls: model input == kept TSV; surplus disjoint ----------------
    kept = pd.read_csv(a.kept_tsv, sep="\t")
    surp = pd.read_csv(a.surplus_tsv, sep="\t")
    fz_ctrl = obs.index[pert == "control"]
    checks["n_frozen_controls"] = int(len(fz_ctrl))
    if set(fz_ctrl) != set(kept.obs_name):
        sys.exit("FATAL: frozen controls != kept TSV")
    if set(surp.obs_name) & set(obs.index):
        sys.exit("FATAL: surplus controls appear in the frozen file")
    checks["frozen_controls_equal_kept_tsv"] = True
    checks["surplus_disjoint_from_frozen"] = True

    base = ad.read_h5ad(a.base_controls, backed="r")
    bk = rows_of(base, kept.obs_name.values)
    fk = rows_of(fz, kept.obs_name.values)
    if list(bk.var_names) != list(fz.var_names):
        sys.exit("FATAL: base / frozen gene order differs")
    dX = abs(sp.csr_matrix(bk.X, dtype=np.float64) - sp.csr_matrix(fk.X, dtype=np.float64)).max()
    dC = abs(sp.csr_matrix(bk.layers["counts"], dtype=np.float64)
             - sp.csr_matrix(fk.layers["counts"], dtype=np.float64)).max()
    checks["kept_controls_base_vs_frozen_max_abs_X"] = float(dX)
    checks["kept_controls_base_vs_frozen_max_abs_counts"] = float(dC)
    log(f"kept controls base vs frozen: max|dX| {dX}, max|dcounts| {dC}")
    if dX != 0 or dC != 0:
        sys.exit("FATAL: kept controls differ between base and frozen files")
    sv = rows_of(base, surp.obs_name.values)
    if not (sv.obs["perturbation"].astype(str) == "control").all():
        sys.exit("FATAL: surplus cells are not all controls")
    if not (sv.obs["cell_type"].astype(str).values == surp.cell_type.astype(str).values).all():
        sys.exit("FATAL: surplus cell types disagree with the TSV")
    # informational: surplus and kept rows follow the same normalisation rule
    # (log1p of counts * 1e4 / library), with the library taken as obs['ncounts'] and as the
    # row sum of the kept genes
    for tag, sub in [("surplus", sv), ("kept_frozen", fk)]:
        C_ = sp.csr_matrix(sub.layers["counts"], dtype=np.float64)
        X_ = sp.csr_matrix(sub.X, dtype=np.float64)
        for lib_tag, lib in [("ncounts", np.asarray(sub.obs["ncounts"], dtype=np.float64)),
                             ("rowsum", np.asarray(C_.sum(axis=1)).ravel())]:
            rec = sp.diags(1e4 / lib) @ C_
            rec.data = np.log1p(rec.data)
            d_ = float(abs(rec - X_).max())
            checks[f"{tag}_X_vs_log1p_cp10k_{lib_tag}_max_abs"] = d_
            log(f"{tag}: X vs log1p(CP10K by {lib_tag}) max abs {d_:.3g}")

    # ---------------- pair selection ----------------
    lab = pd.read_csv(a.labels)
    cand = lab[(lab.ed) & (~lab.intergenic) & (lab.tier.isin(TIERS))].copy()
    sel = []
    for t in TIERS:
        c = cand[cand.tier == t].sort_values("pair_key")
        rng = np.random.default_rng(seed_of("dilution", a.dataset, "pairs", t))
        pick = rng.choice(len(c), size=min(N_PER_TIER, len(c)), replace=False)
        sel.append(c.iloc[np.sort(pick)])
    sel = pd.concat(sel).reset_index(drop=True)
    log("selected", len(sel), sel.groupby(["tier", "ct"]).size().to_dict())

    # ---------------- surplus roles ----------------
    srows = []
    S_hold, S_dil = {}, {}
    for c_ in sorted(set(sel.ct)):
        names = np.sort(surp.obs_name[surp.cell_type.astype(str) == c_].values)
        perm = np.random.default_rng(
            seed_of("dilution", a.dataset, "surplus", c_)).permutation(len(names))
        names = names[perm]
        S_hold[c_], S_dil[c_] = names[:N_HOLD], names[N_HOLD:]
        srows += [(n, c_, "hold") for n in S_hold[c_]] + [(n, c_, "dil") for n in S_dil[c_]]
        log(f"surplus {c_}: hold {len(S_hold[c_])}, dil {len(S_dil[c_])}")
    pd.DataFrame(srows, columns=["obs_name", "ct", "role"]).to_csv(
        os.path.join(a.out, "design_surplus_roles.tsv"), sep="\t", index=False)

    # ---------------- arms ----------------
    prow, arow, crow, yrow = [], [], [], []
    for _, r in sel.iterrows():
        P = np.sort(obs.index[(ct == r.ct) & (pert == r.pert)].values)
        if len(P) != int(r.n_cells):
            sys.exit(f"FATAL: {r.pair_key}: {len(P)} cells in frozen vs {r.n_cells} in labels")
        perm = np.random.default_rng(
            seed_of("dilution", a.dataset, "half", r.pair_key)).permutation(len(P))
        P = P[perm]
        halves = {"A": P[: len(P) // 2], "B": P[len(P) // 2:]}
        prow.append(dict(dataset=a.dataset, pair_key=r.pair_key, ct=r.ct, pert=r.pert, tier=r.tier,
                         n_cells=len(P), n_A=len(halves["A"]), n_B=len(halves["B"]), n_deg=r.n_deg,
                         qval_l2_sam=r.qval_l2_sam))
        for s, other in [("A", "B"), ("B", "A")]:
            real = halves[s]
            dil = S_dil[r.ct][np.random.default_rng(
                seed_of("dilution", a.dataset, "add", r.pair_key, s)).permutation(len(S_dil[r.ct]))]
            yrow += [(r.pair_key, s, n) for n in halves[other]]
            for f in FRACS:
                n_add = int(round(len(real) * f / (1.0 - f)))
                if n_add > len(dil):
                    sys.exit(f"FATAL: {r.pair_key} {s} f={f}: needs {n_add} > pool {len(dil)}")
                added = dil[:n_add]
                arm_id = f"{a.dataset}|{r.pair_key}|{s}|f{int(round(f * 100)):02d}"
                arow.append(dict(arm_id=arm_id, dataset=a.dataset, pair_key=r.pair_key, ct=r.ct,
                                 pert=r.pert, tier=r.tier, split=s, f=f, n_real=len(real),
                                 n_add=n_add, f_realized=n_add / (len(real) + n_add),
                                 clf_pert=f"{r.pert}__dil{s}{int(round(f * 100)):02d}"))
                crow += [(arm_id, n, "real") for n in real] + [(arm_id, n, "added") for n in added]
    pairs = pd.DataFrame(prow)
    arms = pd.DataFrame(arow)
    pairs.to_csv(os.path.join(a.out, "design_pairs.tsv"), sep="\t", index=False)
    arms.to_csv(os.path.join(a.out, "design_arms.tsv"), sep="\t", index=False)
    pd.DataFrame(crow, columns=["arm_id", "obs_name", "role"]).to_csv(
        os.path.join(a.out, "design_cells.tsv.gz"), sep="\t", index=False)
    pd.DataFrame(yrow, columns=["pair_key", "split", "obs_name"]).to_csv(
        os.path.join(a.out, "design_yardstick.tsv.gz"), sep="\t", index=False)
    log("arms", len(arms), "pairs", len(pairs))
    print(pairs.to_string())

    # ---------------- expression extract ----------------
    P_all = np.concatenate([obs.index[(ct == r.ct) & (pert == r.pert)].values
                            for _, r in pairs.iterrows()])
    C_all = obs.index[(pert == "control") & np.isin(ct, sorted(set(pairs.ct)))].values
    S_all = np.concatenate([np.concatenate([S_hold[c_], S_dil[c_]]) for c_ in sorted(S_hold)])
    fP = rows_of(fz, P_all)
    fC = rows_of(fz, C_all)
    bS = sv[sv.obs_names.get_indexer(S_all)].copy()
    keep_cols = ["cell_type", "perturbation", "ncounts"]
    parts = []
    for sub, grp, src in [(fP, "pert", "frozen"), (fC, "ctrl_comparison", "frozen"),
                          (bS, "surplus", "base")]:
        o = sub.obs[keep_cols].copy()
        o["cell_type"] = o["cell_type"].astype(str)
        o["perturbation"] = o["perturbation"].astype(str)
        o["group"] = grp
        o["source"] = src
        parts.append(ad.AnnData(X=sp.csr_matrix(sub.X, dtype=np.float32), obs=o,
                                layers={"counts": sp.csr_matrix(sub.layers["counts"],
                                                                dtype=np.float32)}))
    E = ad.concat(parts, axis=0, merge="same")
    E.var_names = fz.var_names.copy()
    if not E.obs_names.is_unique:
        sys.exit("FATAL: duplicated cells in the expression extract")
    E.uns = {"note": f"dilution extract of {a.dataset}: P/C from {os.path.basename(a.frozen)} "
                     f"(md5 {checks['frozen_md5']}), S from {os.path.basename(a.base_controls)} "
                     f"(md5 {checks['base_controls_md5']})"}
    ep = os.path.join(a.out, "expr.h5ad")
    E.write_h5ad(ep)
    checks["expr_h5ad_md5"] = md5(ep)
    checks["expr_shape"] = list(E.shape)
    checks["expr_groups"] = E.obs["group"].value_counts().to_dict()
    log("expr", E.shape, checks["expr_groups"])
    with open(os.path.join(a.out, "checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1)
    log("done")


if __name__ == "__main__":
    main()
