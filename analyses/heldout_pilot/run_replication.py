"""Gene-signature replication and pilot Wilcoxon DEGs of one split and cell type of the held-out
pilot screens, for the pilots given by --depths (cluster): shallow,deep (a quarter and half of the
mice) or eighth_a,eighth_b (the two pilots with an eighth). Every evaluable perturbation is scored,
whichever ranking lists it.

Per perturbation and pilot depth (pilot = its pilot cells against the pilot controls; held out = its
held-out cells):
  sig     the signature: the 100 genes with the largest |pooled-variance t| among the genes detected
          in >= 5% of the perturbation's or the controls' pilot cells, own target removed, with their
          signs; held-out score per cell = mean of sign x expression; one-sided permutation p of the
          mean difference, labels shuffled within mouse, against the held-out controls (_nt) and
          against the held-out cells of the cell type's true-negative perturbations, own arm excluded
          (_tn; they cut DNA like the targeting guides).
  sigW    the same with the Welch t of call_evidence/guide_split.py (Fig. 2c) and no detection filter
          (sensitivity).
  all     whole-transcriptome projection: weights = the pilot's pooled t of the genes that pass the
          detection filter, target removed (_nt; sensitivity).
  r_alld  Pearson r of the pilot and held-out mean differences over all genes but the target
          (descriptive).
  pilot_deg_n / pilot_deg_minp: the paper's Wilcoxon DEG count and the smallest gene p (target
          excluded), the DEG-count ranking.
The per-mouse permutation moments (pilot_common.strat_DV) of sig_nt and sig_tn go to
replication_strata.npz for the mouse bootstrap of summarise.py.

Writes replication_pairs.tsv, replication_strata.npz and replication_meta.json into --out, which
must not hold a table yet; summarise.py reads them from
<pairs>/replication/shi/<split>/both/<005|052|151>/ (shallow,deep) and
<pairs>/replication/shi/<split>/eighth_a+eighth_b/<005|052|151>/ (eighth_a,eighth_b).

    python -m analyses.heldout_pilot.run_replication --h5ad shi_005.h5ad --splits <splits dir> \\
        --split s1 --cell-type "005 L4-5 IT CTX Glut" --out <pairs>/replication/shi/s1/both/005
    python -m analyses.heldout_pilot.run_replication --h5ad shi_005.h5ad --splits <splits dir> \\
        --split s1 --cell-type "005 L4-5 IT CTX Glut" --depths eighth_a,eighth_b \\
        --out <pairs>/replication/shi/s1/eighth_a+eighth_b/005
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from analyses.heldout_pilot import pilot_common as H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the cell type's object (prepare_shi.py)")
    ap.add_argument("--splits", required=True, help="folder of shi_universe.tsv and shi_mouse_roles.tsv")
    ap.add_argument("--split", required=True, choices=H.SPLITS)
    ap.add_argument("--cell-type", required=True, choices=H.PARTITIONS)
    ap.add_argument("--depths", default="shallow,deep",
                    help="comma-separated pilots of pilot_common.DEPTHS (shallow,deep or eighth_a,eighth_b)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    depths = args.depths.split(",")
    if not depths or any(d not in H.DEPTHS for d in depths):
        raise SystemExit(f"--depths: {args.depths} (choose from {', '.join(H.DEPTHS)})")
    ds, split, part, out = H.DATASET, args.split, args.cell_type, args.out
    H.refuse_existing(f"{out}/replication_pairs.tsv")
    os.makedirs(out, exist_ok=True)
    u = H.universe(args.splits)
    X, o, genes = H.load_partition(args.h5ad, part, u)
    role = H.roles(args.splits, split, o)
    ctrl = o.is_ctrl.values
    tn_arms = set(u.loc[(u.partition == part) & u.tn, "arm"])
    val = role.eq("V").values
    strata_names, st_code = H.strata_codes(o, role)
    res, dv = [], {}
    for depth in depths:
        ev = H.evaluable(u, part, o, role, depth)
        ev = ev[ev.evaluable].reset_index(drop=True)
        arms = list(ev.arm)
        code_of = {a: i for i, a in enumerate(arms)}
        na = len(arms)
        pert_code = o.pert.map(code_of).fillna(-1).astype(int).values
        pil = role.isin(H.DEPTHS[depth]).values
        cp = np.where(pil & ctrl, na, np.where(pil & (pert_code >= 0), pert_code, -1))
        cv = np.where(val & ctrl, na, np.where(val & (pert_code >= 0), pert_code, -1))
        n_p, m_p, v_p, det_p = H.group_moments(X, cp, na + 1, detection=True)
        n_v, m_v, _ = H.group_moments(X, cv, na + 1)
        vc_rows = np.where(val & ctrl)[0]
        tn_rows = np.where(val & o.pert.isin(tn_arms).values)[0]
        tn_lab = o.pert.values[tn_rows]
        H.log(f"{depth}: {na} arms ({int(ev.tn.sum())} true negatives); pilot controls {int(n_p[na])}, held-out "
              f"controls {int(n_v[na])}, held-out true-negative cells {len(tn_rows)}, strata {len(strata_names)}")
        Xvc = np.asarray(X[vc_rows].todense(), dtype=np.float64)
        Xvt = np.asarray(X[tn_rows].todense(), dtype=np.float32)
        s_vc, s_vt = st_code[vc_rows], st_code[tn_rows]
        det_c = det_p[na] / n_p[na] >= H.DET_MIN
        D = {k: np.zeros((na, len(strata_names))) for k in ("sig_nt", "sig_tn")}
        V = {k: np.zeros((na, len(strata_names))) for k in ("sig_nt", "sig_tn")}
        for i, arm in enumerate(arms):
            rows_v = np.where(val & (pert_code == i))[0]
            s_a = st_code[rows_v]
            notarget = genes != arm
            ok = (det_p[i] / n_p[i] >= H.DET_MIN) | det_c
            r = dict(dataset=ds, split=split, depth=depth, partition=part, arm=arm, tn=bool(ev.tn[i]),
                     n_pilot=int(n_p[i]), n_val=int(n_v[i]), n_sig_ok=int((ok & notarget).sum()))
            Xa = np.asarray(X[rows_v].todense(), dtype=np.float64)
            lab_nt = np.r_[np.ones(len(rows_v), bool), np.zeros(len(vc_rows), bool)]
            strata_nt = np.r_[s_a, s_vc]
            # primary signature
            t_p = H.pooled_t(m_p[i], v_p[i], n_p[i], m_p[na], v_p[na], n_p[na])
            top, sgn = H.signature(t_p, genes, arm, ok=ok)
            ya = Xa[:, top] @ sgn / len(top)
            y = np.r_[ya, Xvc[:, top] @ sgn / len(top)]
            d, p, pw = H.perm_test_mean_diff(y, lab_nt, strata_nt, seed=H.seed_of("SIGNT", ds, split, part, depth, arm))
            D["sig_nt"][i], V["sig_nt"][i] = H.strat_DV(y, lab_nt, np.r_[s_a, s_vc], len(strata_names))
            r.update(rep_sig_diff=d, rep_sig_p=p, rep_sig_pwelch=pw, sig_absent_frac=float((det_p[i, top] == 0).mean()),
                     sig_mean_abs_t=float(np.abs(t_p[top]).mean()))
            ref = tn_lab != arm
            y2 = np.r_[ya, Xvt[ref][:, top].astype(np.float64) @ sgn / len(top)]
            lab2 = np.r_[np.ones(len(rows_v), bool), np.zeros(int(ref.sum()), bool)]
            d2, p2, pw2 = H.perm_test_mean_diff(y2, lab2, np.r_[s_a, s_vt[ref]], n_perm=H.N_PERM_TNREF,
                                                seed=H.seed_of("SIGTN", ds, split, part, depth, arm))
            D["sig_tn"][i], V["sig_tn"][i] = H.strat_DV(y2, lab2, np.r_[s_a, s_vt[ref]], len(strata_names))
            r.update(rep_sig_tn_diff=d2, rep_sig_tn_p=p2, rep_sig_tn_pwelch=pw2, n_tnref=int(ref.sum()))
            # Welch signature (Fig. 2c formula, no filter)
            tw = H.welch_t(m_p[i], v_p[i], n_p[i], m_p[na], v_p[na], n_p[na])
            topw, sgnw = H.signature(tw, genes, arm)
            yw = np.r_[Xa[:, topw] @ sgnw, Xvc[:, topw] @ sgnw] / len(topw)
            dw, pw_, _ = H.perm_test_mean_diff(yw, lab_nt, strata_nt, seed=H.seed_of("SIGW", ds, split, part, depth, arm))
            r.update(rep_sigW_diff=dw, rep_sigW_p=pw_, sigW_absent_frac=float((det_p[i, topw] == 0).mean()),
                     sig_overlap_welch=float(len(set(top) & set(topw)) / len(top)))
            # whole-transcriptome projection
            w = np.where(ok & notarget, t_p, 0.0)
            w = w / np.abs(w).sum()
            ya_ = np.r_[Xa @ w, Xvc @ w]
            da, pa, _ = H.perm_test_mean_diff(ya_, lab_nt, strata_nt, seed=H.seed_of("ALL", ds, split, part, depth, arm))
            r.update(rep_all_diff=da, rep_all_p=pa)
            dp_, dv_ = (m_p[i] - m_p[na])[notarget], (m_v[i] - m_v[na])[notarget]
            r["r_alld"] = float(np.corrcoef(dp_, dv_)[0, 1])
            res.append(r)
        for k in D:
            dv[f"{depth}_{k}_D"], dv[f"{depth}_{k}_V"] = D[k].astype(np.float32), V[k].astype(np.float32)
        dv[f"{depth}_arms"] = np.array(arms, dtype=str)
        # pilot Wilcoxon DEG counts (arms vs pilot controls)
        rows_pa = np.where(pil & (pert_code >= 0))[0]
        Xpc = np.asarray(X[np.where(pil & ctrl)[0]].todense(), dtype=np.float64)
        degs, minp = H.wilcoxon_deg_counts(X[rows_pa], pert_code[rows_pa], na, Xpc, genes, np.array(arms, dtype=object))
        for i in range(na):
            res[-na + i]["pilot_deg_n"] = int(degs[i])
            res[-na + i]["pilot_deg_minp"] = float(minp[i])
        last = pd.DataFrame(res[-na:])
        tg, tn = last[~last.tn], last[last.tn]
        H.log(f"{depth}: replicated targeting {int((tg.rep_sig_p < .05).sum())}/{len(tg)} (true-negative reference "
              f"{int((tg.rep_sig_tn_p < .05).sum())}); true negatives {int((tn.rep_sig_p < .05).sum())}/{len(tn)} "
              f"(true-negative reference {int((tn.rep_sig_tn_p < .05).sum())}); Welch signature targeting "
              f"{int((tg.rep_sigW_p < .05).sum())}; absent-gene share {last.sig_absent_frac.mean():.3f} (Welch "
              f"{last.sigW_absent_frac.mean():.3f}); arms with >= 1 DEG {int((degs > 0).sum())}")
    pd.DataFrame(res).to_csv(f"{out}/replication_pairs.tsv", sep="\t", index=False, float_format="%.6g")
    np.savez_compressed(f"{out}/replication_strata.npz", strata=strata_names.astype(str), **dv)
    meta = dict(dataset=ds, split=split, partition=part, depths=depths, k_signature=H.K_SIG, det_min=H.DET_MIN, n_perm=H.N_PERM_REP,
                n_perm_tnref=H.N_PERM_TNREF, n_min=H.N_MIN, n_strata=len(strata_names),
                **H.provenance([args.h5ad, __file__, H.__file__] + H.split_files(args.splits)))
    json.dump(meta, open(f"{out}/replication_meta.json", "w"), indent=2, default=str)
    H.log("done")


if __name__ == "__main__":
    main()
