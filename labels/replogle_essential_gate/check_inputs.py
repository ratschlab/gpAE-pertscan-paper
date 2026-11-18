#!/usr/bin/env python3
"""Checks of the Replogle essential label input against the pre-registered design of the gate.

Run before the label run and the gate. Reads obs, var and the first stored values of X with h5py
(never the matrix) and checks:
  - one partition (K562), 1,000 non-targeting controls, the expected targets and cells;
  - the non-targeting elements tested as perturbations (NTCelem_*, "null arms"): their number, one
    guide and one element per arm, disjoint from each other and from the control elements;
  - the exact counts of the pre-registered element split and of the two-element genes (117 with
    >= 76 cells, 118 in all);
  - targeting elements and guides 1:1, unique gene symbols as var_names, a log-normalised X;
  - the exclusion list (--excl-tsv, read with pertscan's reader): one partition, no arm or control,
    only targets of the file and var_names, no row listing the perturbation's own gene;
  - with --redrawn-genes-tsv: the exclusion list on the model input's labels equals the list of
    redrawn genes, as sets of (perturbation, gene);
  - with --model-input: the model input has the same var, pairs with >= 76 cells, cell counts and
    1,000 controls, and train_split 'train' everywhere.
The expected values are arguments; the defaults are the pre-registered values. Exits non-zero
when a check fails; the last line is '[preflight] PREFLIGHT OK' when every check passed.

Example:
  python -m labels.replogle_essential_gate.check_inputs \\
      --h5ad replogle_essential_label_input.h5ad \\
      --model-input replogle_essential_model_input.h5ad \\
      --excl-tsv labels/tables/replogle_essential/replogle_essential_excluded_genes.tsv
"""
import argparse
import sys

import h5py
import numpy as np

CT, CTRL = "K562", "control"
NULLP, NULLT = "NTCelem_", "null_arm"
NEED = ["cell_type", "perturbation", "guide_type", "guide_id", "gene_transcript", "gem_group"]


def dec(a):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in a], dtype=object)


def col(g):
    if isinstance(g, h5py.Group):                     # categorical: codes into categories
        cats, codes = dec(g["categories"][:]), g["codes"][:]
        out = (cats[np.clip(codes, 0, None)] if len(cats)
               else np.full(len(codes), "nan", dtype=object))
        out[codes < 0] = "nan"                        # code -1 is a missing value
        return out
    return dec(g[:])


def read_list(path):
    """-> (rows, {(partition or None, perturbation, gene)}, source counts) with pertscan's own
    reader (header-only: 0, set())"""
    import pandas as pd
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False)
    if not {"perturbation", "gene"} <= set(raw.columns):
        sys.exit(f"FATAL: {path} has no perturbation / gene columns ({list(raw.columns)})")
    src = raw["source"].value_counts().to_dict() if "source" in raw.columns else {}
    if len(raw) == 0:
        return 0, set(), src
    from pertscan.exclusions import read_exclude_genes_tsv
    ex = read_exclude_genes_tsv(path)                 # the parser the run itself uses
    return len(raw), {(part, q, g) for (part, q), gs in ex.items() for g in gs}, src


def run(a):
    h5, strata = a.h5ad, a.strata
    excl, excl76, fz76 = a.excl_tsv, a.redrawn_genes_tsv, a.model_input
    exp_t, exp_tc = a.expect_targets, a.expect_target_cells
    exp_t76, exp_tc76 = a.expect_targets76, a.expect_target_cells76
    exp_two, exp_two_all = a.expect_twoelem_genes, a.expect_twoelem_all
    arm_lo, arm_hi = (int(x) for x in a.expect_arms_range.split("-"))
    xn, xa40, xn76, xa76 = a.expect_n, a.expect_arms40, a.expect_n76, a.expect_arms76
    min_tfrac = a.min_target_frac

    with h5py.File(h5, "r") as f:
        miss_cols = [c for c in NEED if c not in f["obs"]]
        if miss_cols:
            sys.exit(f"FATAL: obs lacks {miss_cols} (needed: {NEED})")
        o = {c: col(f["obs"][c]) for c in NEED}
        lev = col(f["obs"][strata]) if strata and strata in f["obs"] else None
        vn = col(f["var"][f["var"].attrs["_index"]])
        if isinstance(f["X"], h5py.Dataset):          # dense X: the first rows
            r = max(1, min(f["X"].shape[0], 10 ** 6 // max(1, f["X"].shape[1])))
            head = np.asarray(f["X"][:r], dtype=np.float64).ravel()
        else:
            xd = f["X"]["data"]
            head = np.asarray(xd[: min(10 ** 6, xd.shape[0])], dtype=np.float64)
    ct, pert, gtype, gid, gtr = (o[c] for c in ("cell_type", "perturbation", "guide_type",
                                                "guide_id", "gene_transcript"))
    G, N = len(vn), len(pert)
    u, c = np.unique(pert, return_counts=True)
    cnt = dict(zip(u.tolist(), c.tolist()))
    n_ctrl = cnt.pop(CTRL, 0)
    arms = {k: v for k, v in cnt.items() if k.startswith(NULLP)}
    targets = sorted(k for k in cnt if not k.startswith(NULLP))
    is_c, is_a = pert == CTRL, np.array([p.startswith(NULLP) for p in pert])
    is_t = ~is_c & ~is_a
    arm_gid = {a_: set(gid[pert == a_]) for a_ in arms}
    arm_gtr = {a_: set(gtr[pert == a_]) for a_ in arms}
    ctrl_gid = set(gid[is_c])
    flat = [g for s in arm_gid.values() for g in s]
    vset = set(vn)
    n_tm = sum(t in vset for t in targets)
    n_ensg = sum(str(v).startswith("ENSG") for v in vn)
    xmax = float(head.max()) if len(head) else float("nan")
    # genes with >= 76 cells and >= 2 library elements (the element-level replication set)
    # + element <-> guide 1:1
    tc = {t: n for t, n in cnt.items() if not t.startswith(NULLP)}
    el = {}
    for p_, e_ in zip(pert[is_t], gtr[is_t]):
        el.setdefault(p_, set()).add(e_)
    two = sorted(t for t, s in el.items() if len(s) >= 2 and tc[t] >= 76)    # benchmark scope: 117
    two_all = sorted(t for t, s in el.items() if len(s) >= 2)                # any cell count: 118
    pairs_tg = set(zip(gtr[is_t], gid[is_t]))
    one_to_one = len(pairs_tg) == len({a_ for a_, _ in pairs_tg}) == len({b for _, b in pairs_tg})
    checks = [
        (f"one partition {CT}", set(ct) == {CT}),
        (f"controls == 1,000 ({n_ctrl:,}), all guide_type non-targeting",
         n_ctrl == 1000 and set(gtype[is_c]) == {"non-targeting"}),
        (f"targets == {exp_t:,} ({len(targets):,}) with {exp_tc:,} cells ({int(is_t.sum()):,}), "
         f"all guide_type targeting",
         len(targets) == exp_t and int(is_t.sum()) == exp_tc and set(gtype[is_t]) == {"targeting"}),
        (f"null arms {NULLP}*: {len(arms)} within {arm_lo}-{arm_hi}, every cell guide_type {NULLT}",
         arm_lo <= len(arms) <= arm_hi and (not is_a.any() or set(gtype[is_a]) == {NULLT})),
        ("null arms are PER ELEMENT: one guide_id and one gene_transcript per arm, a non-targeting "
         "element",
         all(len(s) == 1 for s in arm_gid.values()) and all(len(s) == 1 for s in arm_gtr.values())
         and all("non-targeting" in next(iter(s)) for s in arm_gtr.values())),
        (f"null-arm elements disjoint from each other and from the {len(ctrl_gid)} control "
         f"elements",
         len(flat) == len(set(flat)) and not (set(flat) & ctrl_gid)),
        (f"control elements + arm elements ({len(ctrl_gid)} + {len(flat)}) <= the "
         f"{a.expect_ntc_elements} core NTC elements",
         len(ctrl_gid) + len(flat) <= a.expect_ntc_elements),
        (f"N == targets + controls + arms ({N:,})",
         N == int(is_t.sum()) + n_ctrl + int(is_a.sum())),
        (f"N == {xn if xn is not None else 'n/a'} (the pre-registered element split)",
         xn is None or N == xn),
        (f"null arms with >= 40 cells == {xa40 if xa40 is not None else 'n/a'} "
         f"({sum(v >= 40 for v in arms.values())}; the gate's n)",
         xa40 is None or sum(v >= 40 for v in arms.values()) == xa40),
        (f"two-element genes, benchmark scope (>= 76 cells, >= 2 gene_transcript) == {exp_two} "
         f"({len(two)})", len(two) == exp_two),
        (f"two-element genes, any cell count == "
         f"{exp_two_all if exp_two_all is not None else 'n/a'} ({len(two_all)})",
         exp_two_all is None or len(two_all) == exp_two_all),
        ("targeting gene_transcript <-> guide_id is 1:1", one_to_one),
        (f"var_names unique gene symbols (<= 1% start with ENSG; found {n_ensg:,} of {G:,})",
         len(vset) == G and n_ensg <= 0.01 * G),
        (f"X is log-normalised (first {len(head):,} stored values: max {xmax:.2f} < 15, "
         f"non-integers present)",
         len(head) > 0 and xmax < 15 and bool(np.any(head != np.round(head)))),
        (f"target labels that are var_names: {n_tm:,}/{len(targets):,} >= {min_tfrac:.0%}",
         len(targets) > 0 and n_tm >= min_tfrac * len(targets))]
    if strata:
        checks.append((f"strata '{strata}': present, >1 level, none missing",
                       lev is not None and len(set(lev)) > 1
                       and not ({"nan", "None", ""} & set(lev))))
    gg = o["gem_group"]
    checks.append(("gem_group: >1 level, none missing",
                   len(set(gg)) > 1 and not ({"nan", "None", ""} & set(gg))))
    if excl:
        excl_rows, trip, src = read_list(excl)
        if excl_rows == 0:
            print(f"[preflight] exclusion list {excl}: header only (0 rows) -> pertscan runs "
                  f"without --exclude-genes-tsv")
        else:
            lp = {q for _, q, _ in trip}
            parts = {p for p, _, _ in trip}
            present = lp & set(targets)
            genes = {g for _, _, g in trip}
            n_gv = len(genes & vset)
            n_own = sum(1 for _, q, g in trip if g == q)
            rng_x = [int(x) for x in a.excl_perts_range.split("-")]
            print(f"[preflight] exclusion list {excl}: {excl_rows:,} rows, {len(lp):,} "
                  f"perturbations, {len(trip):,} distinct (perturbation, gene) pairs, "
                  f"{len(genes):,} distinct genes; sources {src or 'no source column'}; "
                  f"{n_own} list the perturbation's own gene")
            checks += [(f"exclusion list: no partition other than {CT} "
                        f"({sorted(map(str, parts))})", parts <= {None, CT}),
                       ("exclusion list: no null arm or control listed",
                        not any(q.startswith(NULLP) or q == CTRL for q in lp)),
                       (f"exclusion list: every listed perturbation is a target of this file "
                        f"({len(present):,}/{len(lp):,})", present == lp),
                       (f"exclusion list: {len(lp):,} listed perturbations within "
                        f"{rng_x[0]}-{rng_x[1]}", rng_x[0] <= len(lp) <= rng_x[1]),
                       (f"exclusion list: every listed gene is a var_name "
                        f"({n_gv:,}/{len(genes):,})", n_gv == len(genes)),
                       (f"exclusion list: no row lists the perturbation's own gene ({n_own})",
                        n_own == 0)]
            if excl76:
                # labels and training exclude / redraw the same genes: the exclusion list on the
                # benchmark labels == the training list. Benchmark labels = those of the model
                # input (--model-input) or, equivalently, the labels with >= 76 cells.
                if fz76:
                    with h5py.File(fz76, "r") as f:
                        lab76 = set(col(f["obs"]["perturbation"]).tolist()) - {CTRL}
                else:
                    lab76 = {k for k, v in cnt.items() if v >= 76}
                r76, trip76, src76 = read_list(excl76)
                sup76 = {x for x in trip if x[1] in lab76}
                only40 = {x for x in trip if x[1] not in lab76}
                print(f"[preflight] training list {excl76}: {r76:,} rows, sources "
                      f"{src76 or 'no source column'}; exclusion-list rows on the {len(lab76):,} "
                      f"benchmark labels {len(sup76):,}, on 40-75-cell labels only "
                      f"{len(only40):,} ({sorted({q for _, q, _ in only40})[:8]})")
                if sup76 != trip76:
                    print(f"[preflight] exclusion-list-only on benchmark labels: "
                          f"{sorted(sup76 - trip76)[:8]}; training-list-only: "
                          f"{sorted(trip76 - sup76)[:8]}")
                checks.append((f"exclusion list restricted to the benchmark labels == the training "
                               f"list as sets of (perturbation, gene) ({len(sup76):,} vs "
                               f"{len(trip76):,})", sup76 == trip76))
    if fz76:
        with h5py.File(fz76, "r") as f:
            fo = {c: col(f["obs"][c]) for c in ("cell_type", "perturbation")}
            fidx = col(f["obs"][f["obs"].attrs["_index"]])
            fsplit = col(f["obs"]["train_split"]) if "train_split" in f["obs"] else None
            fvn = col(f["var"][f["var"].attrs["_index"]])
        with h5py.File(h5, "r") as f:
            cidx = col(f["obs"][f["obs"].attrs["_index"]])
        fu, fc = np.unique(fo["perturbation"], return_counts=True)
        fcnt = dict(zip(fu.tolist(), fc.tolist()))
        want = {k: v for k, v in cnt.items() if v >= 76}
        f_ctrl = fcnt.pop(CTRL, 0)
        ft = {k: v for k, v in fcnt.items() if not k.startswith(NULLP)}
        fa = {k: v for k, v in fcnt.items() if k.startswith(NULLP)}
        checks += [("benchmark object: one partition, var identical to the label input",
                    set(fo["cell_type"]) == {CT} and list(fvn) == list(vn)),
                   ("benchmark object: non-control pairs == the label input's pairs with >= 76 "
                    "cells (same cell counts)", fcnt == want),
                   ("benchmark object: the same 1,000 control cells (obs names)",
                    f_ctrl == 1000 and set(fidx[fo["perturbation"] == CTRL]) == set(cidx[is_c])),
                   (f"benchmark object: targets == {exp_t76:,} ({len(ft):,}) with "
                    f"{exp_tc76:,} cells ({sum(ft.values()):,}); {len(fa)} null arms",
                    len(ft) == exp_t76 and sum(ft.values()) == exp_tc76),
                   (f"benchmark object: N == {xn76 if xn76 is not None else 'n/a'} "
                    f"({len(fidx):,}), null arms == {xa76 if xa76 is not None else 'n/a'} "
                    f"({len(fa)})",
                    (xn76 is None or len(fidx) == xn76) and (xa76 is None or len(fa) == xa76)),
                   ("benchmark object: train_split 'train' everywhere",
                    fsplit is None or set(fsplit) == {"train"})]
    for name, ok in checks:
        print(f"[preflight] {'ok  ' if ok else 'FAIL'} {name}")
    asz = sorted(arms.values())
    print(f"[preflight] N {N:,}  G {G:,}  pairs {len(cnt):,} (targets {len(targets):,} + arms "
          f"{len(arms)})  controls {n_ctrl:,}  arm cells min/median/max "
          f"{asz[0] if asz else 0}/{int(np.median(asz)) if asz else 0}/{asz[-1] if asz else 0}  "
          f"arms >= 40 cells {sum(x >= 40 for x in asz)}  two-element genes {len(two)} "
          f"(any size {len(two_all)})")
    if not all(ok for _, ok in checks):
        sys.exit("FATAL: input does not match the Replogle essential design / content checks")
    print("[preflight] PREFLIGHT OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--h5ad", required=True, help="the label input")
    ap.add_argument("--model-input", default=None, help="the benchmark data object (optional)")
    ap.add_argument("--excl-tsv", default=None, help="pertscan's exclusion list (optional)")
    ap.add_argument("--redrawn-genes-tsv", default=None,
                    help="the genes the training data redraws, per perturbation (optional)")
    ap.add_argument("--strata", default=None, help="obs column of a stratified run (optional)")
    ap.add_argument("--expect-targets", type=int, default=2057)
    ap.add_argument("--expect-target-cells", type=int, default=299694)
    ap.add_argument("--expect-targets76", type=int, default=1570)
    ap.add_argument("--expect-target-cells76", type=int, default=275881)
    ap.add_argument("--expect-ntc-elements", type=int, default=97)
    ap.add_argument("--expect-arms-range", default="48-48")
    ap.add_argument("--expect-n", type=int, default=305858)
    ap.add_argument("--expect-arms40", type=int, default=46)
    ap.add_argument("--expect-n76", type=int, default=281303)
    ap.add_argument("--expect-arms76", type=int, default=35)
    ap.add_argument("--expect-twoelem-genes", type=int, default=117)
    ap.add_argument("--expect-twoelem-all", type=int, default=118)
    ap.add_argument("--min-target-frac", type=float, default=0.8)
    ap.add_argument("--excl-perts-range", default="0-2057")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
