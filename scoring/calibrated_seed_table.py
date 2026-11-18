"""Per-seed AUPRC of the permutation-calibrated z, pooled over cell types; mean and s.d. over seeds.

Reads the per_pert_z.csv tables of scoring/benchmark_permutation_null.py (--run STAT=PATH; runs
of one statistic are joined per latent and must agree on shared pairs) and scores the z of each
latent pooled over the cell types: rows not in_eval or with a NaN z are dropped, a z of +/-inf is
an error, and AUPRC is sklearn's average_precision_score. Seeds come from the latent name
(--seed-regex). Writes <out>_perseed.csv and <out>_summary.csv (mean, sd and n_seeds per base,
statistic and tier; printed as markdown); --overwrite replaces existing files.

Labels: the ``is_tp`` column by default, --tp-perts A,B (positive = perturbation in the set) or
--labels F (positive = <qval-col> < --cut); --tiers F adds one row per tier (its positives against
all negatives). Pair tables are CSV or TSV keyed by ``pair_key`` ("<cell type>|<perturbation>"),
``cell_type,perturbation`` or ``ct,pert``.

Consistency checks (off by default; all failures are raised together before anything is written):
--reference F (scored on exactly F's pairs and labels), --expect-npos N, --strict-cells (equal
cell counts per pair across latents and statistics), --reference-cells F, --distinct-seeds (the
same seeds in every statistic, and no two seeds of a base with the same z or T_obs within
--seed-tol), --expect-seeds N and --strict (= --strict-cells --distinct-seeds; needs --reference).

Example (from the repository root; the five-seed Shi table; NAME = an anchor row's name):
  python -m scoring.calibrated_seed_table \\
      --run l2=scores/shi_benchmark_seed42_cal_l2 --run l2=scores/shi_benchmark_seed1_cal_l2 ... \\
      --run energy=... --run silhouette=... \\
      --tiers labels/tables/shi/tiers.csv --tier-order WEAK,MID,STRONG \\
      --reference labels/tables/shi/tiers.csv --expect-npos 372 --strict --expect-seeds 5 \\
      --drop-method NAME --out tables/shi_ednd
"""
import argparse
import itertools
import os
import re

import numpy as np
import pandas as pd

DEFAULT_SEED_RE = r"^(?P<base>.+)_seed(?P<seed>\d+)$"
KEY = ["method", "cell_type", "perturbation"]


def resolve_per_pert(path):
    """A per_pert_z.csv itself, a scorer output folder, or its metrics/ folder."""
    if os.path.isfile(path):
        return path
    for cand in (os.path.join(path, "metrics", "per_pert_z.csv"), os.path.join(path,
                                                                               "per_pert_z.csv")):
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"no per_pert_z.csv at or under {path}")


def _read_table(path):
    with open(path) as fh:
        first = fh.readline()
    return pd.read_csv(path, sep="\t" if "\t" in first else ",")


def _pair_key(df, what):
    if {"cell_type", "perturbation"} <= set(df.columns):
        return df["cell_type"].astype(str) + "|" + df["perturbation"].astype(str)
    if {"ct", "pert"} <= set(df.columns):
        return df["ct"].astype(str) + "|" + df["pert"].astype(str)
    if "pair_key" in df.columns:
        return df["pair_key"].astype(str)
    raise ValueError(f"{what}: needs pair_key, cell_type+perturbation or ct+pert columns "
                     f"(has {list(df.columns)})")


def _as_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


def _in_eval(d):
    return d[_as_bool(d["in_eval"])] if "in_eval" in d.columns else d


def load_stat(paths):
    """Union the per_pert_z.csv files of ONE statistic per method: a later file with a method
    already seen must agree on the pairs both contain; its pairs the earlier files lack are
    added."""
    kept, seen = [], {}
    for p in paths:
        d = pd.read_csv(resolve_per_pert(p))
        missing = {"method", "cell_type", "perturbation", "z"} - set(d.columns)
        if missing:
            raise ValueError(f"{p}: missing columns {sorted(missing)}")
        if d.duplicated(KEY).any():
            raise ValueError(f"{p}: duplicate (method, cell_type, perturbation) rows")
        for m, g in d.groupby("method", sort=False):
            g = g.set_index(["cell_type", "perturbation"])
            if m in seen:
                ref = seen[m]
                both = ref.index.intersection(g.index)
                if not np.allclose(ref.loc[both, "z"].to_numpy(float), g.loc[both,
                                                                             "z"].to_numpy(float),
                                   equal_nan=True):
                    raise ValueError(f"method {m!r}: z disagrees between runs of the same "
                                     f"statistic ({p})")
                extra = g.index.difference(ref.index)
                if not len(extra):
                    continue
                print(f"[info] {m}: {len(extra)} pairs from {p} added to the {len(ref)} already "
                      f"loaded "
                      f"({len(both)} shared, agree)")
                g = g.loc[extra]
                seen[m] = pd.concat([ref, g])
            else:
                seen[m] = g
            kept.append(g.reset_index())
    return pd.concat(kept, ignore_index=True)


def anchor_check(new, anchor_path, tol=1e-9, allow_partial=False):
    """Max |z_new - z_old| over the shared (method, pair) keys. Raises if > tol, if nothing is
    shared, or (unless allow_partial) if any anchor key is absent from the new run."""
    old = pd.read_csv(resolve_per_pert(anchor_path))[KEY + ["z"]]
    j = new[KEY + ["z"]].merge(old, on=KEY, suffixes=("_new", "_old"))
    if j.empty:
        raise AssertionError(f"[anchor] no (method, pair) in common with {anchor_path}")
    a, b = j["z_new"].to_numpy(float), j["z_old"].to_numpy(float)
    diff = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
    diff = np.where(np.isnan(diff), np.inf, diff)          # NaN on one side only = mismatch
    mx = float(diff.max())
    absent = old[KEY].merge(new[KEY], on=KEY, how="left", indicator=True)
    absent = absent[absent["_merge"] == "left_only"]
    print(f"[anchor] compared {len(j)} of {len(old)} anchor z values ({j['method'].nunique()} "
          f"methods) "
          f"with {anchor_path}: max |diff| = {mx:.1e}; {len(absent)} anchor keys absent from the "
          f"new run")
    if len(absent):
        print("[anchor] absent per method: " + ", ".join(
            f"{m} ({n})" for m, n in absent["method"].value_counts(sort=False).items()))
    if mx > tol:
        worst = j.iloc[int(np.argmax(diff))]
        raise AssertionError(f"[anchor] max |diff| {mx:.3g} > {tol:g} (worst: {worst['method']} "
                             f"{worst['cell_type']}|{worst['perturbation']})")
    if len(absent) and not allow_partial:
        raise AssertionError(f"[anchor] {len(absent)} anchor (method, pair) keys are absent from "
                             f"the new "
                             f"run (pass --anchor-allow-partial to accept a partial check)")
    return mx


def label_rows(d, tp_perts=None, labels=None, cut=0.05, qval_col="qval_l2_sam", what=""):
    """in_eval filter, NaN z dropped, the 0/1 label column ``y`` from the chosen source; +/-inf z in
    a scored row is an error (``what`` names the statistic in the messages)."""
    d = _in_eval(d)
    nan = np.isnan(d["z"].to_numpy(float))
    if nan.any():
        print(f"[info] {what}: {int(nan.sum())} evaluated rows with NaN z dropped "
              f"({d.loc[nan, 'method'].nunique()} methods)")
    d = d[~nan].copy()
    if tp_perts is not None:
        d["y"] = d["perturbation"].astype(str).isin(tp_perts).astype(int)
    elif labels is not None:
        lab = pd.DataFrame({"_pk": _pair_key(labels, "--labels"),
                            "y": (labels[qval_col].to_numpy(float) < cut).astype(int)})
        if lab["_pk"].duplicated().any():
            raise ValueError("--labels: duplicate pairs")
        d["_pk"] = d["cell_type"].astype(str) + "|" + d["perturbation"].astype(str)
        n0 = len(d)
        d = d.merge(lab, on="_pk", how="inner").drop(columns="_pk")
        if len(d) < n0:
            print(f"[warn] --labels: {n0 - len(d)} scored rows have no label and are dropped")
    else:
        if "is_tp" not in d.columns:
            raise ValueError("no is_tp column; pass --tp-perts or --labels")
        d["y"] = _as_bool(d["is_tp"]).astype(int)
    inf = np.isinf(d["z"].to_numpy(float))
    if inf.any():
        per = d.loc[inf, "method"].value_counts(sort=False)
        raise ValueError(f"{what}: z = +/-inf in {int(inf.sum())} scored rows ("
                         + ", ".join(f"{m}: {n}" for m, n in per.items())
                         + "); fix the run (zero-variance null?) rather than drop the most "
                           "separated arms")
    return d


def _auprc(y, s):
    from sklearn.metrics import average_precision_score
    y = np.asarray(y, dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(average_precision_score(y, np.asarray(s, dtype=float)))


def _base_seed(m, rx):
    mm = rx.match(str(m))
    return (mm.group("base"), mm.group("seed")) if mm else (str(m), "NA")


def _pk(d):
    return d["cell_type"].astype(str) + "|" + d["perturbation"].astype(str)


def _head(lines, n):
    return lines[:n] + ([f"  ... and {len(lines) - n} more"] if len(lines) > n else [])


def _gap(v1, v2):
    """max|v1 - v2| / (1 + max|v1|) over the entries finite in both; inf when the non-finite entries
    differ (then one vector is not a copy of the other) or nothing is finite."""
    f1, f2 = np.isfinite(v1), np.isfinite(v2)
    if not f1.any() or not np.array_equal(f1, f2) or not np.array_equal(v1[~f1], v2[~f2],
                                                                        equal_nan=True):
        return np.inf
    return float(np.abs(v1[f1] - v2[f1]).max() / (1.0 + np.abs(v1[f1]).max()))


def _n(v):
    return "NaN" if pd.isna(v) else int(v)


def run_guards(labelled, rx, evaluated=None, from_labels=False, reference=None, ref_label="auto",
               qval_col="qval_l2_sam", cut=0.05, expect_npos=None, strict_cells=False,
               reference_cells=None, distinct_seeds=False, seed_tol=1e-6, expect_seeds=None):
    """The consistency checks (module docstring) on the scored frames {stat: labelled rows}.
    evaluated: {stat: the in_eval rows before labelling}, so that pairs dropped for NaN z or a
    missing --labels row still count against --reference; from_labels: --labels is the label
    source (for ref_label 'auto'). Every failure is collected and raised as one ValueError;
    otherwise prints and returns the 'GUARDS PASSED: ...' line."""
    fails, done = [], []
    groups = []                       # (stat, method, scored rows, in_eval keys as read)
    for s, d in labelled.items():
        by = dict(list(d.groupby("method", sort=False)))
        ev = {} if evaluated is None else {
            m: set(_pk(g)) for m, g in evaluated[s].groupby("method", sort=False)}
        # a method with nothing scored is still a group
        groups += [(s, m, by.get(m, d.iloc[:0]), ev.get(m, set()))
                   for m in list(by) + [m for m in ev if m not in by]]
    if reference is not None or expect_npos is not None:
        ref_keys = ref_y = ysrc = None
        if reference is not None:
            rk = _pair_key(reference, "--reference")
            if rk.duplicated().any():
                raise ValueError("--reference: duplicate pairs")
            ref_keys = set(rk)
            src, has_q = ref_label, qval_col in reference.columns
            if src == "auto":
                src = ("qval" if has_q and from_labels else "ed" if "ed" in reference.columns
                       else "qval" if has_q else "none")
            if src == "ed":
                if "ed" not in reference.columns:
                    raise ValueError("--reference-label ed: the reference has no 'ed' column")
                ref_y, ysrc = pd.Series(_as_bool(reference["ed"]).astype(int).to_numpy(),
                                        index=rk), "ed"
            elif src == "qval":
                if not has_q:
                    raise ValueError(f"--reference-label qval: the reference has no {qval_col!r} "
                                     f"column")
                ref_y = pd.Series((reference[qval_col].to_numpy(float) < cut).astype(int), index=rk)
                ysrc = f"{qval_col} < {cut}"
            elif src != "none":
                raise ValueError(f"--reference-label must be auto, ed, qval or none (got "
                                 f"{ref_label!r})")
        bad = []
        for s, m, g, ev in groups:
            msg, keys = [], _pk(g)
            scored = set(keys)
            if ref_keys is not None:
                miss, extra, unsc = (len(ref_keys - scored), len((scored | ev) - ref_keys),
                                     len(ev - scored))
                if miss or extra:
                    msg.append(f"missing {miss}, extra {extra} vs the {len(ref_keys)} reference "
                               f"pairs"
                               + (f" ({unsc} in_eval pairs unscored: NaN z or no --labels row)"
                                  if unsc else ""))
                if ref_y is not None:
                    inref = keys.isin(ref_keys).to_numpy()
                    n_lab = int((g["y"].to_numpy()[inref]
                                 != ref_y.loc[keys[inref].to_numpy()].to_numpy()).sum())
                    if n_lab:
                        msg.append(f"{n_lab} scored labels differ from the reference {ysrc}")
            if expect_npos is not None and int(g["y"].sum()) != expect_npos:
                msg.append(f"{int(g['y'].sum())} positives, expected {expect_npos}")
            if msg:
                bad.append(f"  {s}/{m}: " + "; ".join(msg))
        if bad:
            fails += ([f"[pairs] {len(bad)} of {len(groups)} (method, statistic) groups fail:"]
                      + _head(bad, 20))
        if ref_keys is not None:
            done.append(f"{len(groups)} groups scored on exactly the {len(ref_keys)} reference "
                        f"pairs, "
                        + (f"labels == reference {ysrc} ({int(ref_y.sum())} pos)"
                           if ref_y is not None
                           else "labels not compared (--reference-label none, or no 'ed' / "
                                f"{qval_col} column)"))
        if expect_npos is not None:
            done.append(f"n_pos == {expect_npos} in every group")
    if strict_cells or reference_cells:
        cols = ["n_pert_cells", "n_ctrl_cells"]
        lack = [s for s, d in labelled.items() if not set(cols) <= set(d.columns)]
        if lack:
            raise ValueError(f"--strict-cells: statistic(s) {lack} have no {cols} columns")
        a = pd.concat([d[["method", "cell_type", "perturbation"] + cols].assign(stat=s)
                       for s, d in labelled.items()], ignore_index=True)
        a["_pk"] = _pk(a)
        nanc = a[cols].isna().any(axis=1)
        if nanc.any():
            fails.append(f"[cells] {int(nanc.sum())} scored rows ({a.loc[nanc, '_pk'].nunique()} "
                         f"pairs) have a NaN "
                         f"n_pert_cells/n_ctrl_cells (first: "
                         + ", ".join(a.loc[nanc, "_pk"].unique()[:5]) + ")")
        nun = a.groupby("_pk", sort=False)[cols].nunique(dropna=False)
        bad = list(nun.index[(nun > 1).any(axis=1)])
        if bad:
            fails.append(f"[cells] {len(bad)} of {len(nun)} pairs have different "
                         f"n_pert_cells/n_ctrl_cells "
                         f"across groups (first {min(len(bad), 5)}):")
        for pk in bad[:5]:
            fails.append(f"  {pk}: " + "; ".join(
                f"(pert {_n(n_p)}, ctrl {_n(n_c)}) in {len(h)} groups, e.g. "
                f"{h['stat'].iloc[0]}/{h['method'].iloc[0]}"
                for (n_p, n_c), h in a[a["_pk"] == pk].groupby(cols, sort=False, dropna=False)))
        ours = a.groupby("_pk", sort=False)[cols].first()
        msg = (f"cell counts identical across groups for {len(nun)} pairs "
               f"(sum n_pert_cells {int(ours[cols[0]].sum())})")
        if reference_cells:
            r = _read_table(resolve_per_pert(reference_cells))
            if not set(cols) <= set(r.columns):
                raise ValueError(f"--reference-cells {reference_cells}: needs columns {cols}")
            r = _in_eval(r)
            r = r.assign(_pk=_pair_key(r, "--reference-cells"))
            if (r.groupby("_pk")[cols].nunique(dropna=False) > 1).to_numpy().any():
                raise ValueError(f"--reference-cells {reference_cells}: cell counts differ within "
                                 f"the file itself")
            j = a.join(r.groupby("_pk")[cols].first(), on="_pk",
                       rsuffix="_ref")   # every group's row
            absent = j["n_pert_cells_ref"].isna()
            diff = ~absent & ((j[cols[0]] != j[cols[0] + "_ref"]) | (j[cols[1]] != j[cols[1]
                                                                                     + "_ref"]))
            if absent.any() or diff.any():
                fails.append(f"[cells] vs --reference-cells: {j.loc[absent, '_pk'].nunique()} "
                             f"scored pairs "
                             f"absent from it, {j.loc[diff, '_pk'].nunique()} with other counts "
                             f"(first: "
                             + ", ".join(j.loc[absent | diff, "_pk"].unique()[:5]) + ")")
            msg += ", pinned to --reference-cells"
        done.append(msg)
    if distinct_seeds or expect_seeds is not None:
        tree = {}                                 # stat -> base -> [(method, seed, rows)]
        for s, m, g, _ in groups:
            base, seed = _base_seed(m, rx)
            tree.setdefault(s, {}).setdefault(base, []).append((m, seed, g))
        if expect_seeds is not None:
            bad = [f"  {s}/{b}: {len(ms)} seeds ({';'.join(sd for _, sd, _ in ms)}), expected "
                   f"{expect_seeds}"
                   for s, bs in tree.items() for b, ms in bs.items() if len(ms) != expect_seeds]
            if bad:
                fails += [f"[seeds] {len(bad)} (base, statistic) with a seed count other than "
                          f"{expect_seeds}:"] \
                    + _head(bad, 20)
            done.append(f"{expect_seeds} seeds per base in every statistic")
    if distinct_seeds:
        all_bases = list(dict.fromkeys(b for bs in tree.values() for b in bs))
        bad = []
        for b in all_bases:
            per = {s: frozenset(sd for _, sd, _ in tree[s].get(b, [])) for s in tree}
            if len(set(per.values())) > 1:
                bad.append(f"  {b}: " + "; ".join(f"{s} {{{','.join(sorted(v)) or '-'}}}"
                                                  for s, v in per.items()))
        if bad:
            fails += ([f"[seeds] {len(bad)} bases have different seed sets across statistics:"]
                      + _head(bad, 20))
        bases, n_cmp, bad, closest = set(), 0, [], (np.inf, "")
        for s, bs in tree.items():
            for base, ms in bs.items():
                if len(ms) < 2:
                    continue
                bases.add(base)
                for (m1, _, g1), (m2, _, g2) in itertools.combinations(ms, 2):
                    g1, g2 = (g1.set_index(["cell_type", "perturbation"]),
                              g2.set_index(["cell_type", "perturbation"]))
                    both = g1.index.intersection(g2.index)
                    if not len(both):
                        continue
                    n_cmp += 1
                    same, gaps = [], []
                    for c in ("z", "T_obs"):
                        if c not in g1.columns or c not in g2.columns:
                            continue
                        v1, v2 = g1.loc[both, c].to_numpy(float), g2.loc[both, c].to_numpy(float)
                        # a constant / all-NaN column (e.g. an unfilled T_obs) carries no identity
                        if len(np.unique(v1[np.isfinite(v1)])) < 2:
                            continue
                        gap = _gap(v1, v2)
                        if c == "z" and gap < closest[0]:
                            closest = (gap, f"{s}: {m1} vs {m2}")
                        if gap <= seed_tol:
                            same.append(c)
                            gaps.append(gap)
                    if same:
                        word = ("identical" if max(gaps) == 0
                                else f"near-identical (gap {max(gaps):.1e})")
                        bad.append(f"  {s}: {m1} and {m2} have {word} {'/'.join(same)} over "
                                   f"{len(both)} pairs")
        if bad:
            fails += [f"[seeds] {len(bad)} seed pairs are identical within --seed-tol {seed_tol:g} "
                      f"(ignored seed override or re-used latent):"] + _head(bad, 20)
        if bases:
            done.append(f"{n_cmp} seed pairs distinct in {len(bases)} bases (seed-tol "
                        f"{seed_tol:g}; closest z "
                        f"gap {closest[0]:.1e}, {closest[1]})")
        else:
            done.append("distinct-seeds vacuous (no base has >= 2 seeds)")
        if len(tree) > 1:
            done.append(f"seed sets equal across {len(tree)} statistics")
    if fails:
        raise ValueError("GUARDS FAILED\n" + "\n".join(fails))
    line = "GUARDS PASSED: " + "; ".join(done)
    print(line)
    return line


def per_seed_table(stats, seed_re=DEFAULT_SEED_RE, tp_perts=None, labels=None, cut=0.05,
                   qval_col="qval_l2_sam", tiers=None, tier_order=None, guards=None):
    """stats: {stat: raw per-pert frame}. Returns the long per-(method, stat, tier) AUPRC table.
    guards: keyword arguments of run_guards, run on the scored rows (and the in_eval rows as read,
    so a pair --labels drops is still seen) before any AUPRC is computed."""
    rx = re.compile(seed_re)
    if not {"base", "seed"} <= set(rx.groupindex):
        raise ValueError("--seed-regex needs named groups 'base' and 'seed'")
    tier_map, seen = None, []
    if tiers is not None:
        tiers = tiers.dropna(subset=["tier"])                 # an empty tier = untiered, not "nan"
        tier_map = pd.Series(tiers["tier"].astype(str).to_numpy(), index=_pair_key(tiers,
                                                                                   "--tiers"))
        if tier_map.index.duplicated().any():
            raise ValueError("--tiers: duplicate pairs")
    labelled = {}
    for stat, raw in stats.items():
        d = label_rows(raw, tp_perts, labels, cut, qval_col, what=stat)
        if tier_map is not None:
            d["tier"] = (d["cell_type"].astype(str) + "|"
                         + d["perturbation"].astype(str)).map(tier_map)
            untiered = (d["y"] == 1) & d["tier"].isna()
            if untiered.any():
                n_pairs = len(d.loc[untiered, ["cell_type", "perturbation"]].drop_duplicates())
                print(f"[warn] --tiers: {stat}: {int(untiered.sum())} positive rows ({n_pairs} "
                      f"pairs) "
                      f"have no tier; they count in ALL only")
            for t in d.loc[d["y"] == 1, "tier"].dropna().unique():   # tiers that hold positives,
                if t not in seen:                                     # in order of first appearance
                    seen.append(t)
        labelled[stat] = d
    if guards is not None:
        evaluated = {s: _in_eval(raw)[KEY] for s, raw in stats.items()}
        run_guards(labelled, rx, evaluated=evaluated, from_labels=labels is not None, **guards)
    tier_order = list(tier_order or [])
    tier_order = [t for t in tier_order if t in seen] + [t for t in seen if t not in tier_order]
    rows = []
    for stat, d in labelled.items():
        for m, g in d.groupby("method", sort=False):
            base, seed = _base_seed(m, rx)
            parts = [("ALL", g)]
            if tier_map is not None:
                neg = g[g["y"] == 0]
                parts += [(t, pd.concat([g[(g["y"] == 1) & (g["tier"] == t)], neg]))
                          for t in tier_order]
            for t, s in parts:
                rows.append({"method": str(m), "base": base, "seed": seed, "stat": stat, "tier": t,
                             "auprc": _auprc(s["y"], s["z"]), "n_pos": int(s["y"].sum()),
                             "n_neg": int((s["y"] == 0).sum())})
    out = pd.DataFrame(rows)
    out["tier"] = pd.Categorical(out["tier"], categories=["ALL"] + tier_order, ordered=True)
    for base, g in out.groupby("base", sort=False):
        if "NA" in set(g["seed"]) and len(set(g["seed"])) > 1:
            print(f"[warn] base {base!r} mixes an unseeded method with seeded ones; "
                  f"they are pooled")
    return out


def summarize(perseed):
    """mean, sd (ddof=1) and number of finite seeds per (base, stat, tier); input order kept."""
    rows = []
    for (base, stat, tier), g in perseed.groupby(["base", "stat", "tier"], sort=False,
                                                 observed=True):
        v = g["auprc"].to_numpy(float)
        v = v[np.isfinite(v)]
        rows.append({"base": base, "stat": stat, "tier": tier,
                     "mean": float(v.mean()) if len(v) else np.nan,
                     "sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan,
                     "n_seeds": int(len(v)), "seeds": ";".join(g["seed"].astype(str))})
    s = pd.DataFrame(rows)
    s["tier"] = pd.Categorical(s["tier"], categories=perseed["tier"].cat.categories, ordered=True)
    return s.sort_values("tier", kind="stable").reset_index(drop=True)   # ALL, then tier-file order


def markdown(summary, stats):
    """One markdown table per tier: rows = base, columns = statistics, cell = mean ± sd
    (n seeds)."""
    lines = []
    for tier, g in summary.groupby("tier", sort=False, observed=True):
        lines += ["", f"### {tier} — pooled AUPRC of calibrated z, mean ± sd (n seeds)", "",
                  "| method | " + " | ".join(stats) + " |", "|---" * (len(stats) + 1) + "|"]
        for base, gb in g.groupby("base", sort=False):
            cells = []
            for st in stats:
                r = gb[gb["stat"] == st]
                if r.empty or not np.isfinite(r["mean"].iloc[0]):
                    cells.append("–")
                    continue
                r = r.iloc[0]
                sd = f" ± {r['sd']:.3f}" if np.isfinite(r["sd"]) else ""
                cells.append(f"{r['mean']:.3f}{sd} ({r['n_seeds']})")
            lines.append(f"| {base} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="STAT=PATH",
                    help="statistic=per_pert_z.csv or benchmarks_permnull/<task> dir; repeatable")
    lab = ap.add_mutually_exclusive_group()
    lab.add_argument("--tp-perts", help="comma-separated positive perturbations (any cell type)")
    lab.add_argument("--labels", help="CSV/TSV with pair keys and --qval-col; positive = q < --cut")
    ap.add_argument("--cut", type=float, default=0.05)
    ap.add_argument("--qval-col", default="qval_l2_sam")
    ap.add_argument("--tiers", help="CSV/TSV with pair keys and a 'tier' column")
    ap.add_argument("--tier-order", help="comma-separated display order of tiers, e.g. "
                                         "WEAK,MID,STRONG")
    ap.add_argument("--seed-regex", default=DEFAULT_SEED_RE)
    ap.add_argument("--drop-method", action="append", default=[], metavar="NAME",
                    help="leave out this latent (e.g. an anchor row); repeatable")
    ap.add_argument("--anchor", help="old per_pert_z.csv (or its dir) whose z must be reproduced")
    ap.add_argument("--anchor-stat", default="l2")
    ap.add_argument("--anchor-tol", type=float, default=1e-9)
    ap.add_argument("--anchor-allow-partial", action="store_true",
                    help="accept anchor keys that are absent from the new run (still reported)")
    grd = ap.add_argument_group("consistency checks (off by default; see the module docstring)")
    grd.add_argument("--reference", help="pair table: in_eval/scored pairs (and labels, see "
                     "--reference-label) must equal it in every (method, statistic) group")
    grd.add_argument("--reference-label", choices=["auto", "ed", "qval", "none"], default="auto",
                     help="reference label source: auto = --qval-col < --cut under --labels, else "
                          "'ed', "
                          "else --qval-col; none = pair set only")
    grd.add_argument("--expect-npos", type=int, help="every group must have exactly this many "
                                                     "positives")
    grd.add_argument("--strict-cells", action="store_true",
                     help="n_pert_cells/n_ctrl_cells identical per pair across all groups")
    grd.add_argument("--reference-cells", help="per_pert_z.csv (or dir) the cell counts must "
                                               "equal; "
                     "implies --strict-cells")
    grd.add_argument("--distinct-seeds", action="store_true",
                     help="each base has one seed set in every statistic, and no two seeds of a "
                          "base have "
                          "identical (within --seed-tol) z or T_obs vectors")
    grd.add_argument("--seed-tol", type=float, default=1e-6,
                     help="--distinct-seeds: 'identical' = max|v1-v2| <= tol * (1 + max|v1|); 0 = "
                          "bitwise")
    grd.add_argument("--expect-seeds", type=int, help="every base must have exactly this many "
                                                      "seeds in every "
                     "statistic")
    grd.add_argument("--strict", action="store_true",
                     help="= --strict-cells --distinct-seeds; requires --reference")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.strict:
        if not a.reference:
            ap.error("--strict requires --reference")
        a.strict_cells = a.distinct_seeds = True
    guards = None
    if (a.reference or a.expect_npos is not None or a.strict_cells or a.reference_cells
        or a.distinct_seeds
            or a.expect_seeds is not None):
        guards = dict(reference=_read_table(a.reference) if a.reference else None,
                      ref_label=a.reference_label, qval_col=a.qval_col, cut=a.cut,
                      expect_npos=a.expect_npos,
                      strict_cells=a.strict_cells, reference_cells=a.reference_cells,
                      distinct_seeds=a.distinct_seeds, seed_tol=a.seed_tol,
                      expect_seeds=a.expect_seeds)

    runs = {}
    for spec in a.run:
        stat, sep, path = spec.partition("=")
        if not sep or not stat or not path:
            ap.error(f"--run expects STAT=PATH, got {spec!r}")
        runs.setdefault(stat, []).append(path)
    out_perseed, out_summary = f"{a.out}_perseed.csv", f"{a.out}_summary.csv"
    if not a.overwrite:
        for p in (out_perseed, out_summary):
            if os.path.exists(p):
                ap.error(f"{p} exists (pass --overwrite to replace it)")

    stats = {stat: load_stat(paths) for stat, paths in runs.items()}
    if a.drop_method:
        stats = {stat: d[~d["method"].isin(a.drop_method)].reset_index(drop=True)
                 for stat, d in stats.items()}
    if a.anchor:
        if a.anchor_stat not in stats:
            ap.error(f"--anchor needs a --run {a.anchor_stat}=...")
        anchor_check(stats[a.anchor_stat], a.anchor, a.anchor_tol, a.anchor_allow_partial)

    tp_perts = {p.strip() for p in a.tp_perts.split(",") if p.strip()} if a.tp_perts else None
    labels = _read_table(a.labels) if a.labels else None
    tiers = _read_table(a.tiers) if a.tiers else None
    perseed = per_seed_table(stats, a.seed_regex, tp_perts, labels, a.cut, a.qval_col, tiers,
                             a.tier_order.split(",") if a.tier_order else None, guards)
    summary = summarize(perseed)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    perseed.to_csv(out_perseed, index=False)
    summary[["base", "stat", "tier", "mean", "sd", "n_seeds", "seeds"]].to_csv(out_summary,
                                                                               index=False)
    src = ("--tp-perts" if tp_perts is not None else
           f"--labels {a.qval_col} < {a.cut}" if labels is not None else "is_tp column")
    print(f"[seedtable] labels from {src}; {perseed['method'].nunique()} methods, "
          f"{summary['base'].nunique()} bases -> {out_perseed}, {out_summary}")
    print(markdown(summary, list(stats)))
    return perseed, summary


if __name__ == "__main__":
    main()
