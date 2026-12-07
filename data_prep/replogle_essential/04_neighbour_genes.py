"""CRISPRi neighbour genes of Replogle essential: for each target, which nearby gene is co-silenced.

A CRISPRi guide at a target's promoter can also repress a nearby gene. Replogle et al. deposited no
such flag, so the rule of another CRISPRi screen (Zhu, Dann et al. 2026) is applied: the neighbour
is the nearest other gene by TSS-TSS distance from the target's TSS, flagged if it is < 5,000 bp
away with z < -1 and adj_p < 0.1, where z is the Welch t of its log1p(CP10K) in the target's cells
against the controls. The primary BH family, fixed before any score existed, spans the tested
nearest-neighbour pairs (adj_p, flagged); the alternative is per target over all its measured
genes (adj_p_target, flagged_per_target). 05_redraw_own_target.py --flag-column reads either.
  self-aliases  lists the other measured Ensembl models of each target's symbol (HSPA14, TBCE),
                which count as the target itself.
  candidates    builds the hg38 TSS universe (tss_map.csv of that screen's code repository, joined
                to the deposit var) and lists per target the nearest non-self gene, the only kind
                that can be flagged, plus descriptive secondary neighbours.
  de            runs the Welch tests on the label input for the labels with >= --min-cells (40)
                cells; writes <stem>_neighbours.tsv (one row per target),
                <stem>_neighbours_secondary.tsv and <stem>_neighbours_manifest.json.
The shipped outputs of self-aliases and candidates are in fixed_inputs/.

Usage (from the repository root; the stem defaults to replogle_essential):
  python -m data_prep.replogle_essential.04_neighbour_genes self-aliases \\
      --obs-pkl K562_essential.obs.pkl --var-pkl K562_essential.var.pkl --out-dir DIR
  python -m data_prep.replogle_essential.04_neighbour_genes candidates \\
      --obs-pkl K562_essential.obs.pkl --var-pkl K562_essential.var.pkl --tss-map tss_map.csv \\
      --gencode-names gencode_v41_gname_gid_ALL_sorted --out-dir DIR
  python -m data_prep.replogle_essential.04_neighbour_genes de --h5ad <S>_label_input.h5ad \\
      --candidates <S>_neighbour_candidates.tsv [<options>]
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy
import scipy.sparse as sp
from scipy import stats

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

CONTROL = "control"
NON_TARGETING = "non-targeting"
NULL_PREFIX = "NTCelem_"
DEFAULT_STEM = "replogle_essential"
KINDS = ("nearest", "secondary", "alt_anchor_nearest")
ALIAS_COLS = ["perturbation", "target_gene_id", "alias_gene_id", "alias_symbol",
              "expected_var_name"]
CAND_COLS = ["perturbation", "target_gene_id", "kind", "rank", "anchor_source", "anchor_chrom",
             "anchor_tss",
             "neighbour_symbol", "neighbour_gene_id", "neighbour_var_symbol", "neighbour_source",
             "neighbour_tss",
             "tss_dist_bp", "neighbour_measured_deposit", "neighbour_is_target_label", "status"]
OUT_COLS = ["perturbation", "target_gene_id", "neighbour_gene_id", "neighbour_gene_name",
            "tss_dist_bp", "z",
            "adj_p", "flagged", "adj_p_target", "flagged_per_target", "status",
            "neighbour_var_name", "neighbour_symbol", "neighbour_source",
            "neighbour_measured", "neighbour_is_target_label", "anchor_source", "anchor_tss",
            "n_cells",
            "n_controls", "mean_target", "mean_control", "df", "p", "target_z", "target_p",
            "in_frozen_scope"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def refuse_existing(paths):
    ex = [str(p) for p in paths if Path(p).exists()]
    if ex:
        fail("refusing to overwrite existing outputs:\n  " + "\n  ".join(ex))


def jdefault(o):
    return o.item() if hasattr(o, "item") else str(o)


# ------------------------------------------------------------------------------------- candidates

def gene_tss(strand, start, end):
    return np.where(np.asarray(strand) == "+", np.asarray(start), np.asarray(end)).astype(np.int64)


def resolve_owners(j, tss_i, col):
    """Among var genes claiming a tss_map entry (column `col`), the closest own gene-level TSS owns
    it."""
    has = j[col].notna()
    d = pd.Series(np.nan, index=j.index)
    d[has] = np.abs(tss_i.loc[j.loc[has, col], "tss"].to_numpy() - j.loc[has, "var_tss"].to_numpy())
    own = pd.Series(False, index=j.index)
    for _, g in j[has].assign(_d=d[has]).groupby(col):
        own[g.sort_values(["_d", "gene_id"], kind="stable").index[0]] = True
    return own


def build_universe(tss, dep_var, id2v41, coord_tol):
    """TSS universe = tss_map entries (each owned by at most one deposit var gene) + the var genes
    that joined nothing. Returns (universe, join table: one row per deposit var gene)."""
    names = set(tss["gene_name"])
    tss_i = tss.set_index("gene_name")
    v = dep_var
    rows = []
    for gid, sym, chrom, strand, t in zip(v.index, v["gene_name"].astype(str), v["chr"].astype(str),
                                          v["strand"].astype(str),
                                          gene_tss(v["strand"], v["start"], v["end"])):
        v41 = id2v41.get(gid)
        if sym in names:
            key, how = sym, "symbol"
        elif gid in names:
            key, how = gid, "ensembl_id"
        elif v41 is not None and v41 in names:
            key, how = v41, "gencode_v41_name"
        else:
            key, how = None, "none"
        if key is not None and str(tss_i.loc[key, "chrom"]) != chrom:
            key, how = None, "chrom_mismatch"
        rows.append((gid, sym, chrom, strand, int(t), key, how))
    j = pd.DataFrame(rows,
                     columns=["gene_id", "symbol", "chrom", "strand", "var_tss", "claim", "how"])
    own = resolve_owners(j, tss_i, "claim")
    j["tss_name"] = np.where(own, j["claim"], None)
    lost = j["claim"].notna() & ~own
    j.loc[lost, "how"] = j.loc[lost, "how"] + "_lost_to_other_model"
    # 4. coordinate join of the rest (not the chromosome mismatches)
    taken = set(j["tss_name"].dropna())
    free = tss[~tss["gene_name"].isin(taken)]
    by = {k: g for k, g in free.groupby(["chrom", "strand"])}
    want = []
    for i in j.index[j["tss_name"].isna() & (j["how"] != "chrom_mismatch")]:
        g = by.get((j.at[i, "chrom"], j.at[i, "strand"]))
        if g is None:
            want.append(None)
            continue
        d = np.abs(g["tss"].to_numpy() - j.at[i, "var_tss"])
        k = int(np.argmin(d)) if len(d) else -1
        want.append(g["gene_name"].iloc[k] if k >= 0 and d[k] <= coord_tol else None)
    j["coord"] = None
    j.loc[j["tss_name"].isna() & (j["how"] != "chrom_mismatch"), "coord"] = want
    own2 = resolve_owners(j, tss_i, "coord")
    j.loc[own2, "tss_name"] = j.loc[own2, "coord"]
    j.loc[own2, "how"] = j.loc[own2, "how"] + "+coordinates"
    owner = j[j["tss_name"].notna()].set_index("tss_name")
    rev = {}
    for gid, nm in id2v41.items():
        rev.setdefault(nm, []).append(gid)
    urows = []
    for nm, chrom, t, strand in zip(tss["gene_name"], tss["chrom"].astype(str),
                                    tss["tss"].astype(np.int64),
                                    tss["strand"].astype(str)):
        if nm in owner.index:
            o = owner.loc[nm]
            urows.append((nm, chrom, int(t), strand, "tss_map", o["gene_id"], o["symbol"], True))
        else:
            gid = nm if nm.startswith("ENSG") else (rev[nm][0] if len(rev.get(nm, [])) == 1 else "")
            # e.g. the VAMP7 chrY copy: never alias a measured gene's id onto an unowned entry
            if gid in v.index:
                gid = ""
            urows.append((nm, chrom, int(t), strand, "tss_map", gid, "", False))
    for r in j[j["tss_name"].isna()].itertuples(index=False):
        urows.append((r.symbol, r.chrom, int(r.var_tss), r.strand, "var_gene_start", r.gene_id,
                      r.symbol, True))
    u = pd.DataFrame(urows,
                     columns=["name", "chrom", "tss", "strand", "source", "gene_id", "var_symbol",
                              "measured"])
    return u, j


def target_anchors(tg, tss_i, j, id2v41, alt_min):
    """Primary anchor (chrom, tss, source, anchor entry name) and the optional alternative anchor
    per target."""
    jv = j.set_index("gene_id")
    rows = []
    for lab, gid in zip(tg["gene"], tg["gene_id"]):
        v41 = id2v41.get(gid)
        meas = gid in jv.index
        entry = ""
        if lab in tss_i.index:
            ch, t, src, entry = (str(tss_i.at[lab, "chrom"]), int(tss_i.at[lab, "tss"]),
                                 "tss_map_symbol", lab)
            if meas and jv.at[gid, "chrom"] != ch:     # PAR copy on the other chromosome
                ch, t, src, entry = (jv.at[gid, "chrom"], int(jv.at[gid, "var_tss"]),
                                     "var_gene_start_chrom_mismatch", "")
        elif v41 is not None and v41 in tss_i.index:
            ch, t, src, entry = (str(tss_i.at[v41, "chrom"]), int(tss_i.at[v41, "tss"]),
                                 "tss_map_gencode_v41_name", v41)
        elif (meas and pd.notna(jv.at[gid, "tss_name"])
              and str(jv.at[gid, "how"]).endswith("+coordinates")):
            e = jv.at[gid, "tss_name"]
            ch, t, src, entry = (str(tss_i.at[e, "chrom"]), int(tss_i.at[e, "tss"]),
                                 "tss_map_coordinates", e)
        elif meas:
            ch, t, src = jv.at[gid, "chrom"], int(jv.at[gid, "var_tss"]), "var_gene_start"
        else:
            ch, t, src = "", -1, "unknown"
        alt = -1
        if (meas and src.startswith("tss_map") and jv.at[gid, "chrom"] == ch
            and abs(int(jv.at[gid, "var_tss"]) - t) > alt_min):
            alt = int(jv.at[gid, "var_tss"])
        rows.append((lab, gid, ch, t, src, entry, alt))
    return pd.DataFrame(rows,
                        columns=["perturbation", "gene_id", "chrom", "tss", "source", "entry",
                                 "alt_tss"]
                        ).sort_values("perturbation", kind="stable").reset_index(drop=True)


def nearest_rows(t, g, anchor, label_set, target_ids, dep_ids, max_secondary, kind_first,
                 with_secondary):
    """Rows for one target and one anchor position: rank 1 (+ secondary within max_secondary)."""
    self_ = ((g["gene_id"] == t.gene_id) | (g["name"] == t.perturbation)
             | (g["var_symbol"] == t.perturbation)
             | ((g["name"] == t.entry) & (g["source"] == "tss_map") if t.entry else False))
    c = g[~self_]
    if c.empty:
        return [], "no_gene_on_chromosome"
    d = np.abs(c["tss"].to_numpy() - anchor)
    c = c.assign(dist=d).sort_values(["dist", "tss", "name"], kind="stable")
    pick = [(kind_first, 1, c.iloc[0])]
    if with_secondary:
        sec = c.iloc[1:]
        sec = sec[sec["dist"] < max_secondary]
        pick += [("secondary", k + 2, sec.iloc[k]) for k in range(len(sec))]
    out = []
    for kind, rank, r in pick:
        is_t = ((r["gene_id"] in target_ids) or (r["var_symbol"] in label_set)
                or (r["name"] in label_set))
        out.append((kind, rank, r["name"], r["gene_id"], r["var_symbol"], r["source"],
                    int(r["tss"]), int(r["dist"]),
                    bool(r["measured"]) and r["gene_id"] in dep_ids, bool(is_t)))
    return out, "ok"


def candidate_table(targets, u, max_secondary, dep_ids, label_set, target_ids):
    by_chr = {c: g.sort_values(["tss", "name"], kind="stable") for c, g in u.groupby("chrom")}
    rows = []
    for t in targets.itertuples(index=False):
        if t.source == "unknown" or by_chr.get(t.chrom) is None:
            st = "target_tss_unknown" if t.source == "unknown" else "no_gene_on_chromosome"
            rows.append((t.perturbation, t.gene_id, "nearest", 1, t.source, t.chrom, t.tss, "", "",
                         "", "", -1, -1,
                         False, False, st))
            continue
        g = by_chr[t.chrom]
        res, st = (nearest_rows(t, g, t.tss, label_set, target_ids, dep_ids, max_secondary,
                                "nearest", True))
        if st != "ok":
            rows.append((t.perturbation, t.gene_id, "nearest", 1, t.source, t.chrom, t.tss, "", "",
                         "", "", -1, -1,
                         False, False, st))
            continue
        rows += [(t.perturbation, t.gene_id, *r[:2], t.source, t.chrom, t.tss, *r[2:], "ok")
                 for r in res]
        if t.alt_tss >= 0:
            res, st = nearest_rows(t, g, t.alt_tss, label_set, target_ids, dep_ids, max_secondary,
                                   "alt_anchor_nearest", False)
            rows += [(t.perturbation, t.gene_id, *r[:2], "var_gene_start_alt", t.chrom, t.alt_tss,
                      *r[2:], "ok")
                     for r in res]
    return pd.DataFrame(rows, columns=CAND_COLS)


def same_symbol_models(tg, var):
    """{target label: sorted Ensembl ids of the deposit var genes with the label's symbol} for
    labels with > 1 model."""
    sym = var["gene_name"].astype(str)
    by = {}
    for gid, sname in zip(var.index, sym):
        by.setdefault(sname, []).append(gid)
    return {lab: sorted(by[lab]) for lab in sorted(set(tg["gene"])) if len(by.get(lab, [])) > 1}


def predicted_var_names(var, target_ids):
    """The var name 02_build_h5ad.py gives each deposit gene (None = dropped as MT-): a duplicated
    symbol keeps the plain name for the Ensembl id that is a target (obs gene_id), the other ids
    become <symbol>_<Ensembl id>."""
    sym = var["gene_name"].astype(str).copy()
    dup = sym.duplicated(keep=False)
    for s_ in sorted(set(sym[dup])):
        ids = sym.index[sym == s_]
        owner = [i for i in ids if i in target_ids]
        if len(owner) > 1:
            fail(f"{s_}: several Ensembl ids are targets (02 refuses this)")
        for i in ids:
            if i not in owner:
                sym[i] = f"{s_}_{i}"
    if not sym.is_unique:
        fail("predicted var names not unique")
    return {i: (None if n.upper().startswith("MT-") else n) for i, n in zip(sym.index, sym)}


def self_alias_rows(tg, var):
    """Every MEASURED model of a target's symbol other than the target's own Ensembl id -> (rows,
    dropped)."""
    names = predicted_var_names(var, set(tg["gene_id"]))
    rows, drop = [], []
    for lab, ids in same_symbol_models(tg, var).items():
        tid = tg.loc[tg["gene"] == lab, "gene_id"].iloc[0]
        for gid in ids:
            if gid == tid:
                continue
            vn = names[gid]
            if vn is None:
                drop.append((lab, gid, "MT- gene, not in the built file"))
            elif vn == lab:
                drop.append((lab, gid, "its var name is the label: already the own-target column"))
            else:
                rows.append((lab, tid, gid, lab, vn))
    return (pd.DataFrame(rows, columns=ALIAS_COLS).sort_values(["perturbation", "alias_gene_id"],
                                                               kind="stable"), drop)


def cmd_self_aliases(a):
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv, js = out_dir / f"{a.stem}_self_aliases.tsv", out_dir / f"{a.stem}_self_aliases.json"
    refuse_existing([tsv, js])
    obs = pd.read_pickle(a.obs_pkl)
    var = pd.read_pickle(a.var_pkl)
    for c in ("gene", "gene_id"):
        if c not in obs:
            fail(f"{a.obs_pkl}: no column {c}")
    if "gene_name" not in var or not var.index.is_unique:
        fail(f"{a.var_pkl}: no gene_name column, or the index is not unique")
    gene = obs["gene"].astype(str)
    tg = obs.loc[gene != NON_TARGETING, ["gene", "gene_id"]].astype(str).drop_duplicates()
    if tg["gene"].duplicated().any() or tg["gene_id"].duplicated().any():
        fail("target label <-> gene_id is not one-to-one")
    res, drop = self_alias_rows(tg, var)
    res.to_csv(tsv, sep="\t", index=False)
    n_cells = gene[gene != NON_TARGETING].value_counts()
    rec = {"stem": a.stem, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "purpose": "the neighbour search treats every other Ensembl model of a target's symbol "
                      "as the target itself, so the own-target redraw and the labels' own-target "
                      "exclusion must cover it too; annotation only, written before any score "
                      "exists",
           "rule": "per target label L (Ensembl id T): every measured deposit gene with symbol L "
                   "and id != T, at the var name 02_build_h5ad.py gives it (duplicated symbol: the "
                   "target id keeps the plain name, the others become SYMBOL_ENSG...; MT- "
                   "dropped); a model whose var name would be L is the own-target column already "
                   "and is not listed",
           "same_symbol_models_of_targets": same_symbol_models(tg, var),
           "rows": res.values.tolist(), "not_listed": drop,
           "cells_per_label": {l: int(n_cells.get(l, 0)) for l in res["perturbation"]},
           "inputs": {str(Path(q).resolve()): md5(q) for q in (a.obs_pkl, a.var_pkl)},
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__},
           "tsv": {"name": tsv.name, "md5": md5(tsv)}}
    with open(js, "w") as f:
        json.dump(rec, f, indent=1, default=jdefault)
    print(res.to_string(index=False))
    if drop:
        print(f"not listed: {drop}")
    print(f"wrote {tsv} ({len(res)} rows) md5 {md5(tsv)}\nwrote {js} md5 {md5(js)}")
    return 0


def cmd_candidates(a):
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv, js = (out_dir / f"{a.stem}_neighbour_candidates.tsv",
               out_dir / f"{a.stem}_neighbour_candidates.json")
    refuse_existing([tsv, js])
    obs = pd.read_pickle(a.obs_pkl)
    var = pd.read_pickle(a.var_pkl)
    tss = pd.read_csv(a.tss_map, dtype={"gene_name": str, "chrom": str, "strand": str})
    g41 = pd.read_csv(a.gencode_names, sep="\t", header=None, names=["id", "name"], dtype=str)
    for c in ("gene_name", "chrom", "tss", "strand"):
        if c not in tss:
            fail(f"{a.tss_map}: no column {c}")
    if tss["gene_name"].duplicated().any():
        fail(f"{a.tss_map}: duplicate gene names")
    for c in ("gene_name", "chr", "start", "end", "strand"):
        if c not in var:
            fail(f"{a.var_pkl}: no column {c}")
    for c in ("gene", "gene_id"):
        if c not in obs:
            fail(f"{a.obs_pkl}: no column {c}")
    if not var.index.is_unique or not g41["id"].is_unique:
        fail("var index / GENCODE ids not unique")
    id2v41 = dict(zip(g41["id"], g41["name"]))
    tss_i = tss.set_index("gene_name")
    u, j = build_universe(tss, var, id2v41, a.coord_tol)
    gene = obs["gene"].astype(str)
    tg = obs.loc[gene != NON_TARGETING, ["gene", "gene_id"]].astype(str).drop_duplicates()
    if tg["gene"].duplicated().any() or tg["gene_id"].duplicated().any():
        fail("target label <-> gene_id is not one-to-one")
    targets = target_anchors(tg, tss_i, j, id2v41, a.alt_min)
    cand = candidate_table(targets, u, a.secondary_max, set(var.index), set(tg["gene"]),
                           set(tg["gene_id"]))
    if not (cand.loc[cand["kind"] == "nearest", "perturbation"].value_counts() == 1).all() or \
            set(cand["perturbation"]) != set(tg["gene"]):
        fail("internal: not exactly one 'nearest' row per target")
    cand.to_csv(tsv, sep="\t", index=False)
    # ---- report
    r1 = cand[cand["kind"] == "nearest"]
    ok = r1["status"] == "ok"
    near = ok & (r1["tss_dist_bp"] < a.max_dist)
    meas = near & r1["neighbour_measured_deposit"]
    sec = cand[cand["kind"] == "secondary"]
    alt = cand[cand["kind"] == "alt_anchor_nearest"]
    n_cells = gene[gene != NON_TARGETING].value_counts()
    big, fz = set(n_cells.index[n_cells >= 40]), set(n_cells.index[n_cells >= 76])
    same_sym = same_symbol_models(tg, var)
    jo = j[j["tss_name"].notna()]
    dd = np.abs(tss_i.loc[jo["tss_name"], "tss"].to_numpy() - jo["var_tss"].to_numpy())
    alt_diff = (r1.set_index("perturbation")["neighbour_symbol"].reindex(alt["perturbation"])
                .to_numpy() != alt["neighbour_symbol"].to_numpy())
    stats_ = {
        "universe": {"entries": len(u), "tss_map": int((u["source"] == "tss_map").sum()),
                     "var_gene_start": int((u["source"] == "var_gene_start").sum()),
                     "measured": int(u["measured"].sum())},
        "deposit_var_join": j["how"].value_counts().to_dict(),
        "deposit_var_joined_to_tss_map": int(j["tss_name"].notna().sum()),
              "deposit_var_genes": int(len(j)),
        "coordinate_joins": j.loc[j["how"].str.endswith("+coordinates"),
                                  ["symbol", "tss_name"]].assign(
            d=lambda q: np.abs(tss_i.loc[q["tss_name"], "tss"].to_numpy()
                               - j.loc[q.index, "var_tss"].to_numpy())).values.tolist(),
        "tss_map_vs_var_gene_start_bp_joined": {f"<= {q}": round(float((dd <= q).mean()), 4)
                                                for q in (0, 100, 1000, 5000)},
        "targets": int(len(targets)), "anchor_source": targets["source"].value_counts().to_dict(),
        "targets_with_alt_anchor_gt_alt_min": int((targets["alt_tss"] >= 0).sum()),
        "targets_with_alt_anchor_gt_5kb": int(((targets["alt_tss"] >= 0)
                                               & ((targets["alt_tss"]
                                                   - targets["tss"]).abs() > 5000)).sum()),
        "same_symbol_models_of_targets": same_sym,
        "nearest": {"ok": int(ok.sum()), f"lt_{a.max_dist:.0f}": int(near.sum()),
                    f"lt_{a.max_dist:.0f}_measured": int(meas.sum()),
                    f"lt_{a.max_dist:.0f}_measured_targets_ge40":
                        int((meas & r1["perturbation"].isin(big)).sum()),
                    f"lt_{a.max_dist:.0f}_measured_targets_ge76":
                        int((meas & r1["perturbation"].isin(fz)).sum()),
                    f"lt_{a.max_dist:.0f}_unmeasured":
                        int((near & ~r1["neighbour_measured_deposit"]).sum()),
                    "measured_neighbour_is_target_label":
                        int((meas & r1["neighbour_is_target_label"]).sum()),
                    "dist_bp_median_measured": float(r1.loc[meas, "tss_dist_bp"].median())
                    if meas.any() else None,
                    "status": r1["status"].value_counts().to_dict()},
        "secondary": {"pairs_lt_2kb": int((sec["tss_dist_bp"] < 2000).sum()),
                      "pairs_lt_2kb_measured": int(((sec["tss_dist_bp"] < 2000)
                                                    & sec["neighbour_measured_deposit"]).sum()),
                      f"pairs_lt_{a.secondary_max:.0f}": int(len(sec)),
                      f"pairs_lt_{a.secondary_max:.0f}_measured":
                          int(sec["neighbour_measured_deposit"].sum())},
        "alt_anchor_nearest": {"rows": int(len(alt)), "differs_from_nearest": int(alt_diff.sum()),
                               f"lt_{a.max_dist:.0f}_measured":
                                   int(((alt["tss_dist_bp"] < a.max_dist)
                                        & alt["neighbour_measured_deposit"]).sum())}}
    rec = {"stem": a.stem, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "purpose": "neighbour candidates per target from annotation only (no expression), "
                      "written before any score exists; 'de' tests them on the file with at most "
                      "1,000 control cells",
           "rule": f"kind nearest = nearest non-self gene to the target's TSS anchor (hg38); "
                   f"tested if < {a.max_dist:.0f} bp and measured; secondary (< "
                   f"{a.secondary_max:.0f} bp) and alt_anchor_nearest "
                   "are descriptive",
           "params": {"max_dist": a.max_dist, "secondary_max": a.secondary_max,
                      "coord_tol": a.coord_tol,
                      "alt_min": a.alt_min},
           "inputs": {str(Path(p).resolve()): md5(p)
                      for p in (a.obs_pkl, a.var_pkl, a.tss_map, a.gencode_names)},
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__},
           "stats": stats_, "tsv": {"name": tsv.name, "md5": md5(tsv)}}
    with open(js, "w") as f:
        json.dump(rec, f, indent=1, default=jdefault)
    show = {k: v for k, v in stats_.items() if k != "coordinate_joins"}
    print(json.dumps(show, indent=1, default=jdefault))
    print(f"coordinate joins ({len(stats_['coordinate_joins'])}): "
          + ", ".join(f"{s}->{n} ({d} bp)" for s, n, d in stats_["coordinate_joins"][:40]))
    print(f"wrote {tsv} ({len(cand)} rows) md5 {md5(tsv)}\nwrote {js} md5 {md5(js)}")
    return 0


# --------------------------------------------------------------------------------------------- de

def bh(p):
    """Benjamini-Hochberg adjusted p-values (NaN stays NaN and is not counted in m)."""
    p = np.asarray(p, dtype=np.float64)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return out
    q = p[ok]
    o = np.argsort(q, kind="stable")
    adj = q[o] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[o] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def welch(s1, s2, n1, c1, c2, n0):
    """Welch t / df / two-sided p and the two means, from sums and sums of squares."""
    with np.errstate(all="ignore"):
        m1, m0 = s1 / n1, c1 / n0
        v1 = np.maximum(s2 - s1 * s1 / n1, 0.0) / (n1 - 1)
        v0 = np.maximum(c2 - c1 * c1 / n0, 0.0) / (n0 - 1)
        a1, a0 = v1 / n1, v0 / n0
        se2 = a1 + a0
        t = np.where(se2 > 0, (m1 - m0) / np.sqrt(se2), np.nan)
        df = np.where(se2 > 0, se2 * se2 / (a1 * a1 / (n1 - 1) + a0 * a0 / (n0 - 1)), np.nan)
        p = np.where(np.isfinite(t), 2.0 * stats.t.sf(np.abs(t), df), np.nan)
    return t, df, p, m1, m0


def label_sums(path, codes, n_labels, cols, block_rows):
    """Per (label code, column) sum and sum of squares of X, streamed in row blocks (cols None =
    every column)."""
    with h5py.File(path, "r") as f:
        g = f["X"]
        enc = g.attrs.get("encoding-type")
        enc = enc.decode() if isinstance(enc, bytes) else enc
        if enc != "csr_matrix":
            fail(f"{path}: X is {enc}, expected csr_matrix")
        shape = tuple(int(v) for v in g.attrs["shape"])
        n_cols = shape[1] if cols is None else len(cols)
        S1 = np.zeros((n_labels, n_cols), dtype=np.float64)
        S2 = np.zeros((n_labels, n_cols), dtype=np.float64)
        ip = g["indptr"][:].astype(np.int64)
        n = shape[0]
        if len(codes) != n:
            fail("obs and X row counts differ")
        for b0 in range(0, n, block_rows):
            b1 = min(b0 + block_rows, n)
            s0, s1 = int(ip[b0]), int(ip[b1])
            M = sp.csr_matrix((g["data"][s0:s1].astype(np.float64), g["indices"][s0:s1],
                               ip[b0:b1 + 1] - s0),
                              shape=(b1 - b0, shape[1]))
            sub = M if cols is None else M[:, cols]
            oh = sp.csr_matrix((np.ones(b1 - b0), (codes[b0:b1], np.arange(b1 - b0))),
                               shape=(n_labels, b1 - b0))
            S1 += (oh @ sub).toarray()
            S2 += (oh @ sub.multiply(sub)).toarray()
            if (b0 // block_rows) % 20 == 0 or b1 == n:
                log(f"  X rows {b1:,} / {n:,}")
    return S1, S2


def cmd_de(a):
    h5 = Path(a.h5ad)
    out_dir = Path(a.out_dir) if a.out_dir else h5.parent
    P = {"tsv": out_dir / f"{a.stem}_neighbours.tsv",
         "sec": out_dir / f"{a.stem}_neighbours_secondary.tsv",
         "json": out_dir / f"{a.stem}_neighbours_manifest.json"}
    refuse_existing(P.values())
    cmd5 = md5(a.candidates)
    if a.expect_candidates_md5 and cmd5 != a.expect_candidates_md5:
        fail(f"{a.candidates}: md5 {cmd5} != --expect-candidates-md5 {a.expect_candidates_md5}")
    cand = pd.read_csv(a.candidates, sep="\t", dtype=str, keep_default_na=False)
    if list(cand.columns) != CAND_COLS:
        fail(f"{a.candidates}: columns {list(cand.columns)} != {CAND_COLS}")
    if not set(cand["kind"]) <= set(KINDS):
        fail(f"{a.candidates}: unknown kinds {sorted(set(cand['kind']) - set(KINDS))}")
    for c in ("rank", "tss_dist_bp", "anchor_tss", "neighbour_tss"):
        cand[c] = cand[c].astype(np.int64)
    with h5py.File(h5, "r") as f:
        obs = read_elem(f["obs"])
        var = read_elem(f["var"])
    lab = obs["perturbation"].astype(str).to_numpy()
    if "gene_ids" not in var or var["gene_ids"].duplicated().any():
        fail(f"{h5}: var gene_ids missing or not unique")
    id2var = dict(zip(var["gene_ids"].astype(str), var.index.astype(str)))
    col_of = {g: i for i, g in enumerate(var.index.astype(str))}
    n_by = pd.Series(lab).value_counts()
    file_targets = sorted(x for x in n_by.index if x != CONTROL and not x.startswith(NULL_PREFIX))
    cand_targets = sorted(set(cand["perturbation"]))
    if file_targets != cand_targets:
        fail(f"targets of {h5.name} != candidate targets: file-only "
             f"{sorted(set(file_targets) - set(cand_targets))[:5]}, "
             f"candidates-only {sorted(set(cand_targets) - set(file_targets))[:5]}")
    n_ctrl = int(n_by.get(CONTROL, 0))
    if n_ctrl < 2:
        fail("fewer than 2 control cells")
    r1 = cand[cand["kind"] == "nearest"].set_index("perturbation")
    if not r1.index.is_unique:
        fail("candidates: more than one 'nearest' row for a target")
    scope = {t for t in file_targets if n_by[t] >= a.min_cells}
    rows = []
    for t, r in r1.iterrows():
        vn = id2var.get(r["neighbour_gene_id"], "") if r["neighbour_gene_id"] else ""
        if r["status"] != "ok":
            st = r["status"]
        elif n_by[t] < a.min_cells:
            st = "too_few_cells"
        elif not r["tss_dist_bp"] < a.max_dist:
            st = "beyond_max_dist"
        elif not vn:
            st = "neighbour_not_measured"
        else:
            st = "test"
        rows.append((t, vn, st))
    prim = pd.DataFrame(rows,
                        columns=["perturbation", "var_name", "status"]).set_index("perturbation")
    desc = cand[cand["kind"] != "nearest"].copy()
    desc["gene"] = [id2var.get(g, "") if g else "" for g in desc["neighbour_gene_id"]]
    lim = np.where(desc["kind"] == "secondary", a.secondary_max, a.max_dist)
    desc = (desc[desc["perturbation"].isin(scope) & (desc["gene"] != "") & (desc["tss_dist_bp"]
            < lim)].copy())
    own = [t for t in sorted(scope) if t in col_of]
    genes = np.asarray(var.index.astype(str))
    gcol = col_of
    labels_u, codes = np.unique(lab, return_inverse=True)
    lcode = {l_: i for i, l_ in enumerate(labels_u)}
    log(f"{h5.name}: {len(lab):,} cells, {len(file_targets):,} targets ({len(scope):,} with >= "
        f"{a.min_cells} cells), {n_ctrl:,} controls; tests: primary "
        f"{int((prim['status'] == 'test').sum())}, descriptive {len(desc)} "
        f"({desc['kind'].value_counts().to_dict()}), own target {len(own)}; streaming all "
        f"{len(genes):,} genes")
    S1, S2 = label_sums(h5, codes.astype(np.int64).ravel(), len(labels_u), None, a.block_rows)
    n_lab = np.bincount(codes.ravel(), minlength=len(labels_u)).astype(np.float64)
    ci = lcode[CONTROL]

    def test(targets, gnames):
        ti = np.array([lcode[t] for t in targets], dtype=np.int64)
        gi = np.array([gcol[g] for g in gnames], dtype=np.int64)
        return welch(S1[ti, gi], S2[ti, gi], n_lab[ti], S1[ci, gi], S2[ci, gi],
                     np.full(len(ti), n_lab[ci]))

    out = pd.DataFrame(index=pd.Index(sorted(r1.index), name="perturbation"))
    for c in ("z", "adj_p", "df", "p", "mean_target", "mean_control", "target_z", "target_p"):
        out[c] = np.nan
    tested = prim.index[prim["status"] == "test"]
    if len(tested):
        z, df, p, m1, m0 = test(list(tested), list(prim.loc[tested, "var_name"]))
        out.loc[tested, ["z", "df", "p", "mean_target", "mean_control"]] = np.c_[z, df, p, m1, m0]
    fin = out.index.isin(tested) & np.isfinite(out["p"].to_numpy())
    out.loc[fin, "adj_p"] = bh(out.loc[fin, "p"].to_numpy())
    st = prim["status"].reindex(out.index).to_numpy().astype(object)
    st[out.index.isin(tested) & ~fin] = "tested_undefined"
    st[fin] = "tested"
    out["status"] = st
    out["flagged"] = (out["status"] == "tested") & (out["z"] < a.z_max) & (out["adj_p"] < a.alpha)
    # ALTERNATIVE family: per-target BH over ALL measured genes, the same Welch statistics
    out["adj_p_target"] = np.nan
    m_target = {}
    n_genes = S1.shape[1]
    for t in out.index[out["status"] == "tested"]:
        ti = lcode[t]
        z_all, _, p_all, _, _ = welch(S1[ti], S2[ti], np.full(n_genes, n_lab[ti]), S1[ci], S2[ci],
                                      np.full(n_genes, n_lab[ci]))
        j = col_of[prim.at[t, "var_name"]]
        if not np.isclose(z_all[j], out.at[t, "z"], rtol=1e-12, atol=1e-12):
            fail(f"{t}: the per-target z of {prim.at[t, 'var_name']} differs from the primary z")
        adj_all = bh(p_all)
        out.at[t, "adj_p_target"] = adj_all[j]
        m_target[t] = int(np.isfinite(p_all).sum())
    out["flagged_per_target"] = (out["status"] == "tested") & (out["z"]
                                                               < a.z_max) & (out["adj_p_target"]
                                                                       < a.alpha)
    if own:
        z, df, p, m1, m0 = test(own, own)
        out.loc[own, "target_z"] = z
        out.loc[own, "target_p"] = p
    for c in ("z", "p", "adj_p"):
        desc[c] = np.nan
    for k in ("secondary", "alt_anchor_nearest"):
        m = (desc["kind"] == k).to_numpy()
        if m.any():
            z, df, p, m1, m0 = test(list(desc.loc[m, "perturbation"]), list(desc.loc[m, "gene"]))
            desc.loc[m, "z"], desc.loc[m, "p"] = z, p
            desc.loc[m, "adj_p"] = bh(p)
    # ---- matched trans background (descriptive): per tested target, --background-k random
    # measured genes on other chromosomes from the neighbour's control-expression decile (seeded;
    # chosen from annotation and control means only)
    ok_t = sorted(out.index[out["status"] == "tested"])
    bg = []
    if ok_t and a.background_k > 0:
        cmean = S1[ci] / n_lab[ci]
        edges = np.quantile(cmean, np.linspace(0, 1, 11))
        dec = np.clip(np.searchsorted(edges, cmean, side="right") - 1, 0, 9)
        gchr = var["chr"].astype(str).to_numpy() if "chr" in var else None
        rng = np.random.default_rng(a.background_seed)
        for t in ok_t:
            g = prim.at[t, "var_name"]
            pool = dec == dec[col_of[g]]
            if gchr is not None:
                pool &= gchr != r1.at[t, "anchor_chrom"]
            pool &= (genes != t) & (genes != g)
            idx = np.flatnonzero(pool)
            if len(idx):
                for j in np.sort(rng.choice(idx, min(a.background_k, len(idx)), replace=False)):
                    bg.append((t, genes[j]))
    bgd = pd.DataFrame(bg, columns=["perturbation", "gene"])
    bgd["kind"], bgd["rank"], bgd["tss_dist_bp"], bgd["neighbour_symbol"] = ("trans_background", 0,
            -1, "")
    bgd["neighbour_gene_id"] = (var["gene_ids"].astype(str).reindex(bgd["gene"]).to_numpy()
                                if len(bgd) else [])
    if len(bgd):
        z, df, p, m1, m0 = test(list(bgd["perturbation"]), list(bgd["gene"]))
        bgd["z"], bgd["p"], bgd["adj_p"] = z, p, bh(p)
    else:
        for c in ("z", "p", "adj_p"):
            bgd[c] = np.nan
    desc = pd.concat([desc, bgd[[c for c in bgd.columns]]], ignore_index=True, sort=False)
    desc["down"] = (desc["z"] < a.z_max) & (desc["adj_p"] < a.alpha)
    desc["within_2kb"] = (desc["tss_dist_bp"] >= 0) & (desc["tss_dist_bp"] < 2000)
    # ---- per-target table
    r1r = r1.reindex(out.index)
    vn = prim["var_name"].reindex(out.index).fillna("")
    out["target_gene_id"] = r1r["target_gene_id"]
    out["neighbour_gene_id"] = r1r["neighbour_gene_id"]
    out["neighbour_gene_name"] = np.where(vn != "", vn, r1r["neighbour_symbol"])
    out["tss_dist_bp"] = r1r["tss_dist_bp"]
    out["neighbour_var_name"] = vn
    out["neighbour_symbol"] = r1r["neighbour_symbol"]
    out["neighbour_source"] = r1r["neighbour_source"]
    out["neighbour_measured"] = vn != ""
    out["neighbour_is_target_label"] = r1r["neighbour_is_target_label"].eq("True")
    out["anchor_source"] = r1r["anchor_source"]
    out["anchor_tss"] = r1r["anchor_tss"]
    out["n_cells"] = n_by.reindex(out.index).astype(int)
    out["n_controls"] = n_ctrl
    out["in_frozen_scope"] = out["n_cells"] >= a.frozen_min_cells
    res = out.reset_index()[OUT_COLS]
    res.to_csv(P["tsv"], sep="\t", index=False, float_format="%.6g")
    desc_out = desc[["perturbation", "kind", "rank", "gene", "neighbour_gene_id",
                     "neighbour_symbol", "tss_dist_bp", "z",
                     "p", "adj_p", "down",
                     "within_2kb"]].rename(columns={"neighbour_gene_id": "gene_id"})
    desc_out.to_csv(P["sec"], sep="\t", index=False, float_format="%.6g")
    # ---- summary
    fl = res[res["flagged"]]
    flt = res[res["flagged_per_target"]]
    both = set(fl["perturbation"]) & set(flt["perturbation"])
    tst = res[res["status"] == "tested"]
    sec = desc[desc["kind"] == "secondary"]
    alt = desc[desc["kind"] == "alt_anchor_nearest"]
    bgk = desc[desc["kind"] == "trans_background"]
    flag_pairs = set(zip(fl["perturbation"], fl["neighbour_var_name"]))
    alt_new = (alt[alt["down"] & ~pd.Series(list(zip(alt["perturbation"], alt["gene"])),
                                            index=alt.index).isin(flag_pairs)])
    s_ = {"targets": len(res), "in_scope": len(scope),
          "status": res["status"].value_counts().to_dict(),
          "tested": len(tst),
          "families": {
              "primary_bh_across_tested_nearest_neighbours": {
                  "flagged": len(fl), "in_frozen_scope": int(fl["in_frozen_scope"].sum())},
              "alternative_per_target_bh_all_genes": {
                  "flagged": len(flt), "in_frozen_scope": int(flt["in_frozen_scope"].sum()),
                  "genes_per_family_min_median_max":
                      [int(min(m_target.values())), float(np.median(list(m_target.values()))),
                       int(max(m_target.values()))] if m_target else None},
                       "both": len(both),
                       "primary_only": sorted(set(fl["perturbation"]) - both),
                       "per_target_only": sorted(set(flt["perturbation"]) - both),
                       "both_in_frozen_scope": int(res.loc[res["perturbation"].isin(both),
                                                           "in_frozen_scope"].sum())},
          "flagged": len(fl), "flagged_in_frozen_scope": int(fl["in_frozen_scope"].sum()),
          "flagged_neighbour_is_target_label": int(fl["neighbour_is_target_label"].sum()),
          "flagged_distinct_genes": int(fl["neighbour_var_name"].nunique()),
          "flagged_genes_shared_by_targets": fl.loc[fl["neighbour_var_name"].duplicated(keep=False),
                                                    ["perturbation",
                                                     "neighbour_var_name"]].values.tolist(),
          "flagged_dist_bp_min_median_max": [float(fl["tss_dist_bp"].min()),
                                             float(fl["tss_dist_bp"].median()),
                                             float(fl["tss_dist_bp"].max())] if len(fl) else None,
          "flagged_z_median": float(fl["z"].median()) if len(fl) else None,
          "tested_z_lt_zmax": int((tst["z"] < a.z_max).sum()),
          "tested_adj_lt_alpha": int((tst["adj_p"] < a.alpha).sum()),
          "tested_up_significant": int(((tst["z"] > 0) & (tst["adj_p"] < a.alpha)).sum()),
          "own_target": {"tested": int(np.isfinite(res["target_z"]).sum()),
                         "z_median": float(np.nanmedian(res["target_z"]))
                         if np.isfinite(res["target_z"]).any() else None,
                         "knockdown_p_lt_0.01": int(((res["target_z"] < 0)
                                                     & (res["target_p"] < 0.01)).sum())},
          "secondary": {"tests": int(len(sec)), "down_lt_2kb": int((sec["down"]
                                                                    & sec["within_2kb"]).sum()),
                        "targets_down_lt_2kb": int(sec.loc[sec["down"] & sec["within_2kb"],
                                                           "perturbation"].nunique()),
                        f"down_lt_{a.secondary_max:.0f}": int(sec["down"].sum()),
                        f"targets_down_lt_{a.secondary_max:.0f}": int(sec.loc[sec["down"],
                                "perturbation"].nunique())},
          "alt_anchor_nearest": {"tests": int(len(alt)), "down": int(alt["down"].sum()),
                                 "down_not_already_flagged": alt_new[
                                     ["perturbation", "gene", "tss_dist_bp"]].values.tolist()},
          "trans_background": {"k_per_target": a.background_k, "seed": a.background_seed,
                               "targets": int(bgk["perturbation"].nunique()),
                               "tests": int(len(bgk)), "down_bh": int(bgk["down"].sum()),
                               "down_bh_fraction": float(bgk["down"].mean()) if len(bgk) else None,
                               "down_raw_z_lt_zmax_p_lt_0.01_fraction": float(((bgk["z"]
                                       < a.z_max) & (bgk["p"] < 0.01)).mean())
                               if len(bgk) else None,
                               "nearest_tested_down_raw_fraction": float(((tst["z"] < a.z_max)
                                       & (tst["p"] < 0.01)).mean())
                               if len(tst) else None,
                               "nearest_tested_flagged_fraction": float(len(fl) / len(tst))
                               if len(tst) else None}}
    rec = {"rule": f"per target (>= {a.min_cells} cells): the nearest non-self gene to its TSS "
                   f"anchor (candidates, kind nearest); flagged if distance < {a.max_dist:.0f} "
                   f"bp, measured, Welch t (log1p CP10K, the target's cells vs the file's "
                   f"controls) < {a.z_max} and BH adj_p < {a.alpha}; two BH families "
                   "(see bh_families): flagged (primary) and flagged_per_target (alternative)",
           "bh_families": {"primary (adj_p / flagged)": "BH across the tested nearest-neighbour "
                                                        "pairs; specified "
                                                         "before any score of this dataset existed",
                           "alternative (adj_p_target / flagged_per_target)": "per-target BH over "
                                                                              "all measured genes "
                                                                              "of that target "
                                                                              "(finite p), as the "
                                                                              "per-target DESeq2 "
                                                                              "adj_p of Zhu, Dann "
                                                                              "et al.",
                           "choice": "05_redraw_own_target.py --flag-column"},
           "z_definition": "Welch t = (mean_target - mean_control) / sqrt(var_t/n_t + var_c/n_c), "
                           "sample variances (ddof 1) of X = log1p(CP10K); df Welch-Satterthwaite; "
                           "p two-sided t; NaN when both groups are constant (never flagged)",
           "params": {k: getattr(a, k)
                      for k in ("min_cells", "frozen_min_cells", "max_dist", "secondary_max",
                                "z_max",
                                                  "alpha", "block_rows", "background_k",
                          "background_seed")},
           "inputs": {"h5ad": str(h5.resolve()), "h5ad_size": h5.stat().st_size,
                      "candidates": str(a.candidates),
                      "candidates_md5": cmd5},
           "provenance": {"python": platform.python_version(),
                          "numpy": np.__version__, "scipy": scipy.__version__,
                          "pandas": pd.__version__,
                          "host": os.uname().nodename},
           "summary": s_, "outputs": {P[k].name: md5(P[k]) for k in ("tsv", "sec")}}
    with open(P["json"], "w") as f:
        json.dump(rec, f, indent=1, default=jdefault)
    print(json.dumps(s_, indent=1, default=jdefault))
    f_ = s_["families"]
    print(f"FLAG FAMILIES: primary (BH across the {len(tst)} tested nearest neighbours) {len(fl)} "
          f"flagged ({f_['primary_bh_across_tested_nearest_neighbours']['in_frozen_scope']} in "
          f"model input scope); alternative (per-target BH over all genes) {len(flt)} flagged "
          f"({f_['alternative_per_target_bh_all_genes']['in_frozen_scope']} in model input scope); "
          f"both {len(both)}; primary only {len(f_['primary_only'])}; per-target only "
          f"{len(f_['per_target_only'])}", flush=True)
    for k in ("tsv", "sec", "json"):
        print(f"output md5 {md5(P[k])}  {P[k]}")
    log("done")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s_ = sub.add_parser("self-aliases",
                        help="annotation only: the other measured Ensembl models of each target's "
                             "symbol")
    s_.add_argument("--obs-pkl", required=True)
    s_.add_argument("--var-pkl", required=True)
    s_.add_argument("--out-dir", required=True)
    s_.add_argument("--stem", default=DEFAULT_STEM)
    c = sub.add_parser("candidates",
                       help="annotation only: TSS universe + nearest non-self gene per target")
    c.add_argument("--obs-pkl", required=True)
    c.add_argument("--var-pkl", required=True)
    c.add_argument("--tss-map", required=True)
    c.add_argument("--gencode-names", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--stem", default=DEFAULT_STEM)
    c.add_argument("--max-dist", type=float, default=5000.0)
    c.add_argument("--secondary-max", type=float, default=10000.0)
    c.add_argument("--coord-tol", type=float, default=250.0)
    c.add_argument("--alt-min", type=float, default=1000.0)
    d = sub.add_parser("de",
                       help="Welch t of the candidates on the file with at most 1,000 "
                            "controls, BH, flags")
    d.add_argument("--h5ad", required=True)
    d.add_argument("--candidates", required=True)
    d.add_argument("--expect-candidates-md5", default=None)
    d.add_argument("--out-dir", default=None)
    d.add_argument("--stem", default=DEFAULT_STEM)
    d.add_argument("--min-cells", type=int, default=40)
    d.add_argument("--frozen-min-cells", type=int, default=76)
    d.add_argument("--max-dist", type=float, default=5000.0)
    d.add_argument("--secondary-max", type=float, default=10000.0)
    d.add_argument("--z-max", type=float, default=-1.0)
    d.add_argument("--alpha", type=float, default=0.1)
    d.add_argument("--block-rows", type=int, default=16384)
    d.add_argument("--background-k", type=int, default=5,
                   help="matched trans-background genes per tested target")
    d.add_argument("--background-seed", type=int, default=2026)
    a = ap.parse_args(argv)
    return {"self-aliases": cmd_self_aliases, "candidates": cmd_candidates, "de": cmd_de}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
