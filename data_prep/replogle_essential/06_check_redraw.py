"""Independent post-build check of the Replogle essential model input (the own-target redraw).

It shares no code with data_prep/common/impute_target_genes.py: everything is re-derived from the
source file (<key>_model_input_before_redraw.h5ad), streamed in row blocks with h5py, and compared
with the output (<key>_model_input.h5ad). Exit 0 = PASS, 1 = FAIL; failed checks are listed:
  (A) layout (CSR attributes, shapes, dtypes, compression); no *.partial.h5ad or lock left;
  (B) which cells: controls, NTCelem_* arms and unmeasured labels untouched; no target measured
      under another var name; every other measured Ensembl model of a target's symbol (HSPA14,
      TBCE) is an extra gene of that label;
  (C) untouched cells and non-redrawn entries identical to the source; changed rows: X == f64_mul
      of the new counts within 1 ulp, expm1(X) sums to 1e4;
  (D) ncounts == counts row sum and UMI_count_authors - row sum unchanged, for every cell;
  (E) obs and var unchanged apart from these columns; uns holds the redraw's expected settings;
  (F) sidecars: exactly the selected (cell, gene) entries, one same-partition control donor per
      cell, redrawn = floor or ceil of donor_count * L_cell / L_donor;
  (G) knockdown per (pair, redrawn gene) against the controls (Welch, KS), with a PASS rule fixed
      before running, for own targets and extra genes separately.
With --extra-genes-tsv (the list given to the build), every check runs on each cell's set of
redrawn genes. Writes redraw_check_summary.json and redraw_check_pairs_knockdown.csv.gz.

Usage (from the repository root):
  python -m data_prep.replogle_essential.06_check_redraw \\
       --src <dir>/replogle_essential_model_input_before_redraw.h5ad \\
       --out <dir>/replogle_essential_model_input.h5ad \\
       --sidecar-prefix <dir>/replogle_essential_redraw --out-dir DIR \\
       [--extra-genes-tsv <dir>/replogle_essential_redraw_extra_genes.tsv]
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import stats

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

PERT, PART, CONTROL, NONGENE = "perturbation", "cell_type", "control", ("NTCelem_",)
LIBCOL, SHIFT = "ncounts", "UMI_count_authors"
STALE = ["core_adjusted_UMI_count", "mitopercent"]
SCALE = 1e4
ALPHA = 0.01
T0 = time.time()
FAILS, WARNS = [], []


def log(msg):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    gb = rss / (1 << 30) if sys.platform == "darwin" else rss / (1 << 20)
    print(f"[{time.time() - T0:7.1f}s | peak {gb:5.1f} GB] {msg}", flush=True)


def check(ok, msg):
    ok = bool(ok)
    print(("  ok    " if ok else "  FAIL  ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)
    return ok


def warn(msg):
    print("  WARN  " + msg, flush=True)
    WARNS.append(msg)


def attr(v):
    return v.decode() if isinstance(v, bytes) else v


def bits(a):
    a = np.ascontiguousarray(a)
    return a.view(np.dtype(f"u{a.dtype.itemsize}")) if a.dtype.kind == "f" else a


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(bits(a), bits(b))


def read(path, key):
    with h5py.File(path, "r") as f:
        return read_elem(f[key])


def lst(v):
    return [str(x) for x in np.atleast_1d(np.asarray(v))] if v is not None else []


# ------------------------------------------------------------------------------------- layout

def layout(path):
    out = {}
    with h5py.File(path, "r") as f:
        out["top"] = sorted(f.keys())
        for key in ("obsm", "varm", "obsp", "varp", "layers", "uns"):
            out[key] = sorted(f[key].keys()) if key in f else None
        for key in ("X", "layers/counts"):
            if key not in f:
                continue
            g = f[key]
            out[key] = {"enc": attr(g.attrs.get("encoding-type")),
                        "shape": tuple(int(v) for v in g.attrs["shape"])}
            for p in ("data", "indices", "indptr"):
                d = g[p]
                out[key][p] = (str(d.dtype), int(d.shape[0]), d.compression)
    return out


def check_layouts(s, o):
    for nm, lay in (("source", s), ("output", o)):
        check(lay["X"]["enc"] == "csr_matrix" and "layers/counts" in lay
              and lay["layers/counts"]["enc"] == "csr_matrix", f"{nm}: X and layers/counts CSR")
        check(all(lay[k] == [] for k in ("obsm", "varm", "obsp", "varp")),
              f"{nm}: obsm/varm/obsp/varp empty")
        check(lay["layers"] == ["counts"], f"{nm}: layers {lay['layers']}")
    check(s["top"] == o["top"], f"output top-level keys == source ({o['top']})")
    for key in ("X", "layers/counts"):
        ss, oo = s[key], o[key]
        check(ss["shape"] == oo["shape"], f"output {key} shape {oo['shape']} == source")
        for p in ("data", "indices", "indptr"):
            check(ss[p][0] == oo[p][0] and ss[p][2] == oo[p][2],
                  f"output {key}/{p} dtype {oo[p][0]}, compression {oo[p][2]} == source")
        check(oo["indptr"][1] == oo["shape"][0] + 1, f"output {key}/indptr length")
    check(o["X"]["data"][1] == o["layers/counts"]["data"][1], f"output X nnz == counts nnz "
          f"({o['X']['data'][1]:,})")


# ------------------------------------------------------------------------------- selection

def read_extra(path):
    """--extra-genes-tsv -> {label: [gene, ...]} (header perturbation, gene; other columns
    ignored)."""
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    check("perturbation" in t and "gene" in t,
          f"extra-genes TSV has perturbation / gene columns ({list(t.columns)})")
    t = t[["perturbation", "gene"]].apply(lambda c: c.str.strip())
    check(not t.duplicated().any() and not (t == "").any().any(),
          "extra-genes TSV: no duplicate or empty rows")
    out = {}
    for lab_, g in zip(t["perturbation"], t["gene"]):
        out.setdefault(lab_, []).append(g)
    return out


def derive_targets(obs, var_names, alias, extra=None):
    """Per row: own target column (-1: none) and the SET of imputed columns (own + extra genes,
    sorted var order, -1 padded), the label categories, label -> own target name, labels, label ->
    extra columns."""
    extra = extra or {}
    genes = pd.Index(var_names)
    lab = obs[PERT].astype(str).to_numpy()
    codes, uniq = pd.factorize(lab)
    upper = {}
    for g in genes:
        upper.setdefault(g.upper(), []).append(g)
    check(CONTROL in set(uniq) and CONTROL not in genes, f"control {CONTROL!r} present, not a gene")
    check(not any(g.startswith(NONGENE) for g in genes), f"no var name starts with {NONGENE}")
    gt = obs["guide_type"].astype(str).to_numpy()
    check(np.array_equal(gt == "null_arm", np.char.startswith(lab.astype(str), NONGENE[0])),
          "guide_type 'null_arm' <=> NTCelem_* label")
    check(np.array_equal(gt == "non-targeting", lab == CONTROL),
          "guide_type 'non-targeting' <=> control")
    for l, g in alias.items():
        check(l in set(uniq) and l not in genes and g in genes,
              f"alias {l}->{g}: label present, label not a gene, gene measured")
    cat, tname = {}, {}
    col = np.full(len(uniq), -1, dtype=np.int64)
    for i, l in enumerate(uniq):
        if l == CONTROL:
            cat[l] = "control"
        elif l.startswith(NONGENE):
            cat[l] = "non_gene"
        elif l in genes:
            cat[l], tname[l] = "measured", l
        elif l in alias:
            cat[l], tname[l] = "alias", alias[l]
        elif l.upper() in upper:
            cat[l] = "case_mismatch"
        else:
            cat[l] = "unmeasured"
        if l in tname:
            col[i] = genes.get_loc(tname[l])
    check(not any(v == "case_mismatch" for v in cat.values()),
          "no case-insensitive-only label matches")
    xcol = {}
    if extra:
        check(set(extra) <= set(uniq),
              f"extra-genes labels present in the data ({sorted(set(extra) - set(uniq))[:5]})")
        check(all(g in genes for gl in extra.values() for g in gl), "extra genes are var names")
        check(all(cat.get(l) not in ("control", "non_gene") for l in extra),
              "no extra genes for control / null arms")
        check(all(tname.get(l) not in gl for l, gl in extra.items()),
              "no extra gene is the label's own target")
        for l, gl in extra.items():
            xcol[l] = sorted(int(genes.get_loc(g)) for g in gl if g in genes)
            if cat.get(l) == "unmeasured" and xcol[l]:
                cat[l] = "extra_only"
    sets = [sorted(([int(col[i])] if col[i] >= 0 else []) + xcol.get(l, [])) for i,
            l in enumerate(uniq)]
    m = max([1] + [len(v) for v in sets])
    TGu = np.full((len(uniq), m), -1, dtype=np.int64)
    for i, v in enumerate(sets):
        TGu[i, :len(v)] = v
    return col[codes], TGu[codes], cat, tname, lab, xcol


# ------------------------------------------------------------------------------- streaming

def conv_x(c, lib_e):
    """f64_mul: float32(log1p(c * float64(1e4 / lib)))."""
    return np.log1p(c * (SCALE / lib_e.astype(np.float64))).astype(np.float32)


def ulp(a, b):
    return np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))


def stream_main(a, TG, lab, n, nvars):
    S = h5py.File(a.src, "r")
    O = h5py.File(a.out, "r")
    sC, sX, oC, oX = S["layers/counts"], S["X"], O["layers/counts"], O["X"]
    ipS = sC["indptr"][:].astype(np.int64)
    ipO = oC["indptr"][:].astype(np.int64)
    check(np.array_equal(ipS, sX["indptr"][:].astype(np.int64)),
          "source: X indptr == counts indptr")
    check(np.array_equal(ipO, oX["indptr"][:].astype(np.int64)),
          "output: X indptr == counts indptr")
    nnz_s_all, nnz_o_all = np.diff(ipS), np.diff(ipO)
    ctrl_rows = np.flatnonzero(lab == CONTROL)
    ctrl_pos = np.full(n, -1, dtype=np.int64)
    ctrl_pos[ctrl_rows] = np.arange(len(ctrl_rows))
    m = TG.shape[1]
    G = dict(rs_s=np.zeros(n, np.int64), rs_o=np.zeros(n, np.int64), np_s=np.zeros(n, np.int64),
             np_o=np.zeros(n, np.int64), t_s=np.zeros((n, m), np.int64),
             t_o=np.zeros((n, m), np.int64),
             ctrl=np.zeros((len(ctrl_rows), nvars), dtype=np.int64), ctrl_pos=ctrl_pos)
    K = dict(bad_struct_o=0, bad_struct_s=0, neg_o=0, zero_o=0, zero_s=0, expl0_target=0,
             multi_target_entries=0, nonfinite_x=0, nontarget_mismatch_blocks=[],
             xunchanged_mismatch_blocks=[], ulp_out=np.zeros(4, np.int64),
             ulp_src=np.zeros(4, np.int64),
             ulp_out_max=0, ulp_src_max=0, rowsum_dev=0.0, ratio_dev=0.0, n_ratio=0,
             x_idx_mismatch_o=0, x_idx_mismatch_s=0, nnz_delta_mismatch=0)
    B = a.block_rows
    nblk = (n + B - 1) // B
    for bi, b0 in enumerate(range(0, n, B)):
        b1 = min(b0 + B, n)
        nr = b1 - b0
        s0, s1 = int(ipS[b0]), int(ipS[b1])
        o0, o1 = int(ipO[b0]), int(ipO[b1])
        nnz_s, nnz_o = nnz_s_all[b0:b1], nnz_o_all[b0:b1]
        rr_s = np.repeat(np.arange(nr), nnz_s)
        rr_o = np.repeat(np.arange(nr), nnz_o)
        sCi, sCd = sC["indices"][s0:s1], sC["data"][s0:s1]
        oCi, oCd = oC["indices"][o0:o1], oC["data"][o0:o1]
        for nm, ci, rr in (("o", oCi, rr_o), ("s", sCi, rr_s)):
            samerow = rr[1:] == rr[:-1]
            K[f"bad_struct_{nm}"] += int((np.diff(ci)[samerow] <= 0).sum()) + int(
                ((ci < 0) | (ci >= nvars)).sum())
        K["neg_o"] += int((oCd < 0).sum())
        K["zero_o"] += int((oCd == 0).sum())
        K["zero_s"] += int((sCd == 0).sum())
        trow = TG[b0:b1]
        ms = np.zeros(len(sCi), dtype=bool)
        mo = np.zeros(len(oCi), dtype=bool)
        t_s = np.zeros((nr, m), np.int64)
        t_o = np.zeros((nr, m), np.int64)
        # one slot per imputed gene of the row (own target, extra genes; -1 = none)
        for t in range(m):
            hs = sCi == trow[rr_s, t]
            ho = oCi == trow[rr_o, t]
            K["multi_target_entries"] += int((np.bincount(rr_s[hs], minlength=nr) > 1).sum()
                                             + (np.bincount(rr_o[ho], minlength=nr) > 1).sum())
            t_s[rr_s[hs], t] = sCd[hs]
            t_o[rr_o[ho], t] = oCd[ho]
            ms |= hs
            mo |= ho
        K["expl0_target"] += int((oCd[mo] == 0).sum())
        ks, ko = ~ms, ~mo
        ok_nt = (np.array_equal(rr_s[ks], rr_o[ko]) and np.array_equal(sCi[ks], oCi[ko])
                 and np.array_equal(sCd[ks], oCd[ko]))
        if not ok_nt:
            K["nontarget_mismatch_blocks"].append(b0)
        chg = (t_s != t_o).any(1)
        dn = (t_o > 0).sum(1).astype(np.int64) - (t_s > 0).sum(1).astype(np.int64)
        K["nnz_delta_mismatch"] += int((nnz_o - nnz_s != dn).sum())
        rs_s = np.bincount(rr_s, weights=sCd, minlength=nr).astype(np.int64)
        rs_o = np.bincount(rr_o, weights=oCd, minlength=nr).astype(np.int64)
        G["rs_s"][b0:b1], G["rs_o"][b0:b1] = rs_s, rs_o
        G["np_s"][b0:b1] = np.bincount(rr_s[sCd > 0], minlength=nr)
        G["np_o"][b0:b1] = np.bincount(rr_o[oCd > 0], minlength=nr)
        G["t_s"][b0:b1], G["t_o"][b0:b1] = t_s, t_o
        for r in np.flatnonzero(lab[b0:b1] == CONTROL):
            e0, e1 = int(ipS[b0 + r]) - s0, int(ipS[b0 + r + 1]) - s0
            G["ctrl"][ctrl_pos[b0 + r], sCi[e0:e1]] = sCd[e0:e1]
        sXi, sXd = sX["indices"][s0:s1], sX["data"][s0:s1]
        K["x_idx_mismatch_s"] += 0 if np.array_equal(sXi, sCi) else 1
        oXi, oXd = oX["indices"][o0:o1], oX["data"][o0:o1]
        K["x_idx_mismatch_o"] += 0 if np.array_equal(oXi, oCi) else 1
        K["nonfinite_x"] += int((~np.isfinite(oXd)).sum())
        us, uo = ~chg[rr_s], ~chg[rr_o]
        if (not (np.array_equal(rr_s[us], rr_o[uo])
                 and np.array_equal(bits(sXd[us]), bits(oXd[uo])))):
            K["xunchanged_mismatch_blocks"].append(b0)
        if chg.any():
            co, cs = chg[rr_o], chg[rr_s]
            d = ulp(oXd[co], conv_x(oCd[co], np.repeat(rs_o[chg], nnz_o[chg])))
            K["ulp_out"] += np.bincount(np.minimum(d, 3), minlength=4)
            K["ulp_out_max"] = max(K["ulp_out_max"], int(d.max()))
            d = ulp(sXd[cs], conv_x(sCd[cs], np.repeat(rs_s[chg], nnz_s[chg])))
            K["ulp_src"] += np.bincount(np.minimum(d, 3), minlength=4)
            K["ulp_src_max"] = max(K["ulp_src_max"], int(d.max()))
            ssum = np.bincount(rr_o[co], weights=np.expm1(oXd[co].astype(np.float64)),
                               minlength=nr)[chg]
            K["rowsum_dev"] = max(K["rowsum_dev"], float(np.abs(ssum / SCALE - 1).max()))
            if ok_nt:
                pa, pb = ks & cs, ko & co
                pos = sCd[pa] > 0
                ratio = (np.expm1(oXd[pb][pos].astype(np.float64))
                         / np.expm1(sXd[pa][pos].astype(np.float64)))
                expect = (rs_s / np.maximum(rs_o, 1))[rr_s[pa][pos]]
                if len(ratio):
                    K["ratio_dev"] = max(K["ratio_dev"], float(np.abs(ratio / expect - 1).max()))
                    K["n_ratio"] += len(ratio)
        if bi % 20 == 0 or b1 == n:
            log(f"  stream: block {bi + 1}/{nblk}, rows {b1:,}/{n:,}")
    S.close()
    O.close()
    G["nnz_s"], G["nnz_o"] = nnz_s_all, nnz_o_all
    return G, K


# ------------------------------------------------------------------------------ metadata

def col_equal(a, b):
    if isinstance(a.dtype, pd.CategoricalDtype) or isinstance(b.dtype, pd.CategoricalDtype):
        return (isinstance(a.dtype, pd.CategoricalDtype)
                and isinstance(b.dtype, pd.CategoricalDtype)
                and list(a.cat.categories) == list(b.cat.categories)
                and np.array_equal(a.cat.codes.to_numpy(), b.cat.codes.to_numpy()))
    if a.dtype != b.dtype:
        return False
    if a.dtype == object:
        return a.equals(b)
    return same(a.to_numpy(), b.to_numpy())


def deep_equal(x, y):
    if isinstance(x, dict) or isinstance(y, dict):
        return (isinstance(x, dict) and isinstance(y, dict) and sorted(x) == sorted(y)
                and all(deep_equal(x[k], y[k]) for k in x))
    if (isinstance(x, (np.ndarray, pd.Series, pd.Index))
        or isinstance(y, (np.ndarray, pd.Series, pd.Index))):
        x, y = np.asarray(x), np.asarray(y)
        if x.dtype == object or y.dtype == object:
            return (x.shape == y.shape
                    and all(str(u) == str(v) for u, v in zip(x.ravel(), y.ravel())))
        return same(x, y)
    return x == y


def pv(x, y):
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = stats.ttest_ind(x, y, equal_var=False).pvalue
        k = stats.ks_2samp(x, y).pvalue
    return float(w), float(k)


def knockdown_tests(G, TG, own, lab, part, var_names):
    """Per (pair, imputed gene): own-target tests (is_extra False) and extra-gene tests (True)."""
    sel = np.flatnonzero((TG >= 0).any(1))
    df = pd.DataFrame({"row": sel, "part": part[sel], "label": lab[sel]})
    ctrl_rows = np.flatnonzero(lab == CONTROL)
    out = []
    for (c, l), g in df.groupby(["part", "label"], sort=True):
        r = g["row"].to_numpy()
        for slot in np.flatnonzero(TG[r[0]] >= 0):
            gene = int(TG[r[0], slot])
            cr = ctrl_rows[part[ctrl_rows] == c]
            ctl = G["ctrl"][G["ctrl_pos"][cr], gene] / G["rs_s"][cr] * SCALE
            orig = G["t_s"][r, slot] / G["rs_s"][r] * SCALE
            imp = G["t_o"][r, slot] / G["rs_o"][r] * SCALE
            wo, ko = pv(orig, ctl)
            wi, ki = pv(imp, ctl)
            out.append({"cell_type": c, "perturbation": l, "target_gene": str(var_names[gene]),
                        "is_extra": bool(gene != own[r[0]]),
                        "n_cells": len(r),
                        "n_changed": int((G["t_s"][r, slot] != G["t_o"][r, slot]).sum()),
                        "n_controls": len(cr), "orig_mean": orig.mean(), "imputed_mean": imp.mean(),
                        "control_mean": ctl.mean(), "orig_welch_p": wo, "orig_ks_p": ko,
                        "imputed_welch_p": wi, "imputed_ks_p": ki})
    t = pd.DataFrame(out)
    mc = t["control_mean"].replace(0, np.nan)
    t["orig_ratio"] = t["orig_mean"] / mc
    t["imputed_ratio"] = t["imputed_mean"] / mc
    return t


def summarise_kd(t):
    below_o = t["orig_mean"] < t["control_mean"]
    below_i = t["imputed_mean"] < t["control_mean"]
    kd = (t["orig_welch_p"] < ALPHA) & below_o
    res = {"n_pairs": len(t)}
    for side, below in (("orig", below_o), ("imputed", below_i)):
        for test in ("welch", "ks"):
            p = t[f"{side}_{test}_p"]
            s = p < ALPHA
            res[f"{side}_{test}_p<{ALPHA}"] = int(s.sum())
            res[f"{side}_{test}_p<{ALPHA}_below"] = int((s & below).sum())
            res[f"{side}_{test}_nan"] = int(p.isna().sum())
    res["orig_knockdowns"] = int(kd.sum())
    res["knockdowns_still_welch_below"] = int((kd & (t["imputed_welch_p"] < ALPHA) & below_i).sum())
    res["knockdowns_still_ks_below"] = int((kd & (t["imputed_ks_p"] < ALPHA) & below_i).sum())
    res["orig_ratio_median"] = float(t["orig_ratio"].median())
    res["imputed_ratio_median"] = float(t["imputed_ratio"].median())
    res["imputed_ratio_iqr"] = [float(t["imputed_ratio"].quantile(.25)),
                                float(t["imputed_ratio"].quantile(.75))]
    return res


# ------------------------------------------------------------------------------------ main

def read_alias(a):
    alias = {}
    items = list(a.alias)
    if a.alias_file:
        items += [ln.strip() for ln in Path(a.alias_file).read_text().splitlines() if ln.strip()]
    for item in items:
        for p in filter(None, item.split(",")):
            l, g = p.split("=")
            alias[l.strip()] = g.strip()
    return alias


def run(a, outdir):
    alias = read_alias(a)
    extra = read_extra(a.extra_genes_tsv) if a.extra_genes_tsv else {}
    summary = {"files": {"src": a.src, "out": a.out}, "alias": alias,
               "extra_genes_tsv": ({"path": a.extra_genes_tsv, "md5": hashlib.md5(
                   Path(a.extra_genes_tsv).read_bytes()).hexdigest(),
                   "entries": int(sum(len(v) for v in extra.values()))} if a.extra_genes_tsv
                                   else None)}
    print("\n== (A) files and layout")
    for k, p in (("src", a.src), ("out", a.out)):
        st = os.stat(p)
        summary["files"][f"{k}_size"] = st.st_size
        print(f"  {k}: {p}  {st.st_size:,} B  mtime {time.ctime(st.st_mtime)}")
    left = sorted(str(q) for q in Path(a.out).parent.glob("*")
                  if q.name.endswith((".partial.h5ad", ".lock")))
    check(not left, f"no *.partial.h5ad / lock left next to the output ({left})")
    Ls, Lo = layout(a.src), layout(a.out)
    check_layouts(Ls, Lo)
    n, nvars = Ls["X"]["shape"]

    print("\n== (B) which cells (re-derived)")
    obs_s, obs_o = read(a.src, "obs"), read(a.out, "obs")
    var_s, var_o = read(a.src, "var"), read(a.out, "var")
    own, TG, cat, tname, lab, xcol = derive_targets(obs_s, var_s.index, alias, extra)
    part = obs_s[PART].astype(str).to_numpy()
    sel = (TG >= 0).any(1)
    pairs = pd.Series(1,
                      index=pd.MultiIndex.from_arrays([part[sel], lab[sel]])).groupby(level=[0,
                              1]).size()
    n_genes = len(np.unique(own[sel & (own >= 0)]))
    if extra:
        xg = {g for v in xcol.values() for g in v}
        print(f"  extra genes (--extra-genes-tsv): {sum(len(v) for v in xcol.values())} (label, "
              f"gene) entries, {len(xg)} genes ({len(xg & set(own[own >= 0].tolist()))} also an "
              f"own target), {int(np.isin(lab, list(xcol)).sum()):,} cells; extra_only labels "
              f"{[l for l, c in cat.items() if c == 'extra_only']}")
    cats = pd.Series(cat).value_counts().to_dict()
    cells_by_cat = pd.Series(lab).map(cat).value_counts().to_dict()
    print(f"  labels by category {cats}; cells by category {cells_by_cat}")
    print(f"  selected: {sel.sum():,} cells, {len(pairs):,} pairs, {n_genes:,} target genes")
    summary["selection"] = {"cells": int(sel.sum()), "pairs": int(len(pairs)), "genes": n_genes,
                            "labels_by_category": cats, "cells_by_category": cells_by_cat}
    for k, v, w in (("cells", a.expect_cells, int(sel.sum())),
                    ("pairs", a.expect_pairs, len(pairs)),
                    ("genes", a.expect_genes, n_genes)):
        if v is not None:
            check(w == v, f"selected {k} {w:,} == expected {v:,}")
    null = np.char.startswith(lab.astype(str), NONGENE[0])
    check(not (sel & (null | (lab == CONTROL))).any(), "no control or null-arm cell selected")
    tgt = ~null & (lab != CONTROL)
    gid = (obs_s["gene_transcript"].astype(str).str.extract(r"_(ENSG\d+)$")[0].to_numpy()
           if "gene_transcript" in obs_s else np.full(n, None))
    id2name = (dict(zip(var_s["gene_ids"].astype(str), var_s.index.astype(str)))
               if "gene_ids" in var_s else {})
    pairs_ = pd.DataFrame({"l": lab[tgt], "g": gid[tgt]}).drop_duplicates()
    other = [(l_, g_, id2name[g_]) for l_,
             g_ in zip(pairs_["l"], pairs_["g"]) if g_ in id2name and id2name[g_] != l_]
    check(bool(id2name) and not pairs_["g"].isna().any() and not other,
          f"no target measured under another var name (Ensembl id from gene_transcript; "
          f"{other[:5]})")
    check(not alias, f"no alias given (K562: {alias})")
    # every other measured Ensembl model of a target label's symbol (var gene_symbol_authors ==
    # label, gene_ids != the label's own id) must be imputed with the target; re-derived here from
    # the source file, independently of the scripts that made the extra-genes list
    if "gene_symbol_authors" in var_s and "gene_ids" in var_s and "gene_transcript" in obs_s:
        sym_ = var_s["gene_symbol_authors"].astype(str).to_numpy()
        gid_ = var_s["gene_ids"].astype(str).to_numpy()
        vn_ = var_s.index.astype(str).to_numpy()
        own_id = dict(zip(pairs_["l"], pairs_["g"]))
        by_sym = {}
        for s2, g2, v_ in zip(sym_, gid_, vn_):
            by_sym.setdefault(s2, []).append((g2, v_))
        want = {(l_, v_) for l_, i_ in own_id.items() for g2,
                v_ in by_sym.get(l_, []) if g2 != i_ and v_ != l_}
        listed = {(l_, g_) for l_, gl in extra.items() for g_ in gl}
        check(want <= listed,
              f"every other measured Ensembl model of a target's symbol is an extra gene "
              f"({len(want)} expected: {sorted(want)[:5]}; missing {sorted(want - listed)[:5]})")
        if a.extra_genes_tsv:
            t_ = pd.read_csv(a.extra_genes_tsv, sep="\t", dtype=str, keep_default_na=False)
            if "source" in t_:
                al_ = set(zip(t_.loc[t_["source"] == "own_target_alias", "perturbation"],
                              t_.loc[t_["source"] == "own_target_alias", "gene"]))
                check(al_ == want and set(t_["source"]) <= {"neighbour", "own_target_alias"},
                      f"extra-genes TSV: the own_target_alias rows == the re-derived same-symbol "
                      f"models ({len(al_)})")
        summary["same_symbol_models"] = sorted(want)
    else:
        warn("cannot re-derive same-symbol models (var gene_symbol_authors / gene_ids or obs "
             "gene_transcript missing)")

    print("\n== (E) obs / var / uns")
    check(var_o.index.equals(var_s.index) and var_o.equals(var_s),
          f"var identical ({nvars:,} genes)")
    check(obs_o.index.equals(obs_s.index) and list(obs_o.columns) == list(obs_s.columns),
          "obs names and column order identical")
    diff = [c for c in obs_s.columns if not col_equal(obs_s[c], obs_o[c])]
    check(set(diff) <= {LIBCOL, SHIFT},
          f"obs identical except {LIBCOL}/{SHIFT} (differing: {diff})")
    for c in (LIBCOL, SHIFT):
        check(obs_o[c].dtype == obs_s[c].dtype, f"{c} dtype kept ({obs_o[c].dtype})")
    uns_s, uns_o = read(a.src, "uns"), read(a.out, "uns")
    check(sorted(uns_o) == sorted(list(uns_s) + ["impute_target_genes"]),
          f"uns keys = source + impute_target_genes ({sorted(uns_o)})")
    for key in uns_s:
        check(deep_equal(uns_s[key], uns_o[key]), f"uns[{key!r}] identical to the source")
    r = uns_o.get("impute_target_genes", {})
    lc, al = r.get("library_columns", {}), r.get("alias", {})
    check(r.get("donor_match") == "state" and int(r.get("seed", -1)) == 0
          and int(r.get("k", -1)) == 25
          and int(r.get("n_pcs", -1)) == 10 and r.get("x_convention") == "f64_mul"
          and r.get("control_label") == CONTROL and r.get("partition_column") == PART
          and r.get("perturbation_column") == PERT,
          "uns record: state / seed 0 / k 25 / 10 PCs / f64_mul / columns")
    check(dict(zip(lst(al.get("label")), lst(al.get("gene")))) == alias, f"uns alias == {alias}")
    xr = r.get("extra_genes")
    if extra:
        want = sorted((l, g) for l, gl in extra.items() for g in gl)
        got = sorted(zip(lst((xr or {}).get("label")), lst((xr or {}).get("gene"))))
        check(xr is not None and got == want, f"uns extra_genes == the TSV ({len(want)} entries)")
        check(xr is not None and str(xr.get("tsv_md5")) == summary["extra_genes_tsv"]["md5"],
              "uns extra_genes tsv_md5 == md5 of --extra-genes-tsv (the file the build read)")
        check(xr is not None and sorted(lst(xr.get("extra_only_labels"))) ==
              sorted(l for l, c in cat.items() if c == "extra_only"),
              "uns extra_only_labels == re-derived")
    else:
        check(xr is None,
              "no extra genes in the build (uns has no extra_genes; run with --extra-genes-tsv if "
              "it should)")
    check(lst(lc.get("set_to_rowsum")) == [LIBCOL]
          and lst(lc.get("shifted_by_count_change")) == [SHIFT]
          and lst(lc.get("shifted_by_nnz_change")) == []
          and lst(lc.get("updated_in_this_file")) == [LIBCOL, SHIFT]
          and lst(lc.get("pre_imputation_not_a_model_feature")) == STALE,
          f"library columns: set {LIBCOL}, shifted {SHIFT} (count), no nnz column, stale {STALE}")
    check(sorted(lst(r.get("target_genes"))) == sorted(set(tname.values())),
          f"uns target_genes == re-derived ({len(lst(r.get('target_genes')))})")
    check(sorted(lst(r.get("non_gene_prefixes"))) == sorted(NONGENE), "uns non-gene prefixes")

    print("\n== (C) bitwise row-block comparison (counts and X)")
    G, K = stream_main(a, TG, lab, n, nvars)
    t_s, t_o = G["t_s"], G["t_o"]        # (cells, slots): one slot per imputed gene of the row
    ech = t_s != t_o
    chg = ech.any(1)
    ins, rem = (t_s == 0) & (t_o > 0), (t_s > 0) & (t_o == 0)
    upd = (t_s > 0) & (t_o > 0) & ech
    oslot = (TG == own[:, None]) & (own[:, None] >= 0)
    print(f"  imputed cells {sel.sum():,}; counts changed in {chg.sum():,} cells ({ins.sum():,} "
          f"inserted / {rem.sum():,} removed / {upd.sum():,} updated entries); own target non-zero "
          f"in the source in {100 * (t_s[oslot] > 0).mean() if oslot.any() else 0:.1f}% of cells "
          f"with a measured own target")
    if extra:
        xs = (TG >= 0) & ~oslot
        print(f"  extra-gene entries: {int(xs.sum()):,}, changed {int((ech & xs).sum()):,}")
    check(not (chg & ~sel).any(), "no change outside the selected cells")
    check(not K["nontarget_mismatch_blocks"],
          "untouched cells (controls, NTCelem_* arms, unmeasured) and "
          f"every non-target entry: counts bitwise identical (bad blocks "
          f"{K['nontarget_mismatch_blocks'][:5]})")
    check(not K["xunchanged_mismatch_blocks"],
          f"X rows bitwise identical in all {int((~chg).sum()):,} "
          f"cells whose counts did not change (bad blocks {K['xunchanged_mismatch_blocks'][:5]})")
    check(K["expl0_target"] == 0, "no explicit zero stored at a target entry")
    check(K["multi_target_entries"] == 0, "at most one stored entry per (cell, target)")
    check(K["neg_o"] == 0 and K["zero_o"] == K["zero_s"],
          "output counts >= 0, explicit zeros as source")
    check(K["bad_struct_o"] == 0 and K["bad_struct_s"] == 0, "indices sorted, unique, in range")
    check(K["x_idx_mismatch_o"] == 0 and K["x_idx_mismatch_s"] == 0, "X indices == counts indices")
    check(K["nonfinite_x"] == 0, "output X finite")
    check(K["nnz_delta_mismatch"] == 0 and int(G["nnz_o"].sum() - G["nnz_s"].sum()) ==
          int(ins.sum() - rem.sum()), "row nnz change == inserted - removed")
    check(np.array_equal(G["rs_o"] - G["rs_s"], (t_o - t_s).sum(1)),
          "row sum change == imputed-gene count change")
    h, hs = K["ulp_out"], K["ulp_src"]
    check(K["ulp_out_max"] <= 1, f"changed rows: X == f64_mul of the new counts within 1 ulp "
          f"(bitwise {100 * h[0] / max(h.sum(), 1):.4f}%, ulp 0/1/2/>2 = "
          f"{'/'.join(f'{v:,}' for v in h)})")
    print(f"  (reference) source X vs f64_mul on the same rows: ulp 0/1/2/>2 = "
          f"{'/'.join(f'{v:,}' for v in hs)}")
    check(K["rowsum_dev"] < 1e-4,
          f"changed rows: expm1(X) sums to 1e4 (max rel dev {K['rowsum_dev']:.2e})")
    check(K["n_ratio"] > 0 and K["ratio_dev"] < 1e-5,
          f"changed rows, {K['n_ratio']:,} non-target entries: "
          f"expm1(X_new)/expm1(X_src) == rowsum ratio (max rel dev {K['ratio_dev']:.2e})")

    print("\n== (D) library invariants")
    check(same(obs_o[LIBCOL].to_numpy().astype(np.float64), G["rs_o"].astype(np.float64)) and
          same(obs_s[LIBCOL].to_numpy().astype(np.float64), G["rs_s"].astype(np.float64)),
          f"{LIBCOL} == counts row sum, source and output, every cell")
    gs = obs_s[SHIFT].to_numpy().astype(np.float64) - G["rs_s"]
    go = obs_o[SHIFT].to_numpy().astype(np.float64) - G["rs_o"]
    check(np.array_equal(gs, go) and (gs >= 0).all(),
          f"{SHIFT} - rowsum unchanged and >= 0 (source gap "
          f"min {gs.min():.0f} / median {np.median(gs):.0f} / max {gs.max():.0f})")
    for c in (LIBCOL, SHIFT):
        check(same(obs_s[c].to_numpy()[~chg], obs_o[c].to_numpy()[~chg]),
              f"{c} bitwise unchanged in the {int((~chg).sum()):,} unchanged cells")
    pp = r.get("per_partition", {})
    mine = pd.DataFrame({"imp": pd.Series(part[sel]).value_counts(),
                         "chg": pd.Series(part[chg]).value_counts()}).fillna(0).astype(int)
    theirs = pd.DataFrame({"imp": np.asarray(pp.get("n_cells_imputed", [])),
                           "chg": np.asarray(pp.get("n_cells_changed", []))},
                          index=lst(pp.get("partition")))
    check(mine.sort_index().equals(theirs.sort_index().astype(int)),
          f"uns per-partition imputed/changed cells == re-derived {mine.to_dict('index')}")

    print("\n== (F) sidecars")
    pre = a.sidecar_prefix
    lt = pd.read_csv(f"{pre}_labels.tsv", sep="\t", keep_default_na=False)
    check(dict(zip(lt["label"], lt["category"])) == cat,
          f"labels.tsv: {len(lt):,} labels, categories == re-derived")
    if extra:
        vn_ = var_s.index
        want_x = {l: "+".join(str(vn_[c]) for c in v) for l, v in xcol.items()}
        check("extra_genes" in lt
              and all(e == want_x.get(l, "") for l, e in zip(lt["label"], lt["extra_genes"])),
              "labels.tsv extra_genes == re-derived")
    ce = pd.read_csv(f"{pre}_cells.tsv.gz", sep="\t", keep_default_na=False,
                     dtype={"obs_name": str, "donor": str})
    names_idx = obs_s.index
    vn = var_s.index
    ri = names_idx.get_indexer(ce["obs_name"])
    dr = names_idx.get_indexer(ce["donor"])
    gc = vn.get_indexer(ce["target_gene"].astype(str))
    # expected (row, slot) entries, row-major = sorted by (row, var index)
    er, es = np.nonzero(TG >= 0)
    ok = check((ri >= 0).all() and (gc >= 0).all() and np.array_equal(ri, er)
               and np.array_equal(gc, TG[er, es]),
               f"cells.tsv.gz: {len(ce):,} rows = exactly one per (selected cell, imputed gene), "
               f"in (row, gene) order ({int(sel.sum()):,} cells)")
    if ok:
        check((ce["cell_type"].astype(str).to_numpy() == part[ri]).all()
              and (ce["perturbation"].astype(str).to_numpy() == lab[ri]).all(),
              "cells.tsv.gz: partition and label == re-derived")
        check(np.array_equal(ce["orig_count"].to_numpy(np.int64), t_s[er, es]) and
              np.array_equal(ce["imputed_count"].to_numpy(np.int64), t_o[er, es]),
              "cells.tsv.gz: orig/imputed counts == source/output")
        one = pd.Series(dr).groupby(ri).nunique()
        check((one == 1).all(), "cells.tsv.gz: one donor per cell (all its imputed genes)")
        if check((dr >= 0).all() and (lab[dr] == CONTROL).all() and (part[dr] == part[ri]).all(),
                 f"cells.tsv.gz: every donor is a control of the same partition "
                 f"({len(np.unique(dr)):,} distinct)"):
            dcount = G["ctrl"][G["ctrl_pos"][dr], gc]
            dsum = np.zeros(n, np.int64)   # the donor's counts over the cell's whole imputed set
            np.add.at(dsum, ri, dcount)
            Lc = G["rs_s"][ri] - t_s[ri].sum(1)
            Ld = G["rs_s"][dr] - dsum[ri]
            check(np.array_equal(ce["L_cell"].to_numpy(np.int64), Lc) and
                  np.array_equal(ce["L_donor"].to_numpy(np.int64), Ld),
                  "L_cell / L_donor == libraries excl. every imputed gene of the cell")
            x = dcount * (Lc / Ld)
            res = t_o[er, es] - x
            fl = np.floor(x)
            okr = (np.isclose(t_o[er, es], fl) | np.isclose(t_o[er, es], fl + 1)
                   | (np.abs(res) < 1e-9))
            check(okr.all(),
                  f"imputed = floor/ceil of donor * L_cell / L_donor ({int((~okr).sum())} "
                  f"violations; mean residual {res.mean():+.5f})")
            summary["rounding_mean_residual"] = float(res.mean())
    pt = pd.read_csv(f"{pre}_pairs.tsv", sep="\t", keep_default_na=False)

    print("\n== (G) own-target knockdown")
    t = knockdown_tests(G, TG, own, lab, part, var_s.index)
    t.to_csv(outdir / "redraw_check_pairs_knockdown.csv.gz", index=False, compression="gzip")
    key3 = ["cell_type", "perturbation", "target_gene"]
    pm = pt.set_index(key3)["n_changed"]
    tm = t.set_index(key3)["n_changed"]
    check(len(pt) == len(t) and pm.sort_index().equals(tm.sort_index().astype(pm.dtype)),
          f"pairs.tsv: {len(pt):,} (pair, gene) rows, n_changed per (pair, gene) == re-derived")
    xm = pt.set_index(key3)["target_match"].eq("extra") if "target_match" in pt else None
    check(xm is not None and xm.sort_index().equals(t.set_index(key3)["is_extra"].sort_index()),
          f"pairs.tsv: target_match 'extra' exactly on the {int(t['is_extra'].sum())} extra-gene "
          f"rows")
    tx = t[t["is_extra"]].reset_index(drop=True)
    t = t[~t["is_extra"]].reset_index(drop=True)
    res = summarise_kd(t)
    print("  " + json.dumps(res))
    n_ = max(res["n_pairs"], 1)
    k_ = res["orig_knockdowns"]
    ks_n, w_n = res[f"imputed_ks_p<{ALPHA}"], res[f"imputed_welch_p<{ALPHA}"]
    kd_n = res["knockdowns_still_welch_below"]

    def allowed(frac, m):
        # the percentage rule; with fewer than 20 tests (synthetic data only) one hit is tolerated
        return max(int(np.floor(frac * m)), 1 if m < 20 else 0)
    print("  PASS rule (fixed before running; the real files have >= 400 pairs, so the < "
          "20-test tolerance of one hit never applies there):")
    check(ks_n <= allowed(0.05, n_),
          f"output KS p<0.01 in {ks_n} of {n_} pairs ({100 * ks_n / n_:.2f}%, <= 5%)")
    check(kd_n <= allowed(0.05, k_),
          f"source knockdowns still Welch p<0.01 and below control: {kd_n} of "
          f"{k_} ({100 * kd_n / max(k_, 1):.2f}%, <= 5%)")
    check(w_n <= allowed(0.10, n_),
          f"output Welch p<0.01 in {w_n} of {n_} pairs ({100 * w_n / n_:.2f}%, <= 10%)")
    if w_n / n_ > 0.05:
        warn(f"output Welch p<0.01 in {100 * w_n / n_:.2f}% of pairs (> 5%)")
    check(0.9 <= res["imputed_ratio_median"] <= 1.1,
          f"median output/control mean ratio {res['imputed_ratio_median']:.3f} in [0.9, 1.1]")
    if len(tx):
        rx = summarise_kd(tx)
        print("  extra genes (neighbour co-knockdowns): " + json.dumps(rx))
        nx, kx = max(rx["n_pairs"], 1), rx["orig_knockdowns"]
        print("  same PASS rule on the extra-gene tests (separately from the own-target tests "
              "above):")
        # same message prefixes as the own-target rule
        check(rx[f"imputed_ks_p<{ALPHA}"] <= allowed(0.05, nx), f"output KS p<0.01 in "
              f"{rx[f'imputed_ks_p<{ALPHA}']} of {nx} EXTRA-GENE (pair, gene) tests (<= 5%)")
        check(rx["knockdowns_still_welch_below"] <= allowed(0.05, kx),
              f"source knockdowns still Welch p<0.01 and below control, EXTRA GENES: "
              f"{rx['knockdowns_still_welch_below']} of {kx} (<= 5%)")
        check(rx[f"imputed_welch_p<{ALPHA}"] <= allowed(0.10, nx), f"output Welch p<0.01 in "
              f"{rx[f'imputed_welch_p<{ALPHA}']} of {nx} EXTRA-GENE tests (<= 10%)")
        check(0.9 <= rx["imputed_ratio_median"] <= 1.1 or nx < 20,
              f"extra genes: median output/control mean ratio {rx['imputed_ratio_median']:.3f} in "
              f"[0.9, 1.1] "
              "(not applied below 20 tests)")
        summary["knockdown_extra"] = rx
    summary.update({"counts": {"imputed_cells": int(sel.sum()), "changed_cells": int(chg.sum()),
                               "inserted": int(ins.sum()), "removed": int(rem.sum()),
                               "updated": int(upd.sum())},
                    "x_ulp_out": [int(v) for v in h], "knockdown": res})
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--src", required=True, help="the source file (pairs with at least 76 cells)")
    p.add_argument("--out", required=True, help="its output with the own-target expression redrawn")
    p.add_argument("--sidecar-prefix", required=True)
    p.add_argument("--alias", action="append", default=[])
    p.add_argument("--alias-file", default=None)
    p.add_argument("--extra-genes-tsv", default=None,
                   help="the resolved extra-gene TSV that 05_redraw_own_target.py passed to the "
                        "build")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--block-rows", type=int, default=8192)
    p.add_argument("--expect-cells", type=int)
    p.add_argument("--expect-pairs", type=int)
    p.add_argument("--expect-genes", type=int)
    a = p.parse_args(argv)
    outdir = Path(a.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    res_path = outdir / "redraw_check_summary.json"
    if res_path.exists():
        sys.exit(f"ERROR: {res_path} exists (refusing to overwrite)")
    log(f"own-target redraw check on {os.uname().nodename}, numpy {np.__version__}, "
        f"h5py {h5py.__version__}")
    summary = run(a, outdir)
    summary.update({"fails": FAILS, "warns": WARNS, "verdict": "FAIL" if FAILS else "PASS",
                    "seconds": round(time.time() - T0, 1)})
    with open(res_path, "w") as f:
        json.dump(summary, f, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nredraw check: {len(FAILS)} failed checks, {len(WARNS)} warnings")
    for m in FAILS:
        print(f"  FAILED: {m}")
    for m in WARNS:
        print(f"  WARNING: {m}")
    log(f"VERDICT: {'FAIL' if FAILS else 'PASS'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
