"""Replogle essential: non-targeting elements as perturbations, 1,000 controls, pairs >= 76 cells.

The core non-targeting library elements (one sgID_AB, a dual-sgRNA vector, each) are split into
two halves. The cells of one half form the control pool; each element of the other half is kept
as its own perturbation (NTCelem_<A>_<B>, guide_type 'null_arm'), which should show no effect.
One element per arm, so a guide-level (clonal) effect shows up.
  split            pre-registers the split from the sorted element ids and --seed-split alone: the
                   first n // 2 elements of the permutation are tested (48 of 97); the shipped
                   split is prereg/replogle_essential_element_split.tsv.
  expect-controls  pre-registers the 1,000 kept controls, which build --expect-kept-controls
                   compares with its own draw before any output is renamed.
  build            from the base file of 02_build_h5ad.py and the split TSV (refused unless the
                   split is reproduced exactly): 1,000 controls drawn from the pool cells
                   (--seed-ctrl), every cell of each tested element and every targeting cell, with
                   the base rows unchanged apart from perturbation and guide_type. Rows are copied
                   block by block with h5py (h5_stream.py) and checked on read-back. Writes
                   <stem>_label_input.h5ad (all pairs), <stem>_model_input_before_redraw.h5ad (the
                   pairs with at least --min-cells 76 cells), TSVs of the controls and elements and
                   <stem>_build.json, and refuses to overwrite.

Usage (from the repository root; the stem defaults to replogle_essential):
  python -m data_prep.replogle_essential.03_null_arms_cap_controls split \\
      --obs-pkl <K562_essential.obs.pkl> --out-dir DIR [--stem S] [--seed-split 1]
  python -m data_prep.replogle_essential.03_null_arms_cap_controls build \\
      --base <dir>/replogle_essential_all_cells.h5ad --split-tsv <S>_element_split.tsv [<options>]
  python -m data_prep.replogle_essential.03_null_arms_cap_controls expect-controls \\
      --obs-pkl <K562_essential.obs.pkl> --split-tsv <S>_element_split.tsv --out-dir DIR
"""
import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from data_prep.replogle_essential import h5_stream as Z
from data_prep.replogle_essential.h5_stream import (CSRSource, CSRWriter, create_layers_group, log,
                                                    md5,
                                                    refuse_existing)

CONTROL = "control"
NON_TARGETING = "non-targeting"
NULL_PREFIX = "NTCelem_"
NULL_TYPE = "null_arm"
POOL_ROLE = "control_pool"
NULL_ROLE = "null_arm"
ELEMENT_RE = re.compile(r"^non-targeting_(\d+)\|non-targeting_(\d+)$")
DEFAULT_STEM = "replogle_essential"
SPLIT_COLS = ["element_index", "guide_id", "perm_rank", "role", "perturbation", "n_cells_source"]
META = ("obs", "var", "uns")
MATS = ("X", "layers/counts")
REPORT_MIN = 40   # pertscan --min-cells-per-pert; reported only
CELL_TYPE = "K562"   # 02_build_h5ad.py's single partition
# the kept-controls TSV minus obs_name
KEPT_ID_COLS = ["cell_type", "base_row", "guide_id", "gem_group"]


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def text_md5(s):
    return hashlib.md5(s.encode()).hexdigest()


def null_label(guide_id):
    """'non-targeting_03530|non-targeting_01407' -> 'NTCelem_03530_01407' (strict)."""
    m = ELEMENT_RE.match(str(guide_id))
    if not m:
        fail(f"non-targeting element id {guide_id!r} does not match {ELEMENT_RE.pattern}")
    return f"{NULL_PREFIX}{m.group(1)}_{m.group(2)}"


def derive_split(elements, seed, n_null):
    """perm_rank and role per element (elements sorted, unique). Reads only the ids and the seed."""
    elements = list(elements)
    if elements != sorted(elements) or len(set(elements)) != len(elements):
        fail("elements must be sorted and unique")
    n = len(elements)
    if not 0 < n_null < n:
        fail(f"n_null {n_null} must be in 1..{n - 1}")
    perm = np.random.default_rng(seed).permutation(n)
    rank = np.empty(n, dtype=np.int64)
    rank[perm] = np.arange(n)
    roles = np.where(rank < n_null, NULL_ROLE, POOL_ROLE).astype(object)
    labels = (np.array([null_label(e) if r == NULL_ROLE else CONTROL
                        for e, r in zip(elements, roles)], dtype=object))
    return rank, roles, labels


def expected_counts(pert, guide, null_elements, cap, min_cells):
    """Counts the build will produce, from labels alone (control = 'control')."""
    pert = np.asarray(pert).astype(str)
    guide = np.asarray(guide).astype(str)
    ctrl = pert == CONTROL
    is_null = ctrl & np.isin(guide, list(null_elements))
    n_pool = int((ctrl & ~is_null).sum())
    tg = pd.Series(pert[~ctrl]).value_counts()
    na = pd.Series(guide[is_null]).value_counts()
    kept = min(n_pool, cap)
    return {"cells_source": int(len(pert)), "controls_source": int(ctrl.sum()),
            "null_arm_cells": int(is_null.sum()), "control_pool_cells": n_pool,
            "controls_kept": kept,
            "surplus_pool_cells": n_pool - kept, "targeting_cells": int((~ctrl).sum()),
            "targets": int(len(tg)), "null_arms": int(len(na)),
            "ctrl1000_cells": int((~ctrl).sum()) + kept + int(is_null.sum()),
            "ctrl1000_pairs": int(len(tg) + len(na)),
            f"targets_ge{min_cells}": int((tg >= min_cells).sum()),
            f"null_arms_ge{min_cells}": int((na >= min_cells).sum()),
            f"targets_ge{REPORT_MIN}": int((tg >= REPORT_MIN).sum()),
            f"null_arms_ge{REPORT_MIN}": int((na >= REPORT_MIN).sum()),
            "frozen_cells": kept + int(tg[tg >= min_cells].sum()) + int(na[na >= min_cells].sum()),
            "frozen_pairs": int((tg >= min_cells).sum() + (na >= min_cells).sum()),
            "null_arm_cells_frozen": int(na[na >= min_cells].sum()),
            "null_arm_size_min_median_max": [int(na.min()), float(na.median()), int(na.max())]
            if len(na) else None}


# ------------------------------------------------------------------------------------------- split

def cmd_split(a):
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv, js = out_dir / f"{a.stem}_element_split.tsv", out_dir / f"{a.stem}_element_split.json"
    refuse_existing([tsv, js])
    if bool(a.obs_pkl) == bool(a.base):
        fail("give exactly one of --obs-pkl (deposit obs) and --base (02's h5ad)")
    if a.obs_pkl:
        src = Path(a.obs_pkl).resolve()
        obs = pd.read_pickle(src)
        for c in ("gene", "sgID_AB"):
            if c not in obs:
                fail(f"{src}: no column {c!r}")
        pert = obs["gene"].astype(str).where(obs["gene"].astype(str) != NON_TARGETING,
                                             CONTROL).to_numpy()
        guide = obs["sgID_AB"].astype(str).to_numpy()
        kind = "deposit obs pickle (gene, sgID_AB)"
    else:
        src = Path(a.base).resolve()
        obs = Z.read_part(src, "obs")
        pert = obs["perturbation"].astype(str).to_numpy()
        guide = obs["guide_id"].astype(str).to_numpy()
        kind = "02_build_h5ad.py base (perturbation, guide_id)"
    ctrl = pert == CONTROL
    # ---- the split: sorted element ids + seed, nothing else
    elements = sorted(set(guide[ctrl].tolist()))
    n_null = a.n_null if a.n_null is not None else len(elements) // 2
    rank, roles, labels = derive_split(elements, a.seed_split, n_null)
    # ---- descriptive only, after the split
    if set(guide[ctrl]) & set(guide[~ctrl]):
        fail("a non-targeting element id also labels targeting cells")
    if len(set(labels[roles == NULL_ROLE])) != int((roles == NULL_ROLE).sum()):
        fail("null-arm labels not unique")
    n_cells = pd.Series(guide[ctrl]).value_counts().reindex(elements).to_numpy()
    t = pd.DataFrame({"element_index": np.arange(1, len(elements) + 1), "guide_id": elements,
                      "perm_rank": rank, "role": roles, "perturbation": labels,
                      "n_cells_source": n_cells})
    t.to_csv(tsv, sep="\t", index=False)
    null_el = [e for e, r in zip(elements, roles) if r == NULL_ROLE]
    exp = expected_counts(pert, guide, null_el, a.cap, a.min_cells)
    rec = {"stem": a.stem, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "purpose": "pre-registration of the per-element split of the core non-targeting "
                      "elements: written before any score of this dataset exists",
           "method": "elements = sorted(unique sgID_AB of the core non-targeting cells); perm = "
                     f"numpy.random.default_rng({a.seed_split}).permutation(n); perm_rank[i] = "
                     f"position of element i in perm; role = null_arm if perm_rank < n_null "
                     f"({n_null} = n // 2) else control_pool",
           "independence": "the split function reads only the sorted element ids and the seed (no "
                           "cell count, expression or score); n_cells_source is descriptive, "
                           "computed after the split",
           "seed_split": a.seed_split, "n_elements": len(elements), "n_null_arm": int(n_null),
           "n_control_pool": len(elements) - int(n_null), "null_label": f"{NULL_PREFIX}<A>_<B> for "
           "sgID_AB 'non-targeting_<A>|non-targeting_<B>'; guide_type 'null_arm'",
           "elements_md5": text_md5("\n".join(elements)),
           "source": {"path": str(src), "kind": kind, "md5": md5(src), "n_cells": int(len(pert))},
           "versions": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__,
                        "note": "numpy Generator permutation/choice streams verified identical in "
                                "numpy 1.26.4 and 2.2.6"},
           "tsv": {"name": tsv.name, "md5": md5(tsv)},
           "expected_build": {"cap": a.cap, "seed_ctrl": 0, "min_cells": a.min_cells, **exp}}
    with open(js, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"split of {len(elements)} core non-targeting elements (default_rng({a.seed_split})): "
          f"{n_null} null-arm, {len(elements) - n_null} control-pool")
    print(f"null-arm cells {exp['null_arm_cells']:,} ({exp['null_arms']} arms; >= {a.min_cells}: "
          f"{exp[f'null_arms_ge{a.min_cells}']}; >= {REPORT_MIN}: "
          f"{exp[f'null_arms_ge{REPORT_MIN}']}); control-pool cells {exp['control_pool_cells']:,} "
          f"-> {exp['controls_kept']:,} kept, {exp['surplus_pool_cells']:,} surplus")
    print(f"expected label input {exp['ctrl1000_cells']:,} cells / {exp['ctrl1000_pairs']:,} "
          f"pairs; model input {exp['frozen_cells']:,} cells / {exp['frozen_pairs']:,} pairs")
    print(f"wrote {tsv}  md5 {md5(tsv)}\nwrote {js}  md5 {md5(js)}")
    return 0


def kept_identity_text(tsv_text):
    """The kept-controls TSV without its first column (obs_name), as `cut -f2-` would print it."""
    return ("".join(ln.split("\t", 1)[1] if "\t" in ln else ln
                    for ln in tsv_text.splitlines(keepends=True)))


def cmd_expect_controls(a):
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv, js = (out_dir / f"{a.stem}_expected_kept_controls.tsv",
               out_dir / f"{a.stem}_expected_kept_controls.json")
    refuse_existing([tsv, js])
    split, split_md5 = read_split(Path(a.split_tsv), a.expect_split_md5)
    src = Path(a.obs_pkl).resolve()
    obs = pd.read_pickle(src)
    for c in ("gene", "sgID_AB", "gem_group"):
        if c not in obs:
            fail(f"{src}: no column {c!r}")
    gene = obs["gene"].astype(str).to_numpy()
    guide = obs["sgID_AB"].astype(str).to_numpy()
    ctrl = gene == NON_TARGETING
    elements = sorted(set(guide[ctrl].tolist()))
    if split["guide_id"].tolist() != elements:
        fail("the deposit's control elements != the elements of the pre-registered split")
    pool_el = split.loc[split["role"] == POOL_ROLE, "guide_id"].tolist()
    pool = ctrl & np.isin(guide, pool_el)
    o = pd.DataFrame({"cell_type": np.full(len(obs), CELL_TYPE)})
    # the build's own function and call
    keep, before, after = cap_controls(o, pool, a.cap, a.seed_ctrl)
    rows = np.flatnonzero(keep)
    # 02: gem_group.astype(int).astype(str)
    gem = obs["gem_group"].astype(int).astype(str).to_numpy()
    df = (pd.DataFrame({"cell_type": CELL_TYPE, "base_row": rows, "guide_id": guide[rows],
                        "gem_group": gem[rows]}))
    tsv.write_text(df[KEPT_ID_COLS].to_csv(sep="\t", index=False))
    per_el = pd.Series(guide[rows]).value_counts()
    rec = {"stem": a.stem, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "purpose": "the expected 1,000 kept controls, pre-registered so that the build "
                      "(build --expect-kept-controls) byte-compares its draw against it",
           "method": f"cap_controls(): control-pool cells of the pinned split in file order, numpy "
                     f"default_rng({a.seed_ctrl}).choice(rows, {a.cap}, replace=False), cell type "
                     f"{CELL_TYPE!r}; columns {KEPT_ID_COLS} (= build's "
                     f"_kept_controls.tsv minus obs_name; base_row = deposit row, "
                     "02 keeps every row in order)",
           "produced_by": {"python": platform.python_version(), "numpy": np.__version__,
                           "pandas": pd.__version__,
                           "host": os.uname().nodename},
           "inputs": {str(src): md5(src), str(Path(a.split_tsv).resolve()): split_md5},
           "counts": {"pool_cells": int(pool.sum()), "kept": int(len(rows)),
                      "n_controls_before_after": [before, after],
                      "pool_elements_represented": int(len(per_el)),
                      "per_element_min_median_max": [int(per_el.min()), float(per_el.median()),
                                                     int(per_el.max())]},
           "tsv": {"name": tsv.name, "md5": md5(tsv)}}
    with open(js, "w") as f:
        json.dump(rec, f, indent=1)
    print(f"expected kept controls: {len(rows):,} of {int(pool.sum()):,} pool cells "
          f"(default_rng({a.seed_ctrl})), {len(per_el)} pool elements; numpy {np.__version__}")
    print(f"wrote {tsv}  md5 {md5(tsv)}\nwrote {js}  md5 {md5(js)}")
    return 0


# ------------------------------------------------------------------------------------------- build

def outputs(out_dir, stem):
    return {"label_input": out_dir / f"{stem}_label_input.h5ad",
            "frozen": out_dir / f"{stem}_model_input_before_redraw.h5ad",
            "kept": out_dir / f"{stem}_kept_controls.tsv",
            "surplus": out_dir / f"{stem}_left_out_controls.tsv",
            "arms": out_dir / f"{stem}_element_cells.tsv",
            "elements": out_dir / f"{stem}_elements.tsv",
            "json": out_dir / f"{stem}_build.json"}


def partial(p):
    return p.with_name(p.name[:-len(".h5ad")] + ".partial.h5ad") if p.name.endswith(".h5ad") else \
        p.with_name(p.name + ".partial")


def read_split(path, expect_md5):
    h = md5(path)
    if expect_md5 and h != expect_md5:
        fail(f"{path}: md5 {h} != --expect-split-md5 {expect_md5} (not the pre-registered split)")
    t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if list(t.columns) != SPLIT_COLS:
        fail(f"{path}: columns {list(t.columns)} != {SPLIT_COLS}")
    t["perm_rank"] = t["perm_rank"].astype(np.int64)
    t["element_index"] = t["element_index"].astype(np.int64)
    if not np.array_equal(t["element_index"].to_numpy(), np.arange(1, len(t) + 1)):
        fail(f"{path}: element_index is not 1..n")
    if not set(t["role"]) <= {NULL_ROLE, POOL_ROLE}:
        fail(f"{path}: unknown roles {sorted(set(t['role']))}")
    return t, h


def check_base(obs, var, path):
    if not obs.index.is_unique or not var.index.is_unique:
        fail(f"{path}: obs/var names not unique")
    for c in ("cell_type", "perturbation", "guide_id", "guide_type", "umi_rank_z", "train_split"):
        if c not in obs:
            fail(f"{path}: obs has no column {c!r}")
    pert, gt = obs["perturbation"].astype(str), obs["guide_type"].astype(str)
    if not ((pert == CONTROL) == (gt == NON_TARGETING)).all():
        fail("control label != non-targeting guide_type")
    if pert.str.startswith(NULL_PREFIX).any() or (gt == NULL_TYPE).any():
        fail("the base already holds null-arm labels")
    if pd.Index(var.index).str.startswith(NULL_PREFIX).any():
        fail(f"a var name starts with {NULL_PREFIX!r}")
    if obs["cell_type"].nunique() != 1:
        fail("expected exactly one cell_type (single partition)")
    if not (obs["train_split"].astype(str) == "train").all():
        fail("train_split is not 'train' everywhere")
    z = obs["umi_rank_z"].to_numpy()
    if not (z == 0).all():
        fail("umi_rank_z is not 0 everywhere (the K562 deposit has no guide UMIs; per-label "
             "recomputation would be needed and is not implemented here)")


def cap_controls(obs, pool, cap, seed):
    """The control draw of data_prep/frangieh/02_cap_controls_select_pairs.py: one
    default_rng(seed), cell types in sorted order; candidates = the control-pool rows in file
    order."""
    ct = obs["cell_type"].astype(str).to_numpy()
    keep = np.zeros(len(obs), dtype=bool)
    rng = np.random.default_rng(seed)
    before, after = {}, {}
    for c in sorted(np.unique(ct)):
        idx = np.flatnonzero(pool & (ct == c))
        if len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep[idx] = True
        before[c], after[c] = int((pool & (ct == c)).sum()), len(idx)
    return keep, before, after


def drop_unused(df):
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].cat.remove_unused_categories()
    return df


def copy_rows(base, rows, dest, obs, var, uns, compression, block_rows):
    """dest (partial) = base rows `rows` (sorted) with new metadata; X / counts bytes unchanged."""
    with h5py.File(base, "r") as fb, h5py.File(dest, "w-") as fo:
        srcs = {k: CSRSource(fb[k]) for k in MATS}
        if not np.array_equal(srcs["X"].indptr, srcs["layers/counts"].indptr):
            fail("base: X and counts indptr differ")
        nnz = int(np.diff(srcs["X"].indptr)[rows].sum())
        n_cols = srcs["X"].shape[1]
        idt = Z.index_dtype(nnz, (len(rows), n_cols))
        comp = compression
        if comp == "source":
            comp = "gzip" if fb["X/data"].compression == "gzip" else "none"
        create_layers_group(fo)
        for k in MATS:
            w = CSRWriter(fo, k, n_cols, fb[f"{k}/data"].dtype, idt, comp)
            for sel, nn, ix, dx in srcs[k].selected(rows, block_rows):
                w.append(nn, ix, dx)
            w.close(len(rows))
        Z.write_meta(fo, obs, var, uns, comp)
    return nnz, str(idt), comp


def compare_rows(base, rows, path, block_rows):
    """Every output row byte-identical to its base row (data bytes, index values, row lengths)."""
    with h5py.File(base, "r") as fb, h5py.File(path, "r") as fo:
        for k in MATS:
            s, o = CSRSource(fb[k]), CSRSource(fo[k])
            if o.shape != (len(rows), s.shape[1]) or fo[f"{k}/data"].dtype != fb[f"{k}/data"].dtype:
                fail(f"{path.name}: {k} shape/dtype")
            pos = 0
            for sel, nn, ix, dx in s.selected(rows, block_rows):
                onn, oix, odx = o.block(pos, pos + len(sel))
                if not (np.array_equal(nn, onn)
                        and np.array_equal(ix.astype(np.int64), oix.astype(np.int64))
                        and dx.tobytes() == odx.tobytes()):
                    fail(f"{path.name}: {k} rows {pos}-{pos + len(sel)} differ from the base")
                pos += len(sel)
            if pos != len(rows):
                fail(f"{path.name}: {k} not every row compared")


def deep_equal(x, y):
    if isinstance(x, dict) or isinstance(y, dict):
        return isinstance(x, dict) and isinstance(y, dict) and sorted(x) == sorted(y) and all(
            deep_equal(x[k], y[k]) for k in x)
    if isinstance(x, (np.ndarray, list, tuple)) or isinstance(y, (np.ndarray, list, tuple)):
        x, y = np.asarray(x), np.asarray(y)
        return x.shape == y.shape and all(str(u) == str(v) for u, v in zip(x.ravel(), y.ravel()))
    return x == y


def check_meta(path, b_obs, b_var, b_uns, rows, new_uns_keys, allowed):
    """obs / var / uns of an output vs the base rows; `allowed` = {column: rows that may differ}."""
    o, v, u = (Z.read_part(path, k) for k in META)
    src = b_obs.iloc[rows]
    if not o.index.equals(src.index):
        fail(f"{path.name}: obs_names are not the base rows")
    if list(o.columns) != list(b_obs.columns):
        fail(f"{path.name}: obs columns differ")
    for c in o.columns:
        a_, b_ = o[c], src[c]
        if any(isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object for s in (a_, b_)):
            diff = a_.astype(str).to_numpy() != b_.astype(str).to_numpy()
        else:
            if a_.dtype != b_.dtype:
                fail(f"{path.name}: obs[{c}] dtype {a_.dtype} != base {b_.dtype}")
            av, bv = a_.to_numpy(), b_.to_numpy()
            if av.dtype.kind == "f":
                u_ = np.dtype(f"u{av.dtype.itemsize}")
                av, bv = av.view(u_), bv.view(u_)
            diff = av != bv
        ok = allowed.get(c, np.zeros(len(rows), dtype=bool))
        if (diff & ~ok).any():
            fail(f"{path.name}: obs[{c}] differs from the base in {int((diff & ~ok).sum())} rows "
                 f"where no "
                 "change is allowed")
    if not (v.index.equals(b_var.index) and v.equals(b_var)):
        fail(f"{path.name}: var differs from the base")
    if sorted(u) != sorted(list(b_uns) + list(new_uns_keys)):
        fail(f"{path.name}: uns keys {sorted(u)}")
    for k in b_uns:
        if not deep_equal(u[k], b_uns[k]):
            fail(f"{path.name}: uns[{k!r}] not carried over")
    return o, u


def pair_sizes(obs):
    o = (obs.loc[obs["perturbation"].astype(str) != CONTROL,
                 ["cell_type", "perturbation"]].astype(str))
    return o.groupby(["cell_type", "perturbation"]).size()


def cmd_build(a):
    base = Path(a.base)
    out_dir = Path(a.out_dir) if a.out_dir else base.parent
    if not out_dir.is_dir():
        fail(f"--out-dir {out_dir} does not exist")
    P = outputs(out_dir, a.stem)
    refuse_existing(list(P.values()) + [partial(p) for p in P.values()])
    prov = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "h5py": h5py.__version__, "host": os.uname().nodename, "base": str(base),
            "base_size": base.stat().st_size}
    log(f"build {a.stem}: {json.dumps(prov)}")

    split, split_md5 = read_split(Path(a.split_tsv), a.expect_split_md5)
    split_js = None
    if a.split_json:
        split_js = json.load(open(a.split_json))
        if split_js.get("tsv", {}).get("md5") != split_md5:
            fail(f"{a.split_json}: records tsv md5 {split_js.get('tsv', {}).get('md5')} != "
                 f"{split_md5}")
        if int(split_js.get("seed_split", -1)) != a.seed_split:
            fail(f"--seed-split {a.seed_split} != the pre-registered seed "
                 f"{split_js.get('seed_split')}: refusing")

    b_obs, b_var, b_uns = (Z.read_part(base, k) for k in META)
    check_base(b_obs, b_var, base)
    n = len(b_obs)
    pert = b_obs["perturbation"].astype(str).to_numpy()
    guide = b_obs["guide_id"].astype(str).to_numpy()
    ctrl = pert == CONTROL
    elements = sorted(set(guide[ctrl].tolist()))
    if set(guide[ctrl]) & set(guide[~ctrl]):
        fail("a non-targeting element id also labels targeting cells")
    if split["guide_id"].tolist() != elements:
        fail(f"the base's {len(elements)} control elements != the {len(split)} elements of the "
             f"pre-registered split")
    n_null = int((split["role"] == NULL_ROLE).sum())
    if split_js is not None and (int(split_js.get("n_null_arm", -1)) != n_null
                                 or int(split_js.get("n_elements", -1)) != len(elements)):
        fail(f"null-arm / element counts {n_null} / {len(elements)} != the pre-registered "
             f"{split_js.get('n_null_arm')} / {split_js.get('n_elements')}: refusing")
    rank, roles, labels = derive_split(elements, a.seed_split, n_null)
    if not (np.array_equal(rank, split["perm_rank"].to_numpy())
            and list(roles) == split["role"].tolist()
            and list(labels) == split["perturbation"].tolist()):
        fail(f"the split re-derived with default_rng({a.seed_split}) and n_null {n_null} differs "
             f"from the "
             f"pre-registered {Path(a.split_tsv).name} (wrong seed, or an edited split): refusing")
    log(f"split reproduced: {len(elements)} elements, {n_null} null-arm / {len(elements) - n_null} "
        f"control-pool (default_rng({a.seed_split}); {Path(a.split_tsv).name} md5 {split_md5})")
    null_el = [e for e, r in zip(elements, roles) if r == NULL_ROLE]
    label_of = {e: lb for e, lb, r in zip(elements, labels, roles) if r == NULL_ROLE}
    if set(label_of.values()) & set(pert) or set(label_of.values()) & set(b_var.index):
        fail("a null-arm label collides with an existing perturbation label or var name")
    is_null = ctrl & np.isin(guide, null_el)
    pool = ctrl & ~is_null

    keep, before, after = cap_controls(b_obs, pool, a.cap, a.seed_ctrl)
    surplus = np.flatnonzero(pool & ~keep)
    names = b_obs.index.to_numpy()
    ctn = b_obs["cell_type"].astype(str).to_numpy()
    gem = b_obs["gem_group"].astype(str).to_numpy() if "gem_group" in b_obs else np.full(n, "")

    def cell_table(r):
        return pd.DataFrame({"obs_name": names[r], "cell_type": ctn[r], "base_row": r,
                             "guide_id": guide[r],
                             "gem_group": gem[r]})
    if a.expect_kept_controls:   # before anything is written
        e_path = Path(a.expect_kept_controls)
        if a.expect_kept_controls_md5 and md5(e_path) != a.expect_kept_controls_md5:
            fail(f"{e_path}: md5 {md5(e_path)} != --expect-kept-controls-md5 "
                 f"{a.expect_kept_controls_md5}")
        got_txt = kept_identity_text(cell_table(np.flatnonzero(keep)).to_csv(sep="\t", index=False))
        if got_txt != e_path.read_text():
            fail(f"the {int(keep.sum()):,} kept controls (cell_type, base_row, guide_id, "
                 f"gem_group) differ from the pre-registered {e_path.name}: the control draw is "
                 f"not the expected one (python env?); refusing "
                 "before anything is written")
        log(f"kept controls byte-identical to the pre-registered {e_path.name} (md5 {md5(e_path)}; "
            f"numpy {np.__version__})")
    log(f"controls: {int(ctrl.sum()):,} in {len(elements)} elements -> {int(is_null.sum()):,} "
        f"null-arm cells in {n_null} arms, control pool {before} -> kept {after} "
        f"(default_rng({a.seed_ctrl})); surplus {len(surplus):,}")

    rows1 = np.flatnonzero(~ctrl | keep | is_null)
    o1 = b_obs.iloc[rows1].copy()
    arm1 = is_null[rows1]
    p1 = o1["perturbation"].astype(str).to_numpy().astype(object)
    p1[arm1] = [label_of[g] for g in guide[rows1][arm1]]
    gt1 = o1["guide_type"].astype(str).to_numpy().astype(object)
    gt1[arm1] = NULL_TYPE
    o1["perturbation"] = pd.Categorical(p1)
    o1["guide_type"] = pd.Categorical(gt1)
    drop_unused(o1)
    ctl1 = (o1["perturbation"].astype(str) == CONTROL).to_numpy()
    tgt1 = ~ctl1 & ~arm1
    uns1 = dict(b_uns)
    uns1["ctrl_subsample"] = {
        "seed": a.seed_ctrl, "cap_per_cell_type": a.cap, "control": CONTROL,
        "method": "numpy default_rng(seed).choice without replacement over the CONTROL-POOL "
                  "elements' cells in file order, cell types in sorted order (the call of "
                  "data_prep/frangieh/02_cap_controls_select_pairs.py)",
        "pool_elements": np.asarray([e for e, r in zip(elements, roles)
                                     if r == POOL_ROLE], dtype=object),
        "n_controls_before": before, "n_controls_after": after,
        "surplus_controls": P["surplus"].name}
    uns1["null_arms"] = {
        "seed_split": a.seed_split, "n_elements": len(elements), "n_null_arm_elements": n_null,
        "n_control_pool_elements": len(elements) - n_null, "label_prefix": NULL_PREFIX,
                         "guide_type": NULL_TYPE,
        "method": "per-element null arms: elements = sorted core non-targeting sgID_AB; perm = "
                  "numpy default_rng(seed_split).permutation(n); the n // 2 elements with the "
                  "lowest perm rank are null arms (all their cells, one label per element), the "
                  "rest the control pool",
        "labels": np.asarray([label_of[e] for e in null_el], dtype=object),
        "guide_ids": np.asarray(null_el, dtype=object),
        "split_tsv": Path(a.split_tsv).name, "split_tsv_md5": split_md5,
        "membership": P["arms"].name, "elements_table": P["elements"].name,
        "note": "per-element non-targeting null arms: no target gene, no target "
                "exclusion, no imputation; umi_rank_z is 0 everywhere (no guide UMIs deposited)"}
    log(f"label input: {len(rows1):,} cells ({int(ctl1.sum()):,} controls, {int(arm1.sum()):,} "
        f"null-arm cells, {int(tgt1.sum()):,} targeting)")
    if a.expect_label_input_cells is not None and len(rows1) != a.expect_label_input_cells:
        fail(f"the label input has {len(rows1):,} cells, expected "
             f"{a.expect_label_input_cells:,}")

    n1 = pair_sizes(o1)
    small = n1[n1 < a.min_cells]
    key = pd.MultiIndex.from_frame(o1[["cell_type", "perturbation"]].astype(str))
    keep_f = ctl1 | ~key.isin(small.index)
    rows_f = rows1[keep_f]
    of = drop_unused(o1.iloc[np.flatnonzero(keep_f)].copy())
    of["train_split"] = pd.Categorical(["train"] * len(of))
    is_null_small = small.index.get_level_values(1).str.startswith(NULL_PREFIX)
    nf_pre = n1[n1 >= a.min_cells]
    if a.expect_model_input_cells is not None and len(rows_f) != a.expect_model_input_cells:
        fail(f"the model input would have {len(rows_f):,} cells, expected "
             f"{a.expect_model_input_cells:,}")
    if a.expect_model_input_pairs is not None and len(nf_pre) != a.expect_model_input_pairs:
        fail(f"the model input would have {len(nf_pre):,} pairs, expected "
             f"{a.expect_model_input_pairs:,}")
    if split_js is not None:   # the counts the split recorded from the source obs
        e = split_js["expected_build"]
        got = {"ctrl1000_cells": len(rows1), "frozen_cells": len(rows_f),
               "frozen_pairs": len(nf_pre),
               "null_arm_cells": int(arm1.sum()), "controls_kept": int(ctl1.sum())}
        bad = {k: (v, e.get(k)) for k, v in got.items() if e.get(k) != v}
        if bad and (e.get("cap") == a.cap and e.get("min_cells") == a.min_cells):
            fail(f"counts differ from those the split recorded from the source obs: {bad}")

    nnz1, idt1, comp1 = copy_rows(base, rows1, partial(P["label_input"]), o1, b_var, uns1,
                                  a.compression,
                                  a.block_rows)
    log(f"wrote {partial(P['label_input']).name}: nnz {nnz1:,}, index dtype {idt1}, compression "
        f"{comp1}")
    unsf = dict(uns1)
    unsf["frozen"] = {
        "min_cells": a.min_cells,
        "rule": "drop non-control (cell_type, perturbation) labels with < min_cells cells (targets "
                "and null arms alike); controls kept",
        "dropped_cell_type": np.asarray(small.index.get_level_values(0), dtype=object),
        "dropped_perturbation": np.asarray(small.index.get_level_values(1), dtype=object),
        "dropped_guide_type": np.asarray(np.where(is_null_small, NULL_TYPE, "targeting"),
                                         dtype=object),
        "dropped_n_cells": small.to_numpy().astype(np.int64), "n_dropped_pairs": int(len(small))}
    log(f"frozen{a.min_cells}: dropping {len(small)} pairs ({int(small.sum()):,} cells; "
        f"{int(is_null_small.sum())} null arms); {len(nf_pre):,} pairs kept, {len(rows_f):,} cells")
    nnzf, idtf, compf = copy_rows(base, rows_f, partial(P["frozen"]), of, b_var, unsf,
                                  a.compression,
                                  a.block_rows)
    log(f"wrote {partial(P['frozen']).name}: nnz {nnzf:,}")

    # ---- sidecar TSVs (written as .partial, checked below, renamed together with the h5ads)
    kept_rows = np.flatnonzero(keep)
    arm_rows = np.flatnonzero(is_null)
    armt = pd.DataFrame({"null_arm": [label_of[g]
                                      for g in guide[arm_rows]], "guide_id": guide[arm_rows],
                         "obs_name": names[arm_rows], "base_row": arm_rows,
                         "gem_group": gem[arm_rows]}
                        ).sort_values(["null_arm", "base_row"], kind="stable")
    n_base = pd.Series(guide[ctrl]).value_counts()
    n_c1 = pd.Series(guide[rows1][ctl1 | arm1]).value_counts()
    n_fz = pd.Series(guide[rows_f][
        (of["perturbation"].astype(str) == CONTROL).to_numpy()
        | of["perturbation"].astype(str).str.startswith(NULL_PREFIX).to_numpy()]).value_counts()
    elt = pd.DataFrame({"guide_id": elements, "role": roles, "perturbation": labels,
                        "n_cells_base": n_base.reindex(elements).fillna(0).astype(int).to_numpy(),
                        "n_cells_label_input": n_c1.reindex(elements).fillna(0).astype(
                            int).to_numpy(),
                        "n_cells_model_input": n_fz.reindex(elements).fillna(0).astype(
                            int).to_numpy()})
    tmp = {k: partial(P[k]) for k in ("kept", "surplus", "arms", "elements")}
    cell_table(kept_rows).to_csv(tmp["kept"], sep="\t", index=False)
    cell_table(surplus).to_csv(tmp["surplus"], sep="\t", index=False)
    armt.to_csv(tmp["arms"], sep="\t", index=False)
    elt.to_csv(tmp["elements"], sep="\t", index=False)

    # ---- validation
    log("validating the written files against the base")
    allow1 = {"perturbation": arm1, "guide_type": arm1}
    r1, u1 = (check_meta(partial(P["label_input"]), b_obs, b_var, b_uns, rows1,
                         ["ctrl_subsample", "null_arms"], allow1))
    rp = r1["perturbation"].astype(str).to_numpy()
    rg = r1["guide_type"].astype(str).to_numpy()
    rgi = r1["guide_id"].astype(str).to_numpy()
    if not (np.array_equal(rp[arm1], [label_of[g] for g in rgi[arm1]])
            and (rg[arm1] == NULL_TYPE).all()
            and (rg[~arm1] != NULL_TYPE).all()
            and not np.char.startswith(rp[~arm1].astype(str), NULL_PREFIX).any()):
        fail("label input: null-arm labels / guide_type not as built")
    if not (r1["umi_rank_z"].to_numpy() == 0).all():
        fail("label input: umi_rank_z not 0")
    n_ctrl_out = int((rp == CONTROL).sum())
    if n_ctrl_out != min(int(pool.sum()), a.cap) or int((~ctrl).sum()) != int(tgt1.sum()):
        fail("label input: control cap or targeting cells not as specified")
    if not set(rgi[rp == CONTROL]) <= {e for e, r in zip(elements, roles) if r == POOL_ROLE}:
        fail("label input: a control cell comes from a null-arm element")
    for lb, g in r1.loc[arm1].groupby(rp[arm1], observed=True):
        e = g["guide_id"].astype(str).unique()
        if len(e) != 1 or label_of[e[0]] != lb or not g.index.equals(b_obs.index[guide == e[0]]):
            fail(f"null arm {lb}: not exactly all base cells of its element")
    k2 = pd.read_csv(tmp["kept"], sep="\t", keep_default_na=False, dtype={"obs_name": str})
    s2 = pd.read_csv(tmp["surplus"], sep="\t", keep_default_na=False, dtype={"obs_name": str})
    a2 = pd.read_csv(tmp["arms"], sep="\t", keep_default_na=False, dtype={"obs_name": str})
    if k2["obs_name"].tolist() != r1.index[rp == CONTROL].astype(str).tolist():
        fail("kept-controls TSV != the label input's controls")
    pool_names = names[pool].astype(str)
    if sorted(k2["obs_name"].tolist() + s2["obs_name"].tolist()) != sorted(pool_names.tolist()) \
            or set(k2["obs_name"]) & set(s2["obs_name"]):
        fail("kept + surplus != all control-pool cells (or they overlap)")
    if (sorted(a2["obs_name"].tolist()
               + pool_names.tolist()) != sorted(names[ctrl].astype(str).tolist())):
        fail("null-arm cells + control-pool cells != all base controls")
    if set(a2["obs_name"]) != set(r1.index[arm1].astype(str)) or not a2["obs_name"].is_unique:
        fail("null-arm TSV != the label input's null-arm cells")
    if not (b_obs.loc[a2["obs_name"].to_numpy(), "guide_type"].astype(str) == NON_TARGETING).all():
        fail("a null-arm cell is not a non-targeting cell of the base")
    sizes = a2.groupby("null_arm").size()
    if len(sizes) != n_null:
        fail(f"{len(sizes)} null arms written, {n_null} expected")
    log(f"label input meta OK: {n_ctrl_out} controls (all from control-pool elements), "
        f"{len(sizes)} null arms of {sizes.min()}-{sizes.max()} cells (median "
        f"{sizes.median():g}), {len(s2):,} surplus pool cells")

    allowf = {k_: v[keep_f] for k_, v in allow1.items()}
    allowf["train_split"] = np.ones(len(rows_f), dtype=bool)
    rf, uf = check_meta(partial(P["frozen"]), b_obs, b_var, b_uns, rows_f,
                        ["ctrl_subsample", "null_arms", "frozen"],
                        allowf)
    if not Z.plain(rf.drop(columns="train_split")).equals(
            Z.plain(r1.iloc[np.flatnonzero(keep_f)].drop(columns="train_split"))):
        fail("model input obs != the label input rows")
    nf = pair_sizes(rf)
    if not ((nf >= a.min_cells).all() and nf.equals(n1[n1 >= a.min_cells])):
        fail("model input pairs != label input pairs >= min cells")
    if not ((rf["train_split"].astype(str) == "train").all()
            and rf.index[rf["perturbation"].astype(str) == CONTROL].equals(
                r1.index[rp == CONTROL])):
        fail("frozen: train_split or controls")
    fr = uf["frozen"]
    if list(zip(map(str, fr["dropped_cell_type"]), map(str, fr["dropped_perturbation"]),
                map(int, fr["dropped_n_cells"]))) != [(*k_, int(v)) for k_, v in small.items()]:
        fail("uns['frozen'] does not list the dropped pairs")
    for k_ in ("ctrl_subsample", "null_arms"):
        if not deep_equal(uf[k_], u1[k_]):
            fail(f"model input uns[{k_}] differs from the label input")
    nfz_arms = int(nf.index.get_level_values(1).str.startswith(NULL_PREFIX).sum())
    log(f"frozen meta OK: {len(nf):,} pairs >= {a.min_cells} ({nfz_arms} null arms), {len(small)} "
        f"dropped")

    for p, rows in ((partial(P["label_input"]), rows1), (partial(P["frozen"]), rows_f)):
        compare_rows(base, rows, p, a.block_rows)
        log(f"{p.name}: X and counts of all {len(rows):,} rows byte-identical to their base rows")

    tg = n1[~n1.index.get_level_values(1).str.startswith(NULL_PREFIX)]
    print(f"\nper-pair cells in the label input: targets {len(tg):,} (min/median/max "
          f"{tg.min()}/{tg.median():g}/{tg.max()}; >= {REPORT_MIN}: "
          f"{int((tg >= REPORT_MIN).sum()):,}; >= {a.min_cells}: "
          f"{int((tg >= a.min_cells).sum()):,}); null arms {len(sizes)} (>= {REPORT_MIN}: "
          f"{int((sizes >= REPORT_MIN).sum())}; >= {a.min_cells}: "
          f"{int((sizes >= a.min_cells).sum())}); gem groups per null arm (median) "
          f"{a2.groupby('null_arm')['gem_group'].nunique().median():g}")
    for k_ in ("label_input", "frozen"):
        os.replace(partial(P[k_]), P[k_])
    for k_ in ("kept", "surplus", "arms", "elements"):
        os.replace(tmp[k_], P[k_])
    summary = {"provenance": prov, "seeds": {"split": a.seed_split, "controls": a.seed_ctrl},
               "split": {"tsv": str(a.split_tsv), "md5": split_md5, "n_elements": len(elements),
                         "n_null_arm": n_null, "n_control_pool": len(elements) - n_null},
               "cap": a.cap, "min_cells": a.min_cells, "controls_before_after": [before, after],
               "n_null_arm_cells": int(is_null.sum()), "n_surplus_pool_cells": int(len(surplus)),
               "label_input": {"cells": len(rows1), "pairs": int(len(n1)), "nnz": nnz1,
                            "index_dtype": idt1,
                            "compression": comp1},
               "model_input_before_redraw": {"cells": len(rows_f), "nnz": nnzf,
                                             "pairs": int(len(nf)),
                          "null_arm_pairs": nfz_arms,
                          "dropped_pairs": int(len(small)),
                          "dropped_null_arms": int(is_null_small.sum())},
               "tsv_md5": {P[k_].name: md5(P[k_])
                           for k_ in ("kept", "surplus", "arms", "elements")}}
    with open(P["json"], "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    for k_ in ("kept", "surplus", "arms", "elements", "json"):
        print(f"output md5 {md5(P[k_])}  {P[k_]}")
    for k_ in ("label_input", "frozen"):
        print(f"output       {P[k_]}  {P[k_].stat().st_size:,} B")
    log("done")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="pre-register the element split (obs only)")
    s.add_argument("--obs-pkl", default=None, help="deposit obs pickle (columns gene, sgID_AB)")
    s.add_argument("--base", default=None,
                   help="or: the base h5ad of 02_build_h5ad.py (reads obs only)")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--stem", default=DEFAULT_STEM)
    s.add_argument("--seed-split", type=int, default=1)
    s.add_argument("--n-null", type=int, default=None,
                   help="elements tested as perturbations (default n // 2)")
    s.add_argument("--cap", type=int, default=1000, help="for the expected counts only")
    s.add_argument("--min-cells", type=int, default=76, help="for the expected counts only")
    e = sub.add_parser("expect-controls",
                       help="pre-register the expected 1,000 kept controls (obs only)")
    e.add_argument("--obs-pkl", required=True)
    e.add_argument("--split-tsv", required=True)
    e.add_argument("--expect-split-md5", default=None)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--stem", default=DEFAULT_STEM)
    e.add_argument("--seed-ctrl", type=int, default=0)
    e.add_argument("--cap", type=int, default=1000)
    b = sub.add_parser("build",
                       help="build the file with at most 1,000 controls and the file of the "
                            "pairs with at least 76 cells")
    b.add_argument("--base", required=True)
    b.add_argument("--split-tsv", required=True, help="the pre-registered <stem>_element_split.tsv")
    b.add_argument("--split-json", default=None,
                   help="its JSON: seed and expected counts cross-checked")
    b.add_argument("--expect-split-md5", default=None)
    b.add_argument("--out-dir", default=None)
    b.add_argument("--stem", default=DEFAULT_STEM)
    b.add_argument("--seed-split", type=int, default=1)
    b.add_argument("--seed-ctrl", type=int, default=0)
    b.add_argument("--cap", type=int, default=1000)
    b.add_argument("--min-cells", type=int, default=76)
    b.add_argument("--compression", choices=["source", "gzip", "none"], default="source")
    b.add_argument("--block-rows", type=int, default=32768)
    b.add_argument("--expect-label-input-cells", type=int, default=None)
    b.add_argument("--expect-model-input-cells", type=int, default=None)
    b.add_argument("--expect-model-input-pairs", type=int, default=None)
    b.add_argument("--expect-kept-controls", default=None,
                   help="<stem>_expected_kept_controls.tsv (pre-registered)")
    b.add_argument("--expect-kept-controls-md5", default=None)
    a = ap.parse_args(argv)
    return {"split": cmd_split, "expect-controls": cmd_expect_controls,
            "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
