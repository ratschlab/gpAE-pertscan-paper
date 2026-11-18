"""Replogle genome-wide label input: the cohort, selected from the figshare file by a cell list.

Input: K562_gwps_raw_singlecell_01.h5ad (figshare plus 20029387, file 35775507; size and md5 in
data_prep/inputs.tsv): the authors' 1,989,578 cells x 8,248 genes, X dense float32 raw UMI counts,
obs with gene, gene_id, sgID_AB and gem_group, var indexed by Ensembl id with gene_name.

The code that selected the cohort is not available. The cohort comes from two lists:
  --cells  its cells in order (1,944,563): obs_name, perturbation (the arm label), guide_id,
           gem_group;
  --genes  its genes in order (8,235): var_name, gene_ids, gene_symbol_authors.
The script also applies the known rules and reports whether they give the same cells and labels
(--require-rule-match makes a difference fatal): one arm per target symbol; half of the sorted
non-targeting elements (the first n // 2 of default_rng(1).permutation(n)) tested as
perturbations (NTCelem_<A>_<B>), the rest forming the control pool; 1,000 controls drawn from the
pool with default_rng(0); arms with at least 40 cells; the gene filter of Replogle essential (here
it drops only the 13 MT- genes).

X = float32(log1p(c * (1e4 / L))) over the listed genes, written dense in the order of the cells
list; obs: perturbation, guide_id, gem_group and cell_type 'K562'; var: gene_ids and
gene_symbol_authors. Outputs: --out, <out>.md5 (which step 02 expects) and
<out stem>_selection.json (the checks). Row blocks keep the memory at a few GB.

Usage (from the repository root):
  python -m data_prep.replogle_genome_wide.01_select_cohort \\
      --raw <dir>/K562_gwps_raw_singlecell_01.h5ad --expect-raw-md5 <its md5 in inputs.tsv> \\
      --cells replogle_genome_wide_label_input_cells.tsv.gz \\
      --genes replogle_genome_wide_genes.tsv --out <dir>/replogle_genome_wide_label_input.h5ad
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

try:
    from anndata.io import write_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import write_elem

CONTROL = "control"
NON_TARGETING = "non-targeting"
NULL_PREFIX = "NTCelem_"
CELL_TYPE = "K562"
MIN_ARM_CELLS = 40
N_CONTROLS = 1000
SEED_SPLIT = 1
SEED_CONTROLS = 0
ELEMENT_RE = re.compile(r"^non-targeting_(\d+)\|non-targeting_(\d+)$")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:8.1f}s] {msg}", flush=True)


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def md5_file(path, bs=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def null_label(guide_id):
    m = ELEMENT_RE.match(str(guide_id))
    if not m:
        fail(f"non-targeting element id {guide_id!r} does not match {ELEMENT_RE.pattern}")
    return f"{NULL_PREFIX}{m.group(1)}_{m.group(2)}"


def cohort_by_rule(raw_obs):
    """Arm label of every deposit cell under the cohort rules, and whether the cell is in the
    cohort."""
    gene = raw_obs["gene"].astype(str).to_numpy()
    guide = raw_obs["sgID_AB"].astype(str).to_numpy()
    target = gene != NON_TARGETING
    nt = sorted(set(guide[~target].tolist()))
    perm = np.random.default_rng(SEED_SPLIT).permutation(len(nt))
    nulls = {nt[i] for i in perm[:len(nt) // 2]}
    null_rows = ~target & np.isin(guide, list(nulls))
    pool = ~target & ~null_rows
    controls = np.random.default_rng(SEED_CONTROLS).choice(np.flatnonzero(pool), N_CONTROLS,
                                                           replace=False)
    label = np.where(target, gene, "").astype(object)
    label[null_rows] = [null_label(g) for g in guide[null_rows]]
    label[controls] = CONTROL
    arms = target | null_rows
    sizes = pd.Series(label[arms]).value_counts()
    keep = set(sizes.index[sizes >= MIN_ARM_CELLS])
    in_cohort = arms & pd.Series(label).isin(keep).to_numpy()
    in_cohort[controls] = True
    info = {"non_targeting_elements": len(nt), "elements_tested": len(nulls),
            "control_pool_cells": int(pool.sum()), "target_arms": int((~sizes.index.str.startswith(
                NULL_PREFIX)).sum()),
            "element_arms": int(sizes.index.str.startswith(NULL_PREFIX).sum()),
            "arms_kept": len(keep), "cohort_cells": int(in_cohort.sum())}
    return label, in_cohort, info


def var_names_by_rule(raw_var, target_ids):
    """The var name the Replogle essential build gives each deposit gene (duplicated symbols
    resolved)."""
    sym = raw_var["gene_name"].astype(str).copy()
    dup = sym.duplicated(keep=False)
    for s_ in sorted(set(sym[dup])):
        ids = sym.index[sym == s_]
        owner = [i for i in ids if i in target_ids]
        for i in ids:
            if i not in owner[:1]:
                sym[i] = f"{s_}_{i}"
    return sym


def gem_text(values):
    """gem_group as text, integers without a decimal part (as the Replogle essential build writes
    it)."""
    s = pd.Series(values)
    num = pd.to_numeric(s.astype(str), errors="coerce")
    if num.notna().all() and np.array_equal(num, np.round(num)):
        return num.astype(np.int64).astype(str).to_numpy()
    return s.astype(str).to_numpy()


def strings_to_categoricals(df):
    """String columns with repeated values -> categorical, as AnnData.write_h5ad stores them."""
    for c in df.columns:
        if df[c].dtype == object:
            cat = pd.Categorical(df[c])
            if len(cat.categories) < len(cat):
                df[c] = cat
    return df


def read_rows(X, rows):
    """Rows `rows` (unique, any order) of a dense h5py dataset, in that order."""
    order = np.argsort(rows, kind="stable")
    s = rows[order]
    lo, hi = int(s[0]), int(s[-1]) + 1
    block = X[lo:hi][s - lo] if hi - lo <= 2 * len(s) + 4096 else X[s]
    out = np.empty_like(block)
    out[order] = block
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", required=True, help="K562_gwps_raw_singlecell_01.h5ad")
    ap.add_argument("--expect-raw-md5", default=None, help="refuse unless the deposit has this md5")
    ap.add_argument("--cells", required=True, help="the cohort's cells (TSV, optionally gzip)")
    ap.add_argument("--genes", required=True, help="the cohort's genes (TSV)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-rule-match", action="store_true",
                    help="fail when the rules do not give exactly the listed cells and labels")
    ap.add_argument("--block-rows", type=int, default=8192)
    a = ap.parse_args(argv)
    out = Path(a.out)
    side = {"md5": Path(f"{out}.md5"),
            "json": out.with_name(out.name[:-len(".h5ad")] + "_selection.json"),
            "tmp": out.with_name(out.name[:-len(".h5ad")] + ".partial.h5ad")}
    ex = [str(p) for p in (out, *side.values()) if p.exists()]
    if ex:
        fail("refusing to overwrite existing outputs:\n  " + "\n  ".join(ex))
    rec = {"raw": Path(a.raw).name}
    if a.expect_raw_md5:
        got = md5_file(a.raw)
        if got != a.expect_raw_md5:
            fail(f"{a.raw}: md5 {got} != {a.expect_raw_md5}")
        rec["raw_md5"] = got
        log(f"deposit md5 OK {got}")

    cells = pd.read_csv(a.cells, sep="\t", dtype=str, keep_default_na=False)
    genes = pd.read_csv(a.genes, sep="\t", dtype=str, keep_default_na=False)
    for t, cols, name in ((cells, ["obs_name", "perturbation", "guide_id", "gem_group"], "--cells"),
                          (genes, ["var_name", "gene_ids", "gene_symbol_authors"], "--genes")):
        miss = [c for c in cols if c not in t.columns]
        if miss:
            fail(f"{name}: no column(s) {miss}")
    if cells["obs_name"].duplicated().any() or genes["var_name"].duplicated().any():
        fail("duplicate cells or genes in the lists")

    meta = ad.read_h5ad(a.raw, backed="r")
    raw_obs, raw_var = meta.obs.copy(), meta.var.copy()
    meta.file.close()
    names = pd.Index(raw_obs.index.astype(str))
    if not names.is_unique:
        fail("deposit obs_names are not unique")
    pos = names.get_indexer(cells["obs_name"])
    if (pos < 0).any():
        fail(f"{int((pos < 0).sum()):,} listed cells are not in the deposit, e.g. "
             f"{cells['obs_name'][pos < 0].tolist()[:3]}")
    gcol = pd.Index(raw_var.index.astype(str)).get_indexer(genes["gene_ids"])
    if (gcol < 0).any():
        fail(f"{int((gcol < 0).sum())} listed gene_ids are not deposit genes")
    log(f"deposit: {len(raw_obs):,} cells x {len(raw_var):,} genes; lists: {len(cells):,} cells, "
        f"{len(genes):,} genes")

    # ---- the lists against the deposit
    bad_guide = (int((raw_obs["sgID_AB"].astype(str).to_numpy()[pos]
                      != cells["guide_id"].to_numpy()).sum()))
    bad_gem = (int((gem_text(raw_obs["gem_group"].to_numpy()[pos])
                    != gem_text(cells["gem_group"])).sum()))
    bad_sym = int((raw_var["gene_name"].astype(str).to_numpy()[gcol]
                   != genes["gene_symbol_authors"].to_numpy())
                  .sum())
    if bad_guide or bad_gem or bad_sym:
        fail(f"the lists disagree with the deposit: guide_id in {bad_guide} cells, gem_group in "
             f"{bad_gem} cells, gene symbol in {bad_sym} genes")
    rule_names = var_names_by_rule(raw_var, set(raw_obs["gene_id"].astype(str)))
    rec["genes"] = {"listed": len(genes), "in_deposit_order": bool(np.all(np.diff(gcol) > 0)),
                    "var_name_equals_rule": int((rule_names.to_numpy()[gcol]
                                                 == genes["var_name"].to_numpy()).sum()),
                    "deposit_genes_not_listed": sorted(set(raw_var["gene_name"].astype(str))
                                                       - set(genes["gene_symbol_authors"]))[:50]}

    # ---- the rules against the cell list
    label, in_cohort, info = cohort_by_rule(raw_obs)
    rule_rows = np.flatnonzero(in_cohort)
    same_set = set(rule_rows.tolist()) == set(pos.tolist())
    lab_diff = int((label[pos] != cells["perturbation"].to_numpy()).sum())
    rec["rule"] = {**info, "same_cells": bool(same_set), "label_differences": lab_diff,
                   "listed_cells_not_in_rule_cohort": int((~in_cohort[pos]).sum()),
                   "rule_cells_not_listed": int(len(set(rule_rows.tolist()) - set(pos.tolist()))),
                   "list_in_deposit_order": bool(np.all(np.diff(pos) > 0))}
    agree = same_set and lab_diff == 0
    log(f"rules vs list: {'AGREE' if agree else 'DIFFER'} {json.dumps(rec['rule'])}")
    if not agree and a.require_rule_match:
        fail("the cohort rules do not give the listed cells and labels (--require-rule-match)")

    # ---- X, block by block in list order
    n, m = len(pos), len(gcol)
    with h5py.File(a.raw, "r") as f, h5py.File(side["tmp"], "w-") as g:
        Xs = f["X"]
        if not isinstance(Xs, h5py.Dataset) or Xs.ndim != 2:
            fail("the deposit X is not a dense matrix")
        g.attrs["encoding-type"] = "anndata"
        g.attrs["encoding-version"] = "0.1.0"
        Xo = g.create_dataset("X", shape=(n, m), dtype=np.float32)
        Xo.attrs["encoding-type"] = "array"
        Xo.attrs["encoding-version"] = "0.2.0"
        lib_min, lib_max = np.inf, 0.0
        for o0 in range(0, n, a.block_rows):
            o1 = min(o0 + a.block_rows, n)
            c = read_rows(Xs, pos[o0:o1])[:, gcol].astype(np.float64)
            if not (np.array_equal(c, np.round(c)) and (c >= 0).all()):
                fail(f"rows {o0}-{o1}: counts are not non-negative integers")
            lib = c.sum(axis=1)
            if (lib <= 0).any():
                fail(f"rows {o0}-{o1}: a cell without counts over the listed genes")
            Xo[o0:o1] = np.log1p(c * (1e4 / lib[:, None])).astype(np.float32)
            lib_min, lib_max = min(lib_min, float(lib.min())), max(lib_max, float(lib.max()))
            if (o0 // a.block_rows) % 25 == 0:
                log(f"  X rows {o1:,} / {n:,}")
        obs = pd.DataFrame(index=pd.Index(cells["obs_name"].to_numpy()))
        for col in ("perturbation", "guide_id", "gem_group"):
            obs[col] = pd.Categorical(cells[col].to_numpy())
        obs["cell_type"] = pd.Categorical([CELL_TYPE] * n)
        var = pd.DataFrame({"gene_ids": genes["gene_ids"].to_numpy(),
                            "gene_symbol_authors": genes["gene_symbol_authors"].to_numpy()},
                           index=pd.Index(genes["var_name"].to_numpy()))
        write_elem(g, "obs", strings_to_categoricals(obs))
        write_elem(g, "var", strings_to_categoricals(var))
        for k in ("layers", "obsm", "varm", "obsp", "varp", "uns"):
            write_elem(g, k, {})
    os.replace(side["tmp"], out)
    h = md5_file(out)
    side["md5"].write_text(f"{h}  {out.name}\n")
    pert = cells["perturbation"]
    is_element = pert.str.startswith(NULL_PREFIX)
    rec.update(n_cells=n, n_genes=m, library_min_max=[lib_min, lib_max], output_md5=h,
               labels={"control": int((pert == CONTROL).sum()),
                       "element_arms": int(pert[is_element].nunique()),
                       "target_arms": int(pert[(pert != CONTROL) & ~is_element].nunique())})
    side["json"].write_text(json.dumps(rec, indent=1) + "\n")
    log(f"wrote {out} ({n:,} x {m:,}), md5 {h}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
