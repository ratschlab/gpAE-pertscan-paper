"""Own-target redraw: replace each perturbed cell's own target count by a matched control draw.

The labels exclude each perturbation's own target gene, but its knocked-down expression stays in
the data a model trains on. For every cell whose label (--pert-col) names a measured gene, exactly
or through --alias, that gene's count is redrawn from a control of the same partition
(--partition-col), drawn uniformly among the k controls nearest in expression state (top --n-pcs
PCs of the controls' log1p CP10K over the non-target genes; --donor-match library: nearest in
library size). The new count is the donor's count times L_cell / L_donor (libraries without the
targets), stochastically rounded. The targets of a multi-target label and a label's genes in
--extra-genes-tsv (columns perturbation, gene; e.g. CRISPRi neighbours) share one donor. X is
recomputed for the changed cells (--x-convention, checked against the source X first) and the
library columns of obs are updated. Controls, non-gene arms, cells with an unmeasured target and
all other values are unchanged. The labels are made on the data before the redraw.

Input: a primary h5ad with X and a counts layer, plus optional --derived files (a row subset of the
primary in the same order, same var) that receive the same draws. Outputs in --out-dir (never
overwritten): the redrawn h5ad files and the sidecars <prefix>_pairs.tsv (tests per pair and
target gene), <prefix>_cells.tsv.gz (donor and counts per redrawn entry) and <prefix>_labels.tsv.
All checks run before the outputs get their final names; a failed run leaves *.partial.h5ad files
(a killed one also its lock) that block a re-run until deleted. The matrices are held in memory
(about 215 GB for Shi); --preflight runs the checks that need none, prints the projected peak and
writes nothing. State matching uses an SVD: another BLAS or thread count can swap a near-tied donor.

Usage (from the repository root):
  python data_prep/common/impute_target_genes.py --preset shi --alias Bmal1=Arntl,Bmal2=Arntl2 \\
      --input <dir>/shi_model_input_before_redraw.h5ad --out-name shi_model_input.h5ad \\
      --sidecar-prefix shi_redraw
"""
import argparse
import hashlib
import os
import resource
import shutil
import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

SCALE = 1e4
ALPHA = 0.01
DIAG_PCS = 50   # state PCs of the decoupling diagnostic (capped at n_controls // 10)
CV_FOLDS = 5
# numpy 2.x on macOS Accelerate raises spurious divide/overflow/invalid warnings in float64 matmul;
# the PCA products run under QUIET and their results are asserted finite instead
QUIET = dict(divide="ignore", over="ignore", invalid="ignore")
BLOCK = 8192          # rows per block in the recomputation and comparisons
IO_CHUNK = 1 << 26    # entries per chunk when streaming an h5 array back for comparison
PF_ROWS = 20000       # rows per block in --preflight streaming
X_CONVENTIONS = ("f64_mul", "f32_div_log1p64", "f32_div")

FRANGIEH_NOTE = (
    "obsm['protein_counts'] and obsm['X_umap_authors'] are as deposited and still carry the "
    "knockouts' original signal (CD274/CD44/CD47/CD58/CD59/HLA-A/HLA-E are targets and measured "
    "proteins; B2M loss removes surface HLA; the UMAP was computed on the original expression): do "
    "not use them as model features with this variant")
SHI_NOTE = (
    "obs pct_mt, log_ambient_mse, log_ambient_mse_norm and scDblFinder.score were computed on the "
    "original expression and are left as they are (no model reads them; do not use them as "
    "features with this variant); num_rna_umi and num_genes are shifted by the count change; "
    "umi_rank_z comes from guide UMIs, not expression")

BASE = {"counts_layer": "counts", "multi_sep": "+", "partition_col": None, "pert_col": None,
        "control": None, "non_gene_prefix": [], "lib_col": [], "shift_col": [], "nnz_col": [],
        "stale_col": [], "free_obs_col": [], "guide_type_col": None, "guide_type_control": None,
        "guide_type_non_gene": None, "x_convention": None, "note": ""}
PRESETS = {
    "frangieh": {"partition_col": "cell_type", "pert_col": "perturbation", "control": "control",
                 "non_gene_prefix": ["ONE_NON-GENE_SITE_"], "lib_col": ["ncounts"],
                 "shift_col": ["UMI_count_authors"], "free_obs_col": ["train_split"],
                 "guide_type_col": "guide_type", "guide_type_control": "non-targeting",
                 "guide_type_non_gene": "intergenic", "x_convention": "f64_mul",
                 "note": FRANGIEH_NOTE},
    "shi": {"partition_col": "predicted_group", "pert_col": "gene_target", "control": "Non_target",
            "non_gene_prefix": ["Safe_target_"], "shift_col": ["num_rna_umi"],
            "nnz_col": ["num_genes"],
            "stale_col": ["pct_mt", "log_ambient_mse", "log_ambient_mse_norm", "scDblFinder.score"],
            "x_convention": "f32_div_log1p64", "note": SHI_NOTE},
    "none": {},
}
LIST_KEYS = ("non_gene_prefix", "lib_col", "shift_col", "nnz_col", "stale_col", "free_obs_col")

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s | peak {peak_gb():6.1f} GB] {msg}", flush=True)


def peak_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def read_part(path, key):
    with h5py.File(path, "r") as f:
        return read_elem(f[key])


def plain(df):
    return df.apply(lambda s: s.astype(str) if isinstance(s.dtype, pd.CategoricalDtype) else s)


def method_text(match, n_pcs, s):
    pool = (f"the k same-partition controls nearest in expression state (top {n_pcs} PCs of the "
            "controls' log1p CP10K over the non-target genes, normalised by the non-target "
            "library; squared Euclidean)" if match == "state" else
            "the k same-partition controls closest in library size excluding the target(s)")
    return ("per-cell count-space donor imputation of the cell's own measured target gene(s): "
            "donor "
            f"= uniform draw among {pool} (ties by control file order); value = stochastic "
            f"rounding "
            "of donor count * L_cell / L_donor (libraries excluding the target(s)); X recomputed "
            f"({s.x_convention}) for cells whose counts changed; library columns updated "
            f"(set: {s.lib_col}, shifted by the count change: {s.shift_col}, shifted by the nnz "
            f"change: {s.nnz_col}); controls, non-gene arms and unmeasured-target cells untouched")


# ------------------------------------------------------------------------------------- settings

def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    io = p.add_argument_group("files")
    io.add_argument("--input", required=True, help="primary h5ad (X + a counts layer)")
    io.add_argument("--input-label", default=None, help="name used in the printout (default: stem)")
    io.add_argument("--derived", action="append", default=[],
                    help="row-subset copy of the primary to rebuild from the same imputation "
                         "(repeatable)")
    io.add_argument("--derived-label", action="append", default=[],
                    help="short name per --derived, in order (pair-table columns in_<label>)")
    io.add_argument("--out-dir", default=None, help="default: the primary's directory")
    io.add_argument("--out-suffix", default="_redrawn")
    io.add_argument("--out-name", default=None,
                    help="file name of the primary output (default <primary stem><suffix>.h5ad)")
    io.add_argument("--derived-out-name", action="append", default=[],
                    help="file name of the output of each --derived, in order (default <derived "
                         "stem><suffix>.h5ad)")
    io.add_argument("--sidecar-prefix", default=None,
                    help="stem of the pairs/cells/labels sidecars (default <primary stem><suffix>)")
    io.add_argument("--compression", choices=["source", "none", "gzip"], default="source",
                    help="h5 compression of the outputs: as each source file (default), none, gzip "
                         "4")
    io.add_argument("--preflight", action="store_true",
                    help="run every check that does not need the matrices in memory, write nothing")
    io.add_argument("--report-col", action="append", default=[],
                    help="obs column (e.g. batch, mouse) for a diagnostic: how often the donor "
                         "shares "
                         "the cell's value, vs a random same-partition control (pair-table columns "
                         "same_<col>, same_<col>_random; repeatable; outputs otherwise unchanged)")
    io.add_argument("--mem-budget-gb", type=float, default=None,
                    help="memory available in GB (default: unchecked)")
    ds = p.add_argument_group("dataset (each overrides --preset)")
    ds.add_argument("--preset", choices=sorted(PRESETS), default="none")
    ds.add_argument("--partition-col", default=None, help="cell type / condition column")
    ds.add_argument("--pert-col", default=None, help="perturbation label column")
    ds.add_argument("--control", default=None, help="control label (the donor pool)")
    ds.add_argument("--non-gene-prefix", action="append", default=None,
                    help="label prefix of non-gene arms left untouched (repeatable; '' clears)")
    ds.add_argument("--alias", action="append", default=[],
                    help="LABEL=GENE[,LABEL=GENE...]: a label whose target is measured under "
                         "another symbol (repeatable)")
    ds.add_argument("--extra-genes-tsv", default=None,
                    help="TSV with header columns perturbation, gene: measured genes to impute in "
                         "that label's cells together with its own target(s) (e.g. CRISPRi cis "
                         "co-knockdowns; default: none, outputs unchanged)")
    ds.add_argument("--ignore-case-mismatch", action="store_true",
                    help="leave labels that match a gene only case-insensitively untouched instead "
                         "of failing")
    ds.add_argument("--multi-sep", default=None,
                    help="separator of multi-target labels ('' = none)")
    ds.add_argument("--counts-layer", default=None)
    ds.add_argument("--lib-col", action="append", default=None,
                    help="obs column == counts row sum, set to the new row sum (repeatable)")
    ds.add_argument("--shift-col", action="append", default=None,
                    help="obs total >= row sum, shifted by the count change (repeatable)")
    ds.add_argument("--nnz-col", action="append", default=None,
                    help="obs detected-gene count, shifted by the change in counts > 0 "
                         "(repeatable)")
    ds.add_argument("--stale-col", action="append", default=None,
                    help="expression-derived obs column left as is and documented (repeatable)")
    ds.add_argument("--free-obs-col", action="append", default=None,
                    help="obs column allowed to differ between a derived file and the primary")
    ds.add_argument("--guide-type-col", default=None)
    ds.add_argument("--guide-type-control", default=None)
    ds.add_argument("--guide-type-non-gene", default=None)
    ds.add_argument("--x-convention", choices=X_CONVENTIONS, default=None)
    ds.add_argument("--max-ulp", type=int, default=1,
                    help="max float32 ulps between the X expression and the source X (default 1)")
    ds.add_argument("--note", default=None, help="text recorded in uns (untouched fields)")
    al = p.add_argument_group("algorithm")
    al.add_argument("--donor-match", choices=["state", "library"], default="state")
    al.add_argument("--seed", type=int, default=0)
    al.add_argument("--k", type=int, default=25, help="size of the donor candidate set")
    al.add_argument("--n-pcs", type=int, default=10, help="state PCs used for --donor-match state")
    a = p.parse_args(argv)

    s = argparse.Namespace(**{**BASE, **PRESETS[a.preset]})
    for key in BASE:
        v = getattr(a, key, None)
        if v is None:
            continue
        if key in LIST_KEYS:
            v = [x for x in v if x != ""]
        setattr(s, key, v)
    s.alias = {}
    for item in a.alias:
        for pair in filter(None, item.split(",")):
            if pair.count("=") != 1 or not all(pair.split("=")):
                fail(f"--alias expects LABEL=GENE, got {pair!r}")
            lab, gene = (x.strip() for x in pair.split("="))
            if lab in s.alias and s.alias[lab] != gene:
                fail(f"--alias {lab} given twice with different genes")
            s.alias[lab] = gene
    s.ignore_case_mismatch = a.ignore_case_mismatch
    s.max_ulp = a.max_ulp
    for key in ("partition_col", "pert_col", "control", "x_convention"):
        if not getattr(s, key):
            fail(f"--{key.replace('_', '-')} is required (or use a --preset)")
    gt = (s.guide_type_col, s.guide_type_control, s.guide_type_non_gene)
    if any(gt) and not s.guide_type_col:
        fail("--guide-type-control / --guide-type-non-gene need --guide-type-col")
    if a.k < 1 or a.n_pcs < 1 or not a.out_suffix:
        fail("--k and --n-pcs must be >= 1 and --out-suffix non-empty")
    if a.derived_label and len(a.derived_label) != len(a.derived):
        fail("give one --derived-label per --derived, or none")
    if a.derived_out_name and len(a.derived_out_name) != len(a.derived):
        fail("give one --derived-out-name per --derived, or none")
    used = s.lib_col + s.shift_col + s.nnz_col + s.stale_col
    if len(set(used)) != len(used):
        fail(f"a column is listed under two of --lib-col/--shift-col/--nnz-col/--stale-col: {used}")
    return a, s


def plan_paths(a):
    inputs = [Path(a.input)] + [Path(d) for d in a.derived]
    for q in inputs:
        if q.suffix != ".h5ad":
            fail(f"{q}: expected an .h5ad file")
        if not q.is_file():
            fail(f"{q}: not found")
    if len({q.resolve() for q in inputs}) != len(inputs):
        fail("the same file is given twice")
    labels = [a.input_label or inputs[0].stem] + (a.derived_label or [q.stem for q in inputs[1:]])
    if len(set(labels)) != len(labels) or any(not lb.replace("_", "").isalnum() for lb in labels):
        fail(f"labels must be unique and alphanumeric/underscore: {labels}")
    out_dir = Path(a.out_dir) if a.out_dir else inputs[0].parent
    if not out_dir.is_dir():
        fail(f"--out-dir {out_dir} does not exist")
    names = [a.out_name or f"{inputs[0].stem}{a.out_suffix}.h5ad"]
    names += a.derived_out_name or [f"{q.stem}{a.out_suffix}.h5ad" for q in inputs[1:]]
    if any(not nm.endswith(".h5ad") or Path(nm).name != nm for nm in names):
        fail(f"output names must be file names ending in .h5ad: {names}")
    outs = [out_dir / nm for nm in names]
    partials = [o.with_name(o.name[:-len(".h5ad")] + ".partial.h5ad") for o in outs]
    prefix = a.sidecar_prefix or f"{inputs[0].stem}{a.out_suffix}"
    side = {"tsv": out_dir / f"{prefix}_pairs.tsv", "cells": out_dir / f"{prefix}_cells.tsv.gz",
            "labels": out_dir / f"{prefix}_labels.tsv"}
    lock = out_dir / f"{prefix}.lock"
    every = [*outs, *partials, *side.values()]
    if len({q.resolve() for q in every}) != len(every):
        fail("two outputs share a name (check --derived files and --sidecar-prefix)")
    if {q.resolve() for q in every} & {q.resolve() for q in inputs}:
        fail("an output would overwrite an input")
    return argparse.Namespace(inputs=inputs, labels=labels, out_dir=out_dir, outs=outs,
                              partials=partials, side=side, lock=lock)


# ---------------------------------------------------------------------------------------- inputs

def layout(path, s):
    """On-disk layout of X and the counts layer (dtypes, compression, nnz)."""
    out = {}
    with h5py.File(path, "r") as f:
        for key in ("X", f"layers/{s.counts_layer}"):
            if key not in f:
                continue
            g = f[key]
            if not isinstance(g, h5py.Group) or g.attrs.get("encoding-type") != "csr_matrix":
                fail(f"{path.name}: {key} is not a CSR matrix")
            out[key] = {"shape": tuple(int(v) for v in g.attrs["shape"]),
                        "nnz": int(g["data"].shape[0]), "data": g["data"].dtype,
                        "indices": g["indices"].dtype, "indptr": g["indptr"].dtype,
                        "compression": g["data"].compression,
                        "compression_opts": g["data"].compression_opts}
    if "X" not in out:
        fail(f"{path.name}: no X")
    return out


def describe_layout(name, lay):
    return f"{name}: " + "; ".join(
        f"{k} {v['shape'][0]:,} x {v['shape'][1]:,}, nnz {v['nnz']:,}, data {v['data']}, indices "
        f"{v['indices']}, indptr {v['indptr']}, compression {v['compression']} "
        f"{v['compression_opts'] or ''}".rstrip() for k, v in lay.items())


def row_sums(C, col_mask=None):
    """Exact int64 row sums of CSR C (optionally only over the columns where col_mask),
    block-wise."""
    n = C.shape[0]
    out = np.zeros(n, dtype=np.int64)
    for b0, b1 in blocks(n):
        s0, s1 = C.indptr[b0], C.indptr[b1]
        rr = np.repeat(np.arange(b1 - b0), np.diff(C.indptr[b0:b1 + 1]))
        d = C.data[s0:s1]
        if col_mask is not None:
            m = col_mask[C.indices[s0:s1]]
            rr, d = rr[m], d[m]
        out[b0:b1] = np.bincount(rr, weights=d, minlength=b1 - b0).astype(np.int64)  # < 2^53: exact
    return out


def row_positive(C):
    """Number of stored entries > 0 per row (= detected genes; explicit zeros do not count)."""
    n = C.shape[0]
    out = np.zeros(n, dtype=np.int64)
    for b0, b1 in blocks(n):
        s0, s1 = C.indptr[b0], C.indptr[b1]
        rr = np.repeat(np.arange(b1 - b0), np.diff(C.indptr[b0:b1 + 1]))
        out[b0:b1] = np.bincount(rr[C.data[s0:s1] > 0], minlength=b1 - b0)
    return out


def check_lib_columns(obs, lib, rnnz, s, name):
    """--lib-col == row sum; --shift-col >= row sum, integral; --nnz-col >= detected genes (counts
    > 0 in the row), integral."""
    for col in s.lib_col + s.shift_col + s.nnz_col + s.stale_col:
        if col not in obs:
            fail(f"{name}: obs has no column {col!r}")
    for col in s.lib_col:
        assert np.array_equal(obs[col].to_numpy().astype(np.float64), lib.astype(np.float64)), \
            f"{name}: {col} is not the counts row sum"
    for cols, ref, what in ((s.shift_col, lib, "row sum"), (s.nnz_col, rnnz, "detected genes")):
        for col in cols:
            v = obs[col].to_numpy().astype(np.float64)
            assert np.array_equal(v, np.round(v)), f"{name}: {col} is not integral"
            assert (v >= ref).all(), f"{name}: {col} below the {what} in {(v < ref).sum()} cells"


def check_source(A, name, s):
    """Layout this script relies on; returns (library size, detected genes) from the counts."""
    X = A.X
    assert getattr(X, "format", None) == "csr", f"{name}: expected CSR X"
    assert X.dtype == np.float32, f"{name}: X dtype {X.dtype}"
    assert A.obs_names.is_unique and A.var_names.is_unique, f"{name}: names not unique"
    assert X.has_canonical_format, f"{name}: X indices unsorted or duplicated"
    C = A.layers[s.counts_layer]
    assert getattr(C, "format", None) == "csr", f"{name}: expected CSR counts"
    assert C.dtype.kind in "iu", f"{name}: counts dtype {C.dtype}"
    assert C.has_canonical_format, f"{name}: counts indices unsorted or duplicated"
    assert np.array_equal(C.indptr, X.indptr) and np.array_equal(C.indices, X.indices), \
        f"{name}: X and counts have different sparsity structure"
    assert C.nnz == 0 or C.data.min() >= 0, f"{name}: negative counts"
    lib = row_sums(C)
    rnnz = row_positive(C)
    check_lib_columns(A.obs, lib, rnnz, s, name)
    return lib, rnnz


def check_source_x(A, name):
    """Layout of a derived file without a counts layer."""
    X = A.X
    assert getattr(X, "format", None) == "csr" and X.dtype == np.float32, f"{name}: X"
    assert A.obs_names.is_unique and A.var_names.is_unique, f"{name}: names not unique"
    assert X.has_canonical_format, f"{name}: X indices unsorted or duplicated"


def read_extra(path):
    """--extra-genes-tsv -> {label: [gene, ...]} (file order); strict format checks."""
    try:
        t = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except Exception as e:  # noqa: BLE001 - any read problem is a user error here
        fail(f"--extra-genes-tsv {path}: cannot read ({e})")
    missing = [c for c in ("perturbation", "gene") if c not in t.columns]
    if missing:
        fail(f"--extra-genes-tsv {path}: no column(s) {missing} (header: {list(t.columns)})")
    t = t[["perturbation", "gene"]].apply(lambda c: c.str.strip())
    if (t == "").any().any():
        fail(f"--extra-genes-tsv {path}: empty perturbation or gene in "
             f"{int((t == '').any(axis=1).sum())} rows")
    dup = t.duplicated(keep=False)
    if dup.any():
        fail(f"--extra-genes-tsv {path}: duplicate rows {t[dup].values.tolist()[:10]}")
    out = {}
    for lab, gene in zip(t["perturbation"], t["gene"]):
        out.setdefault(lab, []).append(gene)
    return out


def extra_entries(table):
    """{(label, gene name)} of the --extra-genes-tsv entries, from the label table."""
    if "extra_genes" not in table:
        return set()
    return {(lab, g) for lab,
            e in zip(table["label"], table["extra_genes"]) if e for g in e.split("+")}


def match_targets(obs, var_names, s, extra=None):
    """label -> var indices of its measured targets (plus its --extra-genes-tsv genes), and the
    per-label category table (column extra_genes only when `extra` is given)."""
    genes = pd.Index(var_names)
    labels = obs[s.pert_col].astype(str)
    uniq = sorted(labels.unique())
    if s.control not in uniq:
        fail(f"control label {s.control!r} not in obs[{s.pert_col!r}]")
    if s.control in genes:
        fail(f"the control label {s.control!r} is also a gene name")
    non_gene = {lab for lab in uniq if any(lab.startswith(p) for p in s.non_gene_prefix)}
    bad = sorted(set(genes) & non_gene)
    if bad:
        fail(f"non-gene labels that are gene names: {bad[:10]}")
    bad = [g for g in genes if any(g.startswith(p) for p in s.non_gene_prefix)]
    if bad:
        fail(f"var names starting with a --non-gene-prefix (prefix too broad?): {bad[:10]}")
    if s.guide_type_col:
        if s.guide_type_col not in obs:
            fail(f"obs has no {s.guide_type_col!r}")
        gt = obs[s.guide_type_col].astype(str)
        is_ng = labels.isin(non_gene)
        assert ((gt == s.guide_type_non_gene) == is_ng).all(), \
            f"non-gene labels != {s.guide_type_col} == {s.guide_type_non_gene!r}"
        assert ((gt == s.guide_type_control) == (labels == s.control)).all(), \
            f"control label != {s.guide_type_col} == {s.guide_type_control!r}"
    for lab, gene in s.alias.items():
        if lab not in uniq:
            fail(f"--alias {lab}={gene}: no label {lab!r} in the data")
        if lab in genes:
            fail(f"--alias {lab}={gene}: {lab!r} is itself a gene name (exact match would win)")
        if gene not in genes:
            fail(f"--alias {lab}={gene}: {gene!r} is not a measured gene")
        if lab == s.control or lab in non_gene:
            fail(f"--alias {lab}={gene}: {lab!r} is the control or a non-gene label")
    for lab, gl in (extra or {}).items():
        if lab not in uniq:
            fail(f"--extra-genes-tsv: label {lab!r} is not in the data")
        if lab == s.control or lab in non_gene:
            fail(f"--extra-genes-tsv: label {lab!r} is the control or a non-gene label")
        bad = [g for g in gl if g not in genes]
        if bad:
            fail(f"--extra-genes-tsv: {lab!r}: {bad} not a measured gene (exact var name)")
    sep = s.multi_sep or None
    upper = {}
    for g in genes:
        upper.setdefault(g.upper(), []).append(g)
    tmap, rows = {}, []
    for lab in uniq:
        if lab == s.control or lab in non_gene:
            rows.append((lab, "control" if lab == s.control else "non_gene", "", "")
                        + (("",) if extra is not None else ()))
            continue
        parts = lab.split(sep) if sep else [lab]
        idx, how, miss = set(), set(), []
        for part in parts:
            if part in genes:
                idx.add(int(genes.get_loc(part)))
                how.add("measured")
            elif part in s.alias:
                idx.add(int(genes.get_loc(s.alias[part])))
                how.add("alias")
            elif part.upper() in upper:
                miss.append(f"{part}~{'|'.join(upper[part.upper()])}")
        if miss and not s.ignore_case_mismatch:
            fail(f"label {lab!r} matches gene(s) only case-insensitively ({', '.join(miss)}): add "
                 "--alias LABEL=GENE, or pass --ignore-case-mismatch to leave it untouched")
        xidx = [int(genes.get_loc(g)) for g in (extra or {}).get(lab, [])]
        own = [x for x in xidx if x in idx]
        if own:
            fail(f"--extra-genes-tsv: {lab!r}: {[str(genes[x]) for x in own]} is the label's own "
                 f"target")
        if xidx and miss:
            fail(f"--extra-genes-tsv: {lab!r} has extra genes but matches a gene only "
                 f"case-insensitively")
        if idx:
            cat = "alias" if "alias" in how else "measured"
        else:
            cat = "case_mismatch" if miss else ("extra_only" if xidx else "unmeasured")
        if idx or xidx:
            tmap[lab] = np.array(sorted(idx | set(xidx)), dtype=np.int64)
        row = (lab, cat, "+".join(str(genes[g]) for g in sorted(idx)), ";".join(miss))
        rows.append(row + ("+".join(str(genes[g]) for g in sorted(xidx)),) if extra is not None
                    else row)
    table = pd.DataFrame(rows, columns=["label", "category", "target_genes", "case_mismatch"]
                         + (["extra_genes"] if extra is not None else []))
    multi = [lab for lab in tmap if sep and len(lab.split(sep)) > 1]
    return tmap, table, multi


def label_counts(table, obs, s):
    """Cells per label and partition, joined to the label table."""
    ct = pd.crosstab(obs[s.pert_col].astype(str), obs[s.partition_col].astype(str))
    ct.columns = [f"n_{c}" for c in ct.columns]
    t = table.set_index("label").join(ct)
    t.insert(3, "n_cells", ct.sum(axis=1).reindex(t.index).to_numpy())
    return t.reset_index()


def report_matching(table, multi, s):
    pt = [c for c in table.columns if c.startswith("n_") and c != "n_cells"]
    summ = table.groupby("category")[["n_cells", *pt]].sum()
    summ.insert(0, "labels", table.groupby("category").size())
    print(f"\nlabel matching ({s.pert_col} vs var_names; control {s.control!r}; non-gene prefixes "
          f"{s.non_gene_prefix}; aliases {s.alias or 'none'}):\n{summ.to_string()}")
    al = table[table["category"] == "alias"]
    if len(al):
        print("alias labels imputed at the aliased gene:\n"
              + al[["label", "target_genes", "n_cells"]]
              .to_string(index=False))
    cm = table[table["category"] == "case_mismatch"]
    if len(cm):
        print("left untouched (--ignore-case-mismatch):\n" + cm.to_string(index=False))
    print(f"multi-target ('{s.multi_sep}') labels: {len(multi)}")
    if "extra_genes" in table:
        ent = extra_entries(table)
        xg = {g for _, g in ent}
        own = {g for t in table["target_genes"] for g in t.split("+") if g}
        lab_x = table[table["extra_genes"] != ""]
        print(f"--extra-genes-tsv: {len(ent)} (label, gene) entries over {len(lab_x)} labels "
              f"({int(lab_x['n_cells'].sum()):,} cells), {len(xg)} distinct genes, of which "
              f"{len(xg & own)} are also some label's own target; extra_only labels (own target "
              f"not measured): {list(table.loc[table['category'] == 'extra_only', 'label'])}")


def partition_groups(part, lab):
    """(partition, label) -> rows in file order."""
    g = pd.DataFrame({"p": part, "l": lab}).groupby(["p", "l"], sort=False).indices
    out = {(str(c), str(l)): np.asarray(r, dtype=np.int64) for (c, l), r in g.items()}
    for r in out.values():
        assert np.all(np.diff(r) > 0)
    return out


def check_partitions(groups, tmap, s, k, n_pcs):
    """Every partition with cells to impute needs >= k controls."""
    parts = sorted({c for c, l in groups if l in tmap})
    info = []
    for c in parts:
        n_ctrl = len(groups.get((c, s.control), []))
        n_imp = sum(len(r) for (cc, l), r in groups.items() if cc == c and l in tmap)
        info.append((c, n_ctrl, n_imp))
    bad = [(c, n) for c, n, _ in info if n < k]
    for c, n, m in info:
        print(f"  partition {c!r}: {n} controls (donor pool), {m} cells to impute"
              + ("" if n >= k else f"  <-- fewer than k = {k}"))
    if bad:
        fail(f"partitions with fewer controls than k = {k}: {bad}. Lower --k, or drop the "
             "partition's perturbed cells from the input: they cannot get a k-candidate draw")
    small = [c for c, n, _ in info if n <= n_pcs]
    if small:
        print(f"  note: {small} have <= {n_pcs} controls; the state PCA uses fewer PCs there")


def check_derived_meta(p_obs, p_var, d_obs, d_var, s, name):
    """(0)/(4) metadata: the derived file is a row subset of the primary in the same order."""
    assert d_var.index.equals(p_var.index), f"{name}: var_names differ from the primary (or order)"
    assert plain(d_var).equals(plain(p_var)), f"{name}: var columns differ from the primary"
    idx = p_obs.index.get_indexer(d_obs.index)
    assert (idx >= 0).all(), f"{name}: obs_names are not a subset of the primary"
    assert np.all(np.diff(idx) > 0), f"{name}: rows are not in the primary's order"
    cols = [c for c in d_obs.columns if c not in s.free_obs_col]
    missing = [c for c in cols if c not in p_obs.columns]
    assert not missing, f"{name}: obs columns absent from the primary: {missing}"
    assert plain(d_obs[cols]).equals(plain(p_obs.iloc[idx][cols])), \
        f"{name}: obs differs from the primary rows (outside --free-obs-col {s.free_obs_col})"
    ctrl_p = p_obs.index[(p_obs[s.pert_col].astype(str) == s.control).to_numpy()]
    ctrl_d = d_obs.index[(d_obs[s.pert_col].astype(str) == s.control).to_numpy()]
    assert ctrl_d.equals(ctrl_p), f"{name}: controls != the primary's controls (the donor pool)"
    n_p, n_d = pair_sizes(p_obs, s), pair_sizes(d_obs, s)
    assert n_d.equals(n_p.loc[n_d.index]), f"{name}: keeps partial pairs"
    return idx


def pair_sizes(obs, s):
    o = obs.loc[obs[s.pert_col].astype(str) != s.control, [s.partition_col, s.pert_col]].astype(str)
    return o.groupby([s.partition_col, s.pert_col]).size()


def estimate_peak_gb(lay_p, lay_d, d_identity):
    """Projected peak resident memory (GB) of a full run, from the on-disk layout."""
    x, c = lay_p["X"], lay_p[next(k for k in lay_p if k != "X")]
    n = x["nnz"]
    ib = max(x["indices"].itemsize, c["indices"].itemsize)
    xb, cb = x["data"].itemsize, c["data"].itemsize
    src = n * (xb + cb + 2 * ib)
    stages = {"counts splice": src + n * (cb + 1 + 2 * ib),
              "X splice": src + n * (cb + ib) + n * (2 * xb + 2)}
    hold = n * (cb + ib + xb)
    for name, lay, ident in zip(lay_d, lay_d.values(), d_identity):
        dn = lay["X"]["nnz"]
        has_c = len(lay) > 1
        dsrc = dn * (xb + ib) + (dn * (cb + ib) if has_c else 0)
        sub = 0 if ident else dn * (xb + ib) + (dn * (cb + ib) if has_c else 0)
        stages[f"derived {name}"] = hold + dsrc + sub
    peak = max(stages.values()) * 1.1 + 4e9
    return peak / 1e9, {k: v / 1e9 for k, v in stages.items()}


def mem_budget_gb(a):
    if a.mem_budget_gb:
        return a.mem_budget_gb, "--mem-budget-gb"
    return None, "unknown"


# ------------------------------------------------------------------------------------ imputation

def log_state(C, rows, nt, lib_nt):
    """log1p CP10K over the non-target genes, normalised by the non-target library (dense)."""
    M = C[rows][:, nt].toarray().astype(np.float64)
    return np.log1p(M * (SCALE / lib_nt[rows])[:, None])


def state_basis(C, crow, nt, lib_nt, n_pcs):
    """Control PCA of one partition: centre, loadings, control scores, match/diagnostic PC
    counts."""
    S = log_state(C, crow, nt, lib_nt)
    mu = S.mean(axis=0)
    _, _, Vt = np.linalg.svd(S - mu, full_matrices=False)
    npc = min(n_pcs, Vt.shape[0])
    dpc = max(1, min(DIAG_PCS, Vt.shape[0], len(crow) // 10))
    V = Vt[:max(npc, dpc)].T
    with np.errstate(**QUIET):
        P = (S - mu) @ V
    assert np.isfinite(P).all(), "non-finite control PC scores"
    return {"mu": mu, "V": V, "P": P, "npc": npc, "dpc": dpc}


def control_fit(y, Pd):
    """Cross-validated r of y on [1, Pd] in the controls, and the full-data coefficients."""
    if y.std() == 0:
        return np.nan, None
    A = np.c_[np.ones(len(y)), Pd]
    fold = np.arange(len(y)) % CV_FOLDS
    pcv = np.empty(len(y))
    with np.errstate(**QUIET):
        for f in range(CV_FOLDS):
            tr = fold != f
            pcv[~tr] = A[~tr] @ np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
    assert np.isfinite(pcv).all() and np.isfinite(beta).all(), "non-finite diagnostic fit"
    r = float(np.corrcoef(pcv, y)[0, 1]) if pcv.std() > 0 else np.nan
    return r, beta


def draw(C, groups, lib, lib_nt, tmap, genes, control, seed, k, match="state", n_pcs=10):
    """Donor draws for every (imputed cell, measured target) entry, sorted by (row, gene).

    The random stream: pairs in sorted (partition, label) order, and per pair
    rng.integers(0, k, n) then rng.random((n, |G|)). Also returns the control pools (controls x
    target genes), the target column map and per-partition info.
    ent['state_pred'] / ent['ctrl_state_r'] feed the decoupling diagnostic (computed in both
    modes).
    """
    assert match in ("state", "library")
    col_of = {int(g): t for t, g in enumerate(genes)}
    nt = np.setdiff1d(np.arange(C.shape[1]), genes)
    assert (lib_nt > 0).all(), "a cell has no counts outside the measured target genes"
    pool, info = {}, {}
    rng = np.random.default_rng(seed)
    parts = []
    basis = cur = None
    for c, l in sorted(key for key in groups if key[1] in tmap):
        if c != cur:  # one partition at a time: its control pool and state PCA
            crow = groups.get((c, control), np.zeros(0, dtype=np.int64))
            if len(crow) < k:
                fail(f"partition {c}: {len(crow)} controls < k = {k}")
            # controls x all target genes: small and dense
            pool[c] = (crow, C[crow][:, genes].toarray().astype(np.int64))
            basis = state_basis(C, crow, nt, lib_nt, n_pcs)
            info[c] = {"n_controls": len(crow), "n_pcs": basis["npc"], "diag_pcs": basis["dpc"]}
            fits, cur = {}, c
        rows = groups[(c, l)]
        G = tmap[l]
        crow, cval = pool[c]
        cv = cval[:, [col_of[int(g)] for g in G]]
        old = C[rows][:, G].toarray().astype(np.int64)
        Li = lib[rows] - old.sum(1)
        Lj = lib[crow] - cv.sum(1)
        assert (Lj > 0).all(), f"{c}: a control has no counts outside {l}"
        with np.errstate(**QUIET):
            Q = (log_state(C, rows, nt, lib_nt) - basis["mu"]) @ basis["V"]
        assert np.isfinite(Q).all(), f"{c} {l}: non-finite PC scores"
        if match == "state":
            dist = cdist(Q[:, :basis["npc"]], basis["P"][:, :basis["npc"]], "sqeuclidean")
        else:
            dist = np.abs(Li[:, None] - Lj[None, :])
        nn = np.sort(np.argsort(dist, axis=1, kind="stable")[:, :k], axis=1)  # set, file order
        pick = nn[np.arange(len(rows)), rng.integers(0, k, size=len(rows))]
        # expectation of the imputed CP10K given the candidate set (rounding is unbiased)
        matched = (cv[nn] / lib[crow][nn][:, :, None]).mean(1) * SCALE
        x = cv[pick] * (Li / Lj[pick])[:, None]
        fl = np.floor(x)
        new = (fl + (rng.random(x.shape) < (x - fl))).astype(np.int64)
        # decoupling diagnostic: control fit of each target on the state PCs, applied to the cells
        pred = np.full(old.shape, np.nan)
        rctl = np.full(old.shape, np.nan)
        Ad = np.c_[np.ones(len(rows)), Q[:, :basis["dpc"]]]
        for t, g in enumerate(G):
            if int(g) not in fits:
                y = np.log1p(cval[:, col_of[int(g)]] / lib[crow] * SCALE)
                fits[int(g)] = control_fit(y, basis["P"][:, :basis["dpc"]])
            r, beta = fits[int(g)]
            rctl[:, t] = r
            if beta is not None:
                with np.errstate(**QUIET):
                    pred[:, t] = Ad @ beta
                assert np.isfinite(pred[:, t]).all(), f"{c} {l}: non-finite state prediction"
        m = len(G)
        parts.append(pd.DataFrame({
            "row": np.repeat(rows, m), "gene": np.tile(G, len(rows)), "condition": c, "label": l,
            "old": old.ravel(), "new": new.ravel(), "donor": np.repeat(crow[pick], m),
            "L_cell": np.repeat(Li, m), "L_donor": np.repeat(Lj[pick], m),
            "matched_cp10k": matched.ravel(), "state_pred": pred.ravel(),
            "ctrl_state_r": rctl.ravel()}))
    ent = pd.concat(parts, ignore_index=True).sort_values(["row", "gene"], kind="stable")
    ent = ent.reset_index(drop=True)
    assert not ent.duplicated(["row", "gene"]).any()
    return ent, pool, col_of, info


def locate(M, rows, cols):
    """Position of each (row, col) in M's sorted CSR arrays, and whether it is stored there.

    Vectorised lower-bound binary search within each row (= np.searchsorted(..., 'left') per row).
    """
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    lo = M.indptr[rows].astype(np.int64)
    end = M.indptr[rows + 1].astype(np.int64)
    if M.nnz == 0 or len(rows) == 0:
        return lo, np.zeros(len(rows), dtype=bool)
    hi = end.copy()
    last = M.nnz - 1
    while True:
        act = lo < hi
        if not act.any():
            break
        mid = (lo + hi) // 2
        go = act & (M.indices[np.minimum(mid, last)] < cols)
        lo = np.where(go, mid + 1, lo)
        hi = np.where(act & ~go, mid, hi)
    hit = (lo < end) & (M.indices[np.minimum(lo, last)] == cols)
    return lo, hit


def stored_values(M, pos, hit):
    return np.where(hit, M.data[np.minimum(pos, max(M.nnz - 1, 0))], 0) if M.nnz else \
        np.zeros(len(pos), dtype=M.dtype)


def splice(M, rows, cols, vals, remove, pos, hit, structure=None):
    """Copy of CSR M with entry (rows[t], cols[t]) set to vals[t], or removed where remove[t].

    (rows, cols) are unique and sorted by row, then column; pos/hit come from locate(M, rows, cols).
    Every other stored entry keeps its bytes and its order. `structure` = (indices, indptr) of an
    earlier splice of a matrix with the same sparsity structure and the same edit; it is reused
    (shared, not copied) instead of being rebuilt.
    """
    n = M.shape[0]
    data = M.data.copy()
    upd = hit & ~remove
    data[pos[upd]] = vals[upd]
    keep = np.ones(M.nnz, dtype=bool)
    keep[pos[hit & remove]] = False
    ins = ~hit & ~remove
    if ins.any():
        data = np.insert(data, pos[ins], vals[ins].astype(data.dtype))
        keep = np.insert(keep, pos[ins], True)
    if not keep.all():
        data = data[keep]
    if structure is not None:
        indices, indptr = structure
    else:
        indices = (np.insert(M.indices, pos[ins], cols[ins].astype(M.indices.dtype)) if ins.any()
                   else M.indices.copy())
        if not keep.all():
            indices = indices[keep]
        nnz = (np.diff(M.indptr).astype(np.int64) + np.bincount(rows[ins], minlength=n)
               - np.bincount(rows[hit & remove], minlength=n))
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(nnz, out=indptr[1:])
        if indptr[-1] <= np.iinfo(M.indptr.dtype).max:
            indptr = indptr.astype(M.indptr.dtype)
    del keep
    assert len(data) == len(indices) == indptr[-1]
    return type(M)((data, indices, indptr), shape=M.shape)


def x_values(cdata, nnz, lib, conv):
    """X entries for counts `cdata` of rows with library sizes `lib` (nnz entries each)."""
    if conv == "f64_mul":  # Frangieh 01_build_h5ad.py
        return np.log1p(cdata * np.repeat((SCALE / lib).astype(np.float64), nnz)).astype(np.float32)
    q = cdata.astype(np.float32) / np.repeat(lib.astype(np.float32) / np.float32(SCALE), nnz)
    if conv == "f32_div_log1p64":
        return np.log1p(q.astype(np.float64)).astype(np.float32)
    if conv == "f32_div":
        return np.log1p(q).astype(np.float32)
    raise ValueError(conv)


def blocks(n, size=BLOCK):
    for b0 in range(0, n, size):
        yield b0, min(b0 + size, n)


def recompute_rows(X, C, lib, rows, conv):
    """X rows flagged in `rows` <- x_values of their counts, in place."""
    for b0, b1 in blocks(C.shape[0]):
        m = rows[b0:b1]
        if not m.any():
            continue
        s0, s1 = C.indptr[b0], C.indptr[b1]
        nnz = np.diff(C.indptr[b0:b1 + 1])
        ent = np.repeat(m, nnz)
        X.data[s0:s1][ent] = x_values(C.data[s0:s1][ent], nnz[m], lib[b0:b1][m], conv)


def ulp_diff(a, b):
    return np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))


def formula_ulp(X, C, lib, rows, conv):
    """How closely x_values reproduces the stored X on the flagged rows: (entries, ulp histogram
    0 / 1 / 2 / >2, max ulp)."""
    hist = np.zeros(4, dtype=np.int64)
    worst = 0
    for b0, b1 in blocks(C.shape[0]):
        m = rows[b0:b1]
        if not m.any():
            continue
        s0, s1 = C.indptr[b0], C.indptr[b1]
        nnz = np.diff(C.indptr[b0:b1 + 1])
        ent = np.repeat(m, nnz)
        d = ulp_diff(X.data[s0:s1][ent], x_values(C.data[s0:s1][ent], nnz[m], lib[b0:b1][m], conv))
        hist += np.bincount(np.minimum(d, 3), minlength=4)
        worst = max(worst, int(d.max()) if len(d) else 0)
    return int(hist.sum()), hist, worst


def row_digests(M, rows):
    """blake2b of each listed row's stored values and column indices."""
    out = np.empty(len(rows), dtype="S16")
    for t, r in enumerate(rows.tolist()):
        s0, s1 = int(M.indptr[r]), int(M.indptr[r + 1])
        h = hashlib.blake2b(M.data[s0:s1].tobytes(), digest_size=16)
        h.update(M.indices[s0:s1].astype(np.int64).tobytes())
        out[t] = h.digest()
    return out


# ---------------------------------------------------------------------------------------- checks

def compare_entries(src, new, excl=None, skip=None, what=""):
    """Bitwise equality of two CSR matrices on every stored entry, except the entries
    (row, excl[row, t]) and except whole rows flagged in `skip`. Runs in row blocks."""
    assert new.shape == src.shape and new.dtype == src.dtype, f"{what}: shape/dtype differ"
    for b0, b1 in blocks(src.shape[0]):
        sides = []
        for M in (src, new):
            s0, s1 = M.indptr[b0], M.indptr[b1]
            nnz = np.diff(M.indptr[b0:b1 + 1])
            ix, dx = M.indices[s0:s1], M.data[s0:s1]
            if excl is None and skip is None:
                sides.append((nnz, ix, dx))
                continue
            rr = np.repeat(np.arange(b1 - b0), nnz)
            drop = skip[b0:b1][rr] if skip is not None else np.zeros(len(ix), dtype=bool)
            if excl is not None:
                for t in range(excl.shape[1]):
                    drop |= ix == excl[b0:b1, t][rr]
            keep = ~drop
            sides.append((np.bincount(rr[keep], minlength=b1 - b0), ix[keep], dx[keep]))
        (ns, is_, ds), (nn, in_, dn) = sides
        assert (np.array_equal(ns, nn) and np.array_equal(is_, in_)
                and ds.tobytes() == dn.tobytes()), \
            f"{what}: rows {b0}-{b1} differ outside the imputed entries"


def check_row_sums(X, rows, what=""):
    """(2) expm1(X) of every flagged row sums to 1e4."""
    worst = 0.0
    for b0, b1 in blocks(X.shape[0]):
        m = rows[b0:b1]
        if not m.any():
            continue
        s0, s1 = X.indptr[b0], X.indptr[b1]
        nnz = np.diff(X.indptr[b0:b1 + 1])
        rr = np.repeat(np.arange(b1 - b0), nnz)
        s = np.bincount(rr, weights=np.expm1(X.data[s0:s1].astype(np.float64)), minlength=b1 - b0)
        assert np.allclose(s[m], SCALE, rtol=1e-4), f"{what}: expm1(X) row sums != 1e4"
        worst = max(worst, float(np.abs(s[m] / SCALE - 1).max()))
    return worst


def same_array(a, b):
    """Value equality of two 1-D arrays, bitwise for floats, in chunks (bounded temporaries)."""
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        if a.dtype != b.dtype:
            return False
        u = np.dtype(f"u{a.dtype.itemsize}")
        a, b = a.view(u), b.view(u)
    return all(np.array_equal(a[i:i + IO_CHUNK], b[i:i + IO_CHUNK])
               for i in range(0, len(a), IO_CHUNK))


def check_imputed(Cs, Xs, Cn, Xn, lib_new, ent, excl, imputed, changed, what):
    """(1) and (2) for one source/output pair (ent rows indexed in this file's row space).
    Cs/Cn None: the file has no counts layer; Cn_struct then gives the expected structure."""
    if Cs is not None:
        compare_entries(Cs, Cn, excl=excl, what=f"{what} counts")
    compare_entries(Xs, Xn, skip=changed, what=f"{what} X")
    assert np.isfinite(Xn.data).all(), f"{what}: non-finite X (a row was not recomputed)"
    if Cn is not None:
        assert Cn.dtype == Cs.dtype and (Cn.nnz == 0 or Cn.data.min() >= 0), f"{what}: counts"
        assert (same_array(Cn.indptr, Xn.indptr) and same_array(Cn.indices, Xn.indices)), \
            f"{what}: X and counts structure differ"
        rows, genes, new = (ent[c].to_numpy() for c in ("row", "gene", "new"))
        pos, hit = locate(Cn, rows, genes)
        assert np.array_equal(stored_values(Cn, pos, hit),
                              new), f"{what}: imputed values not stored"
        ch = (ent["new"] != ent["old"]).to_numpy()
        assert not (hit & (new == 0)
                    & ch).any(), f"{what}: explicit zero stored at an imputed entry"
        assert np.array_equal(row_sums(Cn), lib_new), f"{what}: library size != counts row sums"
    return check_row_sums(Xn, imputed, what)


def apply_totals(obs, lib_old, lib_new, nnz_old, nnz_new, s, what):
    """--lib-col <- new row sums; --shift-col / --nnz-col shifted so col - (row sum / genes > 0) is
    unchanged for every cell. Each column keeps its dtype (asserted exact)."""
    changed = []
    for col in s.lib_col:
        if col in obs:
            dt = obs[col].dtype
            v = lib_new.astype(dt)
            assert np.array_equal(v.astype(np.float64),
                                  lib_new.astype(np.float64)), f"{what}: {col}"
            obs[col] = v
            changed.append(col)
    for cols, old, new in ((s.shift_col, lib_old, lib_new), (s.nnz_col, nnz_old, nnz_new)):
        for col in cols:
            if col not in obs:
                continue
            v0 = obs[col].to_numpy()
            gap = v0.astype(np.float64) - old.astype(np.float64)
            v1 = (v0.astype(np.float64) + (new - old).astype(np.float64)).astype(v0.dtype)
            assert np.array_equal(v1.astype(np.float64) - new.astype(np.float64), gap) and \
                (gap >= 0).all(), f"{what}: {col} - its reference changed"
            obs[col] = v1
            changed.append(col)
    return changed


def check_written(path, mats, obs):
    """(5) the file on disk holds exactly the checked matrices and obs (streamed with h5py)."""
    with h5py.File(path, "r") as f:
        for key, M in mats:
            if M is None:
                assert key not in f, f"{path.name}: unexpected {key}"
                continue
            g = f[key]
            assert g.attrs["encoding-type"] == "csr_matrix", f"{path.name}: {key} not CSR"
            assert tuple(int(v) for v in g.attrs["shape"]) == M.shape, f"{path.name}: {key} shape"
            assert g["data"].dtype == M.data.dtype, f"{path.name}: {key} data dtype"
            for part in ("data", "indices", "indptr"):
                arr, d = getattr(M, part), g[part]
                assert d.shape == arr.shape, f"{path.name}: {key}/{part} length"
                for i in range(0, len(arr), IO_CHUNK):
                    assert same_array(d[i:i + IO_CHUNK], arr[i:i + IO_CHUNK]), \
                        f"{path.name}: {key}/{part} not as written (entries from {i})"
        R = read_elem(f["obs"])
    assert R.index.equals(obs.index) and list(R.columns) == list(obs.columns), \
        f"{path.name}: obs names/columns not as written"
    for col in obs.columns:
        a, b = R[col], obs[col]
        if any(isinstance(v.dtype, pd.CategoricalDtype) or v.dtype == object for v in (a, b)):
            ok = a.astype(str).equals(b.astype(str))
        else:
            ok = a.dtype == b.dtype and same_array(a.to_numpy(), b.to_numpy())
        assert ok, f"{path.name}: obs[{col!r}] not as written"


def write_h5ad(A, path, src_lay, mode):
    """--compression: 'source' = as the source file's X (Frangieh gzip 4, Shi none)."""
    if mode == "source":
        comp, opts = src_lay["X"]["compression"], src_lay["X"]["compression_opts"]
    else:
        comp, opts = (None, None) if mode == "none" else ("gzip", 4)
    A.write_h5ad(path, compression=comp, compression_opts=opts)


# ------------------------------------------------------------------------------------ statistics

def pvals(a, b):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        w = stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 else np.nan
        ks = stats.ks_2samp(a, b).pvalue
    return float(w), float(ks)


def decoupling(r_ctrl, n_ctrl, pred, y):
    """r_imp = corr(prediction, imputed log1p CP10K); Fisher-z test of r_ctrl == r_imp."""
    if not np.isfinite(r_ctrl) or len(y) < 4 or y.std() == 0 or pred.std() == 0:
        return np.nan, np.nan, np.nan
    r_imp = float(np.corrcoef(pred, y)[0, 1])
    clip = lambda r: np.clip(r, -0.999999, 0.999999)
    z = (np.arctanh(clip(r_ctrl)) - np.arctanh(clip(r_imp))) / np.sqrt(
        1 / (n_ctrl - 3) + 1 / (len(y) - 3))
    return r_imp, float(z), float(2 * stats.norm.sf(abs(z)))


def pair_table(ent, pool, col_of, lib, lib_new, var_names):
    """(3) per (partition, label, target gene): target-gene CP10K, original / imputed vs
    controls."""
    out = []
    for (c, l, g), e in ent.groupby(["condition", "label", "gene"], sort=True):
        crow, cval = pool[c]
        r = e["row"].to_numpy()
        orig = e["old"].to_numpy() / lib[r] * SCALE
        imp = e["new"].to_numpy() / lib_new[r] * SCALE
        ctl = cval[:, col_of[int(g)]] / lib[crow] * SCALE
        mo, mi, mc = orig.mean(), imp.mean(), ctl.mean()
        wo, ko = pvals(orig, ctl)
        wi, ki = pvals(imp, ctl)
        r_ctrl = float(e["ctrl_state_r"].iloc[0])
        r_imp, dz, dp = decoupling(r_ctrl, len(crow), e["state_pred"].to_numpy(), np.log1p(imp))
        out.append({"cell_type": c, "perturbation": l, "target_gene": str(var_names[g]),
                    "n_cells": len(r), "n_changed": int((e["new"] != e["old"]).sum()),
                    "n_controls": len(crow), "n_distinct_donors": int(e["donor"].nunique()),
                    "median_abs_log_lib_ratio": float(np.median(np.abs(np.log(
                        e["L_cell"].to_numpy() / e["L_donor"].to_numpy())))),
                    "orig_mean_cp10k": mo, "imputed_mean_cp10k": mi,
                    "control_mean_cp10k": mc,
                    "matched_control_mean_cp10k": float(e["matched_cp10k"].mean()),
                    "orig_mean_ratio": mo / mc if mc > 0 else np.nan,
                    "imputed_mean_ratio": mi / mc if mc > 0 else np.nan,
                    "orig_frac_zero": float((orig == 0).mean()),
                    "imputed_frac_zero": float((imp == 0).mean()),
                    "control_frac_zero": float((ctl == 0).mean()),
                    "orig_welch_p": wo, "imputed_welch_p": wi, "orig_ks_p": ko, "imputed_ks_p": ki,
                    "ctrl_state_r": r_ctrl, "imputed_state_r": r_imp, "decoupling_z": dz,
                    "decoupling_p": dp})
    return pd.DataFrame(out)


def summarise(tab, title):
    n = len(tab)
    if n == 0:
        print(f"\n{title}: no pairs")
        return

    def sig(col):
        s = int((tab[col] < ALPHA).sum())
        return f"{s} ({100 * s / n:.1f}%)"

    kd = ((tab["orig_welch_p"] < ALPHA) & (tab["orig_mean_cp10k"] < tab["control_mean_cp10k"]))
    still = kd & (tab["imputed_welch_p"] < ALPHA)
    print(f"\n{title}: {n} (pair, target gene) tests of the target-gene CP10K against the same "
          f"partition's controls, p < {ALPHA}")
    print(f"  original: Welch {sig('orig_welch_p')} [{int(kd.sum())} knockdowns, mean below "
          f"control], KS {sig('orig_ks_p')}; median mean ratio "
          f"{tab['orig_mean_ratio'].median():.3f}")
    print(f"  imputed : Welch {sig('imputed_welch_p')}, KS {sig('imputed_ks_p')}; median mean "
          f"ratio {tab['imputed_mean_ratio'].median():.3f} (IQR "
          f"{tab['imputed_mean_ratio'].quantile(.25):.3f}-"
          f"{tab['imputed_mean_ratio'].quantile(.75):.3f}); expected under the null about "
          f"{ALPHA * n:.1f} ({100 * ALPHA:.0f}%) or fewer")
    print(f"  of the {int(kd.sum())} significant original knockdowns, {int(still.sum())} stay "
          f"significant (Welch) after imputation")
    print(f"  imputed mean / candidate-set control expectation: median "
          f"{(tab['imputed_mean_cp10k'] / tab['matched_control_mean_cp10k']).median():.3f}; "
          f"median |log(L_cell / L_donor)| {tab['median_abs_log_lib_ratio'].median():.3f}")
    dec = tab["decoupling_p"] < ALPHA
    print(f"  target-vs-state decoupling (control r vs imputed r, Fisher z): {sig('decoupling_p')} "
          f"[{int((dec & kd).sum())} of the {int(kd.sum())} knockdown pairs]; median control r "
          f"{tab['ctrl_state_r'].median():.2f}, imputed r {tab['imputed_state_r'].median():.2f}")
    hits = tab[(tab["imputed_welch_p"] < ALPHA) | (tab["imputed_ks_p"] < ALPHA)]
    if len(hits):
        print("  significant after imputation (Welch is anti-conservative for very small or "
              "near-all-zero pairs and for skewed targets whose control tail the pair's draws "
              "miss; KS is the robust readout):")
        print(hits[["cell_type", "perturbation", "target_gene", "n_cells", "n_changed",
                    "imputed_mean_cp10k", "matched_control_mean_cp10k", "control_mean_cp10k",
                    "imputed_welch_p", "imputed_ks_p"]].head(15).to_string(
                        index=False, float_format=lambda v: f"{v:.3g}"))
    n_nan = int(tab["imputed_welch_p"].isna().sum())
    if n_nan:
        print(f"  ({n_nan} imputed Welch tests undefined: constant samples)")


def strata_report(ent, obs, groups, control, cols):
    """Per (partition, label): fraction of cells whose donor shares the cell's value of each column,
    and the same fraction for a uniformly random same-partition control."""
    cells = ent.drop_duplicates("row")
    out = {}
    for col in cols:
        v = obs[col].astype(str).to_numpy()
        same = v[cells["row"].to_numpy()] == v[cells["donor"].to_numpy()]
        rand = np.empty(len(cells))
        for c in cells["condition"].unique():
            crow = groups[(c, control)]
            freq = pd.Series(v[crow]).value_counts(normalize=True)
            m = (cells["condition"] == c).to_numpy()
            rand[m] = freq.reindex(v[cells["row"].to_numpy()[m]]).fillna(0).to_numpy()
        d = pd.DataFrame({"cell_type": cells["condition"].to_numpy(),
                          "perturbation": cells["label"].to_numpy(), "s": same, "r": rand})
        g = d.groupby(["cell_type", "perturbation"])[["s", "r"]].mean()
        out[f"same_{col}"], out[f"same_{col}_random"] = g["s"], g["r"]
        print(f"  donor shares the cell's {col}: {100 * same.mean():.1f}% of imputed cells "
              f"(random same-partition control: {100 * rand.mean():.1f}%); per pair median "
              f"{100 * g['s'].median():.1f}% vs {100 * g['r'].median():.1f}%")
    return pd.DataFrame(out)


def cells_table(ent, obs):
    return pd.DataFrame({
        "obs_name": obs.index[ent["row"].to_numpy()].astype(str),
        "cell_type": ent["condition"].to_numpy(), "perturbation": ent["label"].to_numpy(),
        "target_gene": ent["target_gene"].to_numpy(), "donor": ent["donor_name"].to_numpy(),
        "orig_count": ent["old"].to_numpy(np.int64), "imputed_count": ent["new"].to_numpy(np.int64),
        "L_cell": ent["L_cell"].to_numpy(np.int64), "L_donor": ent["L_donor"].to_numpy(np.int64)})


def strs(x):
    return np.asarray([str(v) for v in x], dtype=object)


def record(ent, tab, part, source, a, s, info, labels, multi, ulp, updated, extra):
    """uns['impute_target_genes'] (per-partition values as aligned arrays: names may hold '/')."""
    parts = sorted(info)
    cells = ent.drop_duplicates("row")
    n_imp = pd.Series(part[cells["row"].to_numpy()]).value_counts()
    n_chg = pd.Series(part[ent.loc[ent["new"] != ent["old"], "row"].unique()]).value_counts()
    measured = labels[labels["category"].isin(["measured", "alias"])]
    al = labels[labels["category"] == "alias"]
    rec = {
        "method": method_text(a.donor_match, a.n_pcs, s), "donor_match": a.donor_match,
        "seed": int(a.seed), "k": int(a.k), "n_pcs": int(a.n_pcs), "diag_pcs_max": DIAG_PCS,
        "per_partition": {
            "partition": strs(parts),
            "n_controls": np.array([info[c]["n_controls"] for c in parts], dtype=np.int64),
            "n_pcs": np.array([info[c]["n_pcs"] for c in parts], dtype=np.int64),
            "diag_pcs": np.array([info[c]["diag_pcs"] for c in parts], dtype=np.int64),
            "n_cells_imputed": np.array([int(n_imp.get(c, 0)) for c in parts], dtype=np.int64),
            "n_cells_changed": np.array([int(n_chg.get(c, 0)) for c in parts], dtype=np.int64)},
        "control_label": s.control, "partition_column": s.partition_col,
        "perturbation_column": s.pert_col, "counts_layer": s.counts_layer, "source": source,
        "non_gene_prefixes": strs(s.non_gene_prefix),
        "alias": {"label": strs(al["label"]), "gene": strs(al["target_genes"])},
        "target_genes": strs(sorted({g for t in measured["target_genes"] for g in t.split("+")})),
        "unmeasured_target_labels": strs(labels.loc[labels["category"] == "unmeasured", "label"]),
        "case_mismatch_labels": strs(labels.loc[labels["category"] == "case_mismatch", "label"]),
        "multi_target_labels": strs(multi),
        "x_convention": s.x_convention,
        "x_convention_check": {"n_entries": int(ulp[0]), "n_bitwise": int(ulp[1][0]),
                               "max_ulp": int(ulp[2])},
        "library_columns": {"set_to_rowsum": strs(s.lib_col), "shifted_by_count_change":
                            strs(s.shift_col), "shifted_by_nnz_change": strs(s.nnz_col),
                            "updated_in_this_file": strs(updated),
                            "pre_imputation_not_a_model_feature": strs(s.stale_col)},
        "pairs": {c: (strs(tab[c]) if tab[c].dtype == object else tab[c].to_numpy())
                  for c in tab.columns},
        "untouched_note": s.note or "",
        "script": "data_prep/common/impute_target_genes.py",
        "argv": " ".join(sys.argv[1:]),
    }
    if "extra_genes" in labels:  # --extra-genes-tsv given (absent from the record otherwise)
        xe = sorted(extra_entries(labels))
        rec["method"] += ("; plus, per label, the genes of --extra-genes-tsv imputed in its cells "
                          "together with its own target(s) (same donor, libraries excluding all of "
                          "them); every imputed gene is excluded from the state space")
        rec["extra_genes"] = {"label": strs([lb for lb, _ in xe]), "gene": strs([g for _, g in xe]),
                              "tsv": Path(a.extra_genes_tsv).name,
                              "tsv_md5": hashlib.md5(
                                  Path(a.extra_genes_tsv).read_bytes()).hexdigest(),
                              "extra_only_labels": strs(
                                  labels.loc[labels["category"] == "extra_only", "label"])}
    rec.update(extra)
    return rec


# ------------------------------------------------------------------------------------- preflight

def preflight_stream(path, s, imputed, is_tgene):
    """Stream the primary's counts and X data with h5py: row sums, target-gene row sums, layout
    invariants and the X-convention ulp histogram of every convention on the imputed rows."""
    st = {"neg": 0, "zero": 0, "unsorted": 0}
    hist = {c: np.zeros(4, dtype=np.int64) for c in X_CONVENTIONS}
    worst = dict.fromkeys(X_CONVENTIONS, 0)
    with h5py.File(path, "r") as f:
        cg, xg = f[f"layers/{s.counts_layer}"], f["X"]
        ip = cg["indptr"][:]
        assert np.array_equal(ip, xg["indptr"][:]), "X and counts indptr differ"
        n = len(ip) - 1
        lib = np.zeros(n, dtype=np.int64)
        lib_t = np.zeros(n, dtype=np.int64)
        npos = np.zeros(n, dtype=np.int64)
        starts = list(range(0, n, PF_ROWS))
        probe = {starts[0], starts[len(starts) // 2], starts[-1]}
        for i, b0 in enumerate(starts):
            b1 = min(b0 + PF_ROWS, n)
            s0, s1 = int(ip[b0]), int(ip[b1])
            ix = cg["indices"][s0:s1]
            cd = cg["data"][s0:s1]
            nnz = np.diff(ip[b0:b1 + 1])
            rr = np.repeat(np.arange(b1 - b0), nnz)
            lib[b0:b1] = np.bincount(rr, weights=cd, minlength=b1 - b0).astype(np.int64)
            npos[b0:b1] = np.bincount(rr[cd > 0], minlength=b1 - b0)
            m = is_tgene[ix]
            lib_t[b0:b1] = np.bincount(rr[m], weights=cd[m], minlength=b1 - b0).astype(np.int64)
            same = rr[1:] == rr[:-1]
            st["unsorted"] += int((np.diff(ix)[same] <= 0).sum())
            st["neg"] += int((cd < 0).sum())
            st["zero"] += int((cd == 0).sum())
            if b0 in probe:
                assert np.array_equal(ix, xg["indices"][s0:s1]), \
                    f"X and counts indices differ in rows {b0}-{b1}"
            mr = imputed[b0:b1]
            if mr.any():
                xd = xg["data"][s0:s1]
                ent = mr[rr]
                for conv in X_CONVENTIONS:
                    d = ulp_diff(xd[ent], x_values(cd[ent], nnz[mr], lib[b0:b1][mr], conv))
                    hist[conv] += np.bincount(np.minimum(d, 3), minlength=4)
                    worst[conv] = max(worst[conv], int(d.max()) if len(d) else 0)
            if i % 10 == 0:
                log(f"  preflight stream: rows {b1:,} / {n:,}")
    return lib, lib_t, npos, st, hist, worst


# ------------------------------------------------------------------------------------------- main

def main(argv=None):
    a, s = parse(argv)
    P = plan_paths(a)
    exists = [str(q) for q in [*P.outs, *P.partials, *P.side.values(), P.lock] if q.exists()]
    if exists and not a.preflight:
        fail("refusing to overwrite existing outputs:\n  " + "\n  ".join(exists))
    print("settings: " + ", ".join(f"{k}={v!r}" for k, v in sorted(vars(s).items()) if k != "note"))
    print(f"algorithm: donor_match={a.donor_match} seed={a.seed} k={a.k} n_pcs={a.n_pcs}; "
          f"outputs -> {P.out_dir} (suffix {a.out_suffix!r}, compression {a.compression})")

    # ---- (0) metadata only, before the heavy load
    lay = [layout(q, s) for q in P.inputs]
    for q, lb, ly in zip(P.inputs, P.labels, lay):
        print(describe_layout(f"{lb} [{q.name}, {q.stat().st_size:,} B]", ly))
    if f"layers/{s.counts_layer}" not in lay[0]:
        fail(f"{P.inputs[0].name}: no layers/{s.counts_layer}")
    if lay[0]["X"]["nnz"] != lay[0][f"layers/{s.counts_layer}"]["nnz"]:
        fail("X and counts nnz differ")
    p_obs, p_var = read_part(P.inputs[0], "obs"), read_part(P.inputs[0], "var")
    for col in (s.partition_col, s.pert_col):
        if col not in p_obs:
            fail(f"obs has no column {col!r}")
    extra = read_extra(a.extra_genes_tsv) if a.extra_genes_tsv else None
    tmap, labels, multi = match_targets(p_obs, p_var.index, s, extra)
    labels = label_counts(labels, p_obs, s)
    report_matching(labels, multi, s)
    part = p_obs[s.partition_col].astype(str).to_numpy()
    lab = p_obs[s.pert_col].astype(str).to_numpy()
    groups = partition_groups(part, lab)
    print(f"partitions ({s.partition_col}):")
    check_partitions(groups, tmap, s, a.k, a.n_pcs)
    fidx, identity = [], []
    for q, lb in zip(P.inputs[1:], P.labels[1:]):
        d_obs, d_var = read_part(q, "obs"), read_part(q, "var")
        idx = check_derived_meta(p_obs, p_var, d_obs, d_var, s, lb)
        ident = len(idx) == len(p_obs)
        fidx.append(idx)
        identity.append(ident)
        log(f"{lb}: {len(idx):,} of {len(p_obs):,} {P.labels[0]} cells ({'all, ' if ident else ''}"
            f"same order), same var, obs equal outside {s.free_obs_col}, same controls, whole "
            f"pairs")
        del d_obs, d_var
    est, stages = estimate_peak_gb(lay[0], dict(zip(P.labels[1:], lay[1:])), identity)
    budget, src = mem_budget_gb(a)
    print(f"projected peak memory {est:.1f} GB (" + ", ".join(f"{k} {v:.1f}" for k, v in
                                                          stages.items()) + " GB, x1.1 + 4 GB); "
          f"budget {'unknown' if budget is None else f'{budget:.0f} GB'} ({src})")
    need = sum(q.stat().st_size for q in P.inputs) * 1.02 + 2e9
    free = shutil.disk_usage(P.out_dir).free
    print(f"disk: outputs need about {need / 1e9:.1f} GB, {free / 1e9:.1f} GB free in {P.out_dir}")
    problems = ([f"projected peak {est:.0f} GB exceeds the memory budget {budget:.0f} GB"]
                if budget is not None and est > budget else []) + \
        (["not enough free disk space for the outputs"] if need > free else [])
    if problems and not a.preflight:
        fail("; ".join(problems))
    for msg in problems:  # --preflight loads no matrix: report these for the build
        print(f"NOTE (for the build, not this preflight): {msg}")

    genes = np.unique(np.concatenate(list(tmap.values())))
    how = {lb: ("alias" if c == "alias" else "exact") for lb, c in
           zip(labels["label"], labels["category"])}
    if a.preflight:
        return preflight(a, s, P, p_obs, len(p_var), lab, tmap, genes, exists)
    del p_obs, p_var
    try:  # one build per output set: a concurrent run would interleave the partial files
        fd = os.open(P.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        fail(f"{P.lock} exists: another build is running on these outputs, or one was killed "
             "(then delete the lock and any *.partial.h5ad)")
    os.write(fd, f"{os.uname().nodename} pid {os.getpid()} {time.ctime()}\n".encode())
    os.close(fd)
    try:
        return build(a, s, P, lay, labels, multi, tmap, genes, how, part, lab, groups, fidx,
                     identity)
    finally:
        P.lock.unlink(missing_ok=True)


def build(a, s, P, lay, labels, multi, tmap, genes, how, part, lab, groups, fidx, identity):
    """The heavy part of main(): load, draw, splice, check, write, stream back, rename."""

    # ---- primary: draw, splice, recompute
    A = ad.read_h5ad(P.inputs[0])
    log(f"read {P.inputs[0].name}: {A.n_obs:,} cells x {A.n_vars:,} genes, nnz "
        f"{A.layers[s.counts_layer].nnz:,}, indices {A.layers[s.counts_layer].indices.dtype}")
    pname = P.labels[0]
    lib, rnnz = check_source(A, pname, s)
    assert np.array_equal(A.obs[s.pert_col].astype(str).to_numpy(), lab)
    obs0 = A.obs.copy()
    n = A.n_obs
    Cs, Xs = A.layers[s.counts_layer], A.X
    is_tgene = np.zeros(A.n_vars, dtype=bool)
    is_tgene[genes] = True
    lib_nt = lib - row_sums(Cs, is_tgene)
    log(f"source checks passed; {len(tmap)} labels / {len(genes)} target genes "
        f"({100 * len(genes) / A.n_vars:.1f}% of features, holding a median "
        f"{100 * np.median(1 - lib_nt / lib):.1f}% of each cell's library); min non-target "
        f"library {lib_nt.min()}")
    ent, pool, col_of, info = draw(Cs, groups, lib, lib_nt, tmap, genes, s.control, a.seed, a.k,
                                   a.donor_match, a.n_pcs)
    log(f"donors drawn ({a.donor_match} match, k = {a.k}): " + "; ".join(
        f"{c}: {d['n_controls']} controls, {d['n_pcs']} match PCs, {d['diag_pcs']} diagnostic PCs"
        for c, d in info.items()))
    ent["target_gene"] = A.var_names[ent["gene"].to_numpy()].astype(str)
    ent["donor_name"] = A.obs_names[ent["donor"].to_numpy()].astype(str)
    imputed = np.zeros(n, dtype=bool)
    imputed[ent["row"].to_numpy()] = True
    assert np.array_equal(imputed, np.isin(lab, list(tmap)))
    ng = pd.Series(lab).str.startswith(tuple(s.non_gene_prefix)).to_numpy() if s.non_gene_prefix \
        else np.zeros(n, dtype=bool)
    assert not (imputed & ((lab == s.control) | ng)).any(), "a control or non-gene cell selected"
    m_max = int(ent.groupby("row").size().max())
    excl = np.full((n, m_max), -1, dtype=np.int64)
    excl[ent["row"].to_numpy(), ent.groupby("row").cumcount().to_numpy()] = ent["gene"].to_numpy()

    ch = (ent["new"] != ent["old"]).to_numpy()
    rows_e, cols_e = ent["row"].to_numpy()[ch], ent["gene"].to_numpy()[ch]
    old_e, new_e = ent["old"].to_numpy()[ch], ent["new"].to_numpy()[ch]
    changed = np.zeros(n, dtype=bool)
    changed[rows_e] = True
    assert new_e.max(initial=0) <= np.iinfo(Cs.dtype).max, "imputed count overflows the dtype"

    # the X expression must reproduce the source X on the original counts of the changed rows
    ulp = formula_ulp(Xs, Cs, lib, changed, s.x_convention)
    print(f"X convention {s.x_convention}: on the original counts of the {int(changed.sum()):,} "
          f"changed cells it reproduces {ulp[1][0]:,} of {ulp[0]:,} source X entries bitwise "
          f"({100 * ulp[1][0] / max(ulp[0], 1):.4f}%); ulp histogram 0/1/2/>2 = "
          f"{'/'.join(f'{v:,}' for v in ulp[1])}, max {ulp[2]}")
    if ulp[2] > s.max_ulp:
        fail(f"X convention {s.x_convention} is {ulp[2]} ulp off the source X (> --max-ulp "
             f"{s.max_ulp}); run --preflight to compare conventions")
    digests = row_digests(Xs, np.flatnonzero(changed)) if len(P.inputs) > 1 else None

    pos, hit = locate(Cs, rows_e, cols_e)
    assert np.array_equal(stored_values(Cs, pos, hit), old_e), "original values mis-located"
    remove = new_e == 0
    Cn = splice(Cs, rows_e, cols_e, new_e.astype(Cs.dtype), remove, pos, hit)
    log("counts spliced")
    # X: same edit, sharing the counts' new index arrays; placeholder NaN at changed non-zero
    # entries; every changed row is recomputed below
    Xn = splice(Xs, rows_e, cols_e, np.full(len(rows_e), np.nan, np.float32), remove, pos, hit,
                structure=(Cn.indices, Cn.indptr))
    delta = np.zeros(n, dtype=np.int64)
    np.add.at(delta, rows_e, new_e - old_e)
    lib_new = lib + delta
    ins, rem = ~hit & ~remove, hit & remove
    assert np.array_equal(np.diff(Cn.indptr).astype(np.int64), np.diff(Cs.indptr).astype(np.int64)
                          + np.bincount(rows_e[ins], minlength=n)
                          - np.bincount(rows_e[rem], minlength=n)), "spliced structure"
    nnz_new = rnnz + np.bincount(rows_e, weights=(new_e > 0).astype(np.int64)
                                 - (old_e > 0).astype(np.int64), minlength=n).astype(np.int64)
    assert np.array_equal(nnz_new, row_positive(Cn)), "detected-gene counts"
    recompute_rows(Xn, Cn, lib_new, changed, s.x_convention)
    log(f"imputed {int(imputed.sum()):,} cells ({len(ent):,} entries); counts changed in "
        f"{int(changed.sum()):,} cells ({int(ch.sum()):,} entries: {int(ins.sum()):,} inserted, "
        f"{int(rem.sum()):,} removed, {int((hit & ~remove).sum()):,} updated)")

    dev = check_imputed(Cs, Xs, Cn, Xn, lib_new, ent, excl, imputed, changed, pname)
    log(f"(1)+(2) {pname}: untouched cells and non-target genes bitwise equal; imputed rows "
        f"sum to 1e4 (max rel dev {dev:.2e})")
    A.X, A.layers[s.counts_layer] = Xn, Cn  # releases the source matrices
    del Cs, Xs, pos, hit
    updated = apply_totals(A.obs, lib, lib_new, rnnz, nnz_new, s, pname)
    rest = [c for c in obs0.columns if c not in updated]
    assert plain(A.obs[rest]).equals(plain(obs0[rest])), f"{pname}: other obs columns changed"
    log(f"(2) {pname}: library columns updated {updated}; every other obs column unchanged; "
        f"left as is (expression-derived, pre-imputation): {s.stale_col}")
    del obs0

    # ---- (3) statistics
    tab = pair_table(ent, pool, col_of, lib, lib_new, A.var_names)
    tab.insert(0, "donor_match", a.donor_match)
    key = pd.MultiIndex.from_frame(tab[["cell_type", "perturbation"]])
    for q, lb in zip(P.inputs[1:], P.labels[1:]):
        nd = pair_sizes(read_part(q, "obs"), s)
        tab[f"in_{lb}"] = key.isin(nd.index)
        tab[f"n_cells_{lb}"] = np.where(tab[f"in_{lb}"], tab["n_cells"], 0)
    tab["target_match"] = [how[lb] for lb in tab["perturbation"]]  # last: earlier columns first
    if "extra_genes" in labels:  # --extra-genes-tsv rows
        xe = extra_entries(labels)
        tab.loc[[(lb, g) in xe for lb, g in zip(tab["perturbation"], tab["target_gene"])],
                "target_match"] = "extra"
    if a.report_col:
        missing = [c for c in a.report_col if c not in A.obs]
        if missing:
            fail(f"--report-col: obs has no {missing}")
        print("\ndonor strata (diagnostic only):")
        rep = strata_report(ent, A.obs, groups, s.control, a.report_col)
        tab = tab.join(rep, on=["cell_type", "perturbation"])
    by_part = pd.DataFrame({
        "imputed": pd.Series(part[imputed]).value_counts(),
        "changed": pd.Series(part[changed]).value_counts(),
        "pairs": tab.groupby("cell_type").size()}).fillna(0).astype(int)
    print(f"\ncells per partition ({pname}):\n{by_part.to_string()}")
    summarise(tab, f"{pname}, all pairs")
    for lb, ident in zip(P.labels[1:], identity):
        if not ident:
            summarise(tab[tab[f"in_{lb}"]], f"{lb} pairs")
    cells = cells_table(ent, A.obs)
    A.uns["impute_target_genes"] = record(
        ent, tab, part, P.inputs[0].name, a, s, info, labels, multi, ulp, updated,
        {"cells_table": P.side["cells"].name, "labels_table": P.side["labels"].name})

    # ---- write the primary (partial name), stream it back
    write_h5ad(A, P.partials[0], lay[0], a.compression)
    log(f"wrote {P.partials[0].name}")
    check_written(P.partials[0],
                  [("X", A.X), (f"layers/{s.counts_layer}", A.layers[s.counts_layer])],
                  A.obs)
    log(f"(5) read back {P.partials[0].name}: X, counts and obs as checked")
    obs_new, var_names = A.obs, A.var_names.copy()
    del A
    if not any(f"layers/{s.counts_layer}" in ly for ly in lay[1:]):
        del Cn  # Xn keeps the shared index arrays; the counts values are no longer needed

    # ---- derived files: the imputed primary rows under each derived file's own metadata
    for q, lb, ly, idx, ident, out in zip(P.inputs[1:], P.labels[1:], lay[1:], fidx, identity,
                                          P.partials[1:]):
        has_c = f"layers/{s.counts_layer}" in ly
        F = ad.read_h5ad(q)
        log(f"read {q.name}: {F.n_obs:,} cells x {F.n_vars:,} genes"
            f"{'' if has_c else ' (no counts layer)'}")
        assert F.obs_names.equals(obs_new.index[idx]) and F.var_names.equals(var_names)
        if has_c:
            check_source(F, lb, s)
        else:
            check_source_x(F, lb)
            for col in s.lib_col + s.shift_col + s.nnz_col + s.stale_col:
                if col not in F.obs:
                    fail(f"{lb}: obs has no column {col!r}")
        FXn = Xn if ident else Xn[idx]
        FCn = (Cn if ident else Cn[idx]) if has_c else None
        pos_in = np.full(n, -1, dtype=np.int64)
        pos_in[idx] = np.arange(len(idx))
        ent_d = ent[pos_in[ent["row"].to_numpy()] >= 0].copy()
        ent_d["row"] = pos_in[ent_d["row"].to_numpy()]
        dev = check_imputed(F.layers[s.counts_layer] if has_c else None, F.X, FCn, FXn,
                            lib_new[idx], ent_d, excl[idx], imputed[idx], changed[idx], lb)
        ch_d = np.flatnonzero(changed[idx])
        prim_changed = np.flatnonzero(changed)
        prim_rows = np.searchsorted(prim_changed, idx[ch_d])
        assert np.array_equal(prim_changed[prim_rows], idx[ch_d])
        assert np.array_equal(row_digests(F.X, ch_d), digests[prim_rows]), \
            f"{lb}: source X differs from the primary source X on the changed rows"
        log(f"(4) {lb}: the imputed rows reproduce every non-imputed {q.name} value bitwise, and "
            f"its source X equals the primary's on the {len(ch_d):,} changed rows; imputed rows "
            f"sum to 1e4 (max rel dev {dev:.2e})")
        tab_d = tab[tab[f"in_{lb}"]].reset_index(drop=True)
        F.X = FXn
        if has_c:
            F.layers[s.counts_layer] = FCn
        obs_d0 = F.obs.copy()
        upd_d = apply_totals(F.obs, lib[idx], lib_new[idx], rnnz[idx], nnz_new[idx], s, lb)
        for col in upd_d:
            assert same_array(F.obs[col].to_numpy(), obs_new[col].to_numpy()[idx]), \
                f"{lb}: {col} differs from the primary output"
        rest = [c for c in obs_d0.columns if c not in upd_d]
        assert plain(F.obs[rest]).equals(plain(obs_d0[rest])), f"{lb}: other obs columns changed"
        F.uns["impute_target_genes"] = record(
            ent_d, tab_d, part[idx], q.name, a, s, info, labels, multi, ulp, upd_d,
            {"subset_of": P.outs[0].name, "cells_table": P.side["cells"].name,
             "labels_table": P.side["labels"].name,
             "note": f"values are the imputed {P.labels[0]} rows; pairs = this file's pairs"})
        write_h5ad(F, out, ly, a.compression)
        log(f"wrote {out.name}")
        check_written(out, [("X", F.X), (f"layers/{s.counts_layer}", FCn)], F.obs)
        log(f"(5) read back {out.name}: X{', counts' if has_c else ''} and obs as checked"
            + ("; its X is the array written to " + P.partials[0].name if ident else ""))
        del F, FXn, FCn, obs_d0

    labels.to_csv(P.side["labels"], sep="\t", index=False)
    tab.to_csv(P.side["tsv"], sep="\t", index=False)
    cells.to_csv(P.side["cells"], sep="\t", index=False, compression="gzip")
    for src_, dst in zip(P.partials, P.outs):
        os.replace(src_, dst)
    print("\noutputs:\n  " + "\n  ".join(f"{q}  {q.stat().st_size:,} B" for q in
                                         [*P.outs, *P.side.values()]))
    log("done")
    return 0


def preflight(a, s, P, obs, n_vars, lab, tmap, genes, exists):
    """--preflight: every check that does not need the matrices in memory; writes nothing."""
    if exists:
        print("NOTE: these outputs already exist; a build would refuse to run:\n  "
              + "\n  ".join(exists))
    n = len(obs)
    imputed = np.isin(lab, list(tmap))
    is_tgene = np.zeros(n_vars, dtype=bool)
    is_tgene[genes] = True
    log(f"preflight: streaming {P.inputs[0].name} ({imputed.sum():,} of {n:,} cells to impute)")
    lib, lib_t, rnnz, st, hist, worst = preflight_stream(P.inputs[0], s, imputed, is_tgene)
    print(f"counts: negative {st['neg']}, explicit zeros {st['zero']}, unsorted/duplicate "
          f"indices {st['unsorted']}; X and counts indices identical in 3 probed blocks")
    assert st["neg"] == 0 and st["unsorted"] == 0, "counts layout"
    check_lib_columns(obs, lib, rnnz, s, P.labels[0])
    for col in s.shift_col:
        gap = obs[col].to_numpy().astype(np.float64) - lib
        print(f"  {col} - row sum: min {gap.min():.0f}, median {np.median(gap):.0f}, "
              f"max {gap.max():.0f}")
    for col in s.nnz_col:
        gap = obs[col].to_numpy().astype(np.float64) - rnnz
        print(f"  {col} - detected genes: min {gap.min():.0f}, median {np.median(gap):.0f}, "
              f"max {gap.max():.0f}")
    lib_nt = lib - lib_t
    assert (lib_nt > 0).all(), "a cell has no counts outside the measured target genes"
    if any(c != "f64_mul" for c in X_CONVENTIONS) and lib.max() >= 2 ** 24:
        print("  WARNING: library sizes >= 2^24 are not exact in float32")
    print(f"library: min {lib.min()}, median {np.median(lib):.0f}; target genes hold a median "
          f"{100 * np.median(lib_t / lib):.1f}% of it; min non-target library {lib_nt.min()}")
    print(f"X convention vs the stored X, on the original counts of the {imputed.sum():,} cells to "
          "impute (ulp histogram 0/1/2/>2):")
    for conv in X_CONVENTIONS:
        h = hist[conv]
        flag = " <- selected" if conv == s.x_convention else ""
        print(f"  {conv:16s} bitwise {100 * h[0] / max(h.sum(), 1):7.3f}%  "
              f"{'/'.join(f'{v:,}' for v in h)}  max {worst[conv]}{flag}")
    if worst[s.x_convention] > s.max_ulp:
        print(f"  WARNING: {s.x_convention} reaches {worst[s.x_convention]} ulp > --max-ulp "
              f"{s.max_ulp}: a build would fail on these rows if they change")
    log("preflight passed (nothing written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
