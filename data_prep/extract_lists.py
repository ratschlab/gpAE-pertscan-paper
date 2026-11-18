"""Write the cell and gene lists of existing data objects, in the formats the selection steps read.

Reads only obs and var with h5py, never the matrices. Each input object is optional. Frangieh and
Replogle essential need no list: their scripts select every cell from public data.

Written to --out-dir (refuses to overwrite):
  shi/lists/                   shi_genes.tsv (var_name and the var columns), and
                               shi_label_input_genes.tsv if the label input's genes differ
  santinha/lists/              santinha_model_input_cells.txt, santinha_label_input_cells.txt
                               (obs_names in order, one per line)
  replogle_genome_wide/lists/  replogle_genome_wide_genes.tsv
  deposit/                     the large lists, gzipped TSVs of obs_name and the selection columns:
                               shi_model_input_cells, shi_label_input_cells and
                               replogle_genome_wide_label_input_cells
  lists_manifest.tsv           per list: path, rows, bytes, md5 of the file and of the text
  extract_report.json          per source: cells, genes, obs and var columns; for Shi, whether
                               gpae's add_umi_rank_z reproduces the stored umi_rank_z
Floats are written in the shortest form that reads back to the same float32, and gzip files carry
no time stamp, so two runs write identical files.

Usage (from the repository root):
  python data_prep/extract_lists.py --out-dir <dir> \\
      --shi-model-input <published Shi model input> \\
      --shi-label-input <published Shi label input> \\
      --santinha-model-input <published Santinha model input> \\
      --santinha-label-input <published Santinha label input> \\
      --genome-wide-label-input <published Replogle genome-wide label input>
"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata, zscore

try:
    from anndata.io import read_elem
except ImportError:  # anndata < 0.11
    from anndata.experimental import read_elem

SHI_MODEL_COLS = ["scp_name", "predicted_group", "gene_target", "guide_umi_top", "umi_rank_z",
                  "train_split"]
SHI_LABEL_COLS = ["scp_name", "predicted_group", "gene_target"]
GW_COLS = ["perturbation", "guide_id", "gem_group"]
GW_VAR_COLS = ["gene_ids", "gene_symbol_authors"]
# where each list goes: <key>/lists/ for the small ones, deposit/ for the large ones
PLACE = {"shi_model_input_cells.tsv.gz": "deposit", "shi_label_input_cells.tsv.gz": "deposit",
         "shi_genes.tsv": "shi/lists", "shi_label_input_genes.tsv": "shi/lists",
         "santinha_model_input_cells.txt": "santinha/lists",
         "santinha_label_input_cells.txt": "santinha/lists",
         "replogle_genome_wide_label_input_cells.tsv.gz": "deposit",
         "replogle_genome_wide_genes.tsv": "replogle_genome_wide/lists"}


def obs_meta(f, key="obs"):
    g = f[key]
    cols = [c.decode() if isinstance(c, bytes) else str(c) for c in g.attrs.get("column-order", [])]
    names = pd.Index(read_elem(g[g.attrs["_index"]])).astype(str)
    return names, cols


def column(f, key, col):
    return pd.Series(read_elem(f[key][col]))


def frame(f, key, cols):
    names, have = obs_meta(f, key)
    missing = [c for c in cols if c not in have]
    if missing:
        raise SystemExit(f"ERROR: {f.filename}: {key} has no column(s) {missing}")
    out = pd.DataFrame({c: column(f, key, c).to_numpy() for c in cols}, index=names)
    return out


def describe(path):
    with h5py.File(path, "r") as f:
        names, cols = obs_meta(f, "obs")
        vnames, vcols = obs_meta(f, "var")
        dtypes = {c: str(column(f, "obs", c).dtype) for c in cols}
        vdtypes = {c: str(column(f, "var", c).dtype) for c in vcols}
        x = f["X"]
        xdesc = (f"dense {tuple(x.shape)} {x.dtype}" if isinstance(x, h5py.Dataset) else
                 f"{x.attrs.get('encoding-type')} {tuple(int(v) for v in x.attrs['shape'])} "
                 f"{x['data'].dtype}")
        layers = list(f["layers"].keys()) if "layers" in f else []
    return {"file": str(path), "bytes": Path(path).stat().st_size, "cells": len(names),
            "genes": len(vnames),
            "X": xdesc, "layers": layers, "obs_columns": dtypes, "var_columns": vdtypes}


def text(values):
    """Values as text; floats in the shortest form that reads back to the same float32 / float64."""
    v = pd.Series(values)
    if v.dtype == np.float32:
        return pd.Series([str(x) for x in v.to_numpy()], index=v.index)
    if v.dtype.kind == "f":
        return pd.Series([repr(float(x)) for x in v.to_numpy()], index=v.index)
    return v.astype(str)


def write_tsv(df, path):
    body = df.to_csv(sep="\t", index=False)
    raw = body.encode()
    if path.name.endswith(".gz"):
        with open(path, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh,
                                                   mtime=0) as gz:
            gz.write(raw)
    else:
        path.write_bytes(raw)
    return raw


def manifest_row(path, out, raw, rows, source):
    return {"file": path.relative_to(out).as_posix(), "rows": rows, "bytes": path.stat().st_size,
            "md5": hashlib.md5(path.read_bytes()).hexdigest(),
            "md5_text": hashlib.md5(raw).hexdigest(),
            "source": Path(source).name}


def umi_rank_z_local(labels, umi):
    """gpae.utils.preprocessing.add_umi_rank_z: per label, rankdata(float32 umi, 'average'), zscore
    as float32; a label with one cell gets 0."""
    out = np.zeros(len(labels), dtype=np.float32)
    groups = pd.Series(np.arange(len(labels))).groupby(np.asarray(labels).astype(str)).groups
    for _, idx in groups.items():
        idx = np.asarray(idx)
        r = rankdata(np.asarray(umi)[idx].astype(np.float32), method="average")
        out[idx] = zscore(r).astype(np.float32) if len(r) > 1 else np.zeros(len(r), np.float32)
    return out


def umi_rank_z(labels, umi):
    try:
        import anndata as ad
        from gpae.utils.preprocessing import add_umi_rank_z
    except ImportError:
        return umi_rank_z_local(labels, umi), "local copy of add_umi_rank_z (gpae not installed)"
    obs = pd.DataFrame({"gene_target": np.asarray(labels).astype(str), "u": np.asarray(umi)})
    return add_umi_rank_z(ad.AnnData(obs=obs), pert_col="gene_target", umi_col="u"), \
        "gpae.utils.preprocessing.add_umi_rank_z"


def compare_z(got, stored):
    stored = np.asarray(stored, dtype=np.float32)
    eq = np.isclose(got, stored, rtol=0, atol=0, equal_nan=True)
    d = np.abs(got.astype(np.float64) - stored.astype(np.float64))
    return {"equal": bool(eq.all()), "cells_differing": int((~eq).sum()),
            "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else None}


def shi_umi_check(model, label):
    out = {}
    z, how = umi_rank_z(model["gene_target"].to_numpy(), model["guide_umi_top"].to_numpy())
    out["implementation"] = how
    out["a_model_cells_by_gene_target"] = compare_z(z, model["umi_rank_z"])
    key = model["predicted_group"].astype(str) + "|" + model["gene_target"].astype(str)
    z2, _ = umi_rank_z(key.to_numpy(), model["guide_umi_top"].to_numpy())
    out["b_model_cells_by_cell_type_and_gene_target"] = compare_z(z2, model["umi_rank_z"])
    if label is not None and "guide_umi_top" in label:
        z3, _ = umi_rank_z(label["gene_target"].to_numpy(), label["guide_umi_top"].to_numpy())
        z3 = pd.Series(z3, index=label.index).reindex(model.index)
        if z3.notna().all():
            out["c_label_cells_by_gene_target"] = compare_z(z3.to_numpy(np.float32),
                                                            model["umi_rank_z"])
        else:
            out["c_label_cells_by_gene_target"] = "the label input lacks some model cells"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shi-model-input", default=None)
    ap.add_argument("--shi-label-input", default=None)
    ap.add_argument("--santinha-model-input", default=None)
    ap.add_argument("--santinha-label-input", default=None)
    ap.add_argument("--genome-wide-label-input", default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest, report = [], {}

    def place(name):
        p = out / PLACE[name] / name
        if p.exists():
            raise SystemExit(f"ERROR: {p} exists -- refusing to overwrite")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def emit(df, name, source):
        p = place(name)
        raw = write_tsv(df, p)
        manifest.append(manifest_row(p, out, raw, len(df), source))
        print(f"wrote {p} ({len(df):,} rows)", flush=True)

    for key, path in (("shi_model_input", a.shi_model_input),
                      ("shi_label_input", a.shi_label_input),
                      ("santinha_model_input", a.santinha_model_input),
                      ("santinha_label_input", a.santinha_label_input),
                      ("replogle_genome_wide_label_input", a.genome_wide_label_input)):
        if path:
            report[key] = describe(path)

    shi_model = shi_label = None
    if a.shi_model_input:
        with h5py.File(a.shi_model_input, "r") as f:
            shi_model = frame(f, "obs", SHI_MODEL_COLS)
            vnames, vcols = obs_meta(f, "var")
            var = pd.DataFrame({c: text(column(f, "var", c)).to_numpy() for c in vcols},
                               index=vnames)
        df = pd.DataFrame({"obs_name": shi_model.index})
        for c in SHI_MODEL_COLS:
            df[c] = text(shi_model[c]).to_numpy()
        emit(df, "shi_model_input_cells.tsv.gz", a.shi_model_input)
        emit(pd.concat([pd.DataFrame({"var_name": var.index}), var.reset_index(drop=True)], axis=1),
             "shi_genes.tsv", a.shi_model_input)
    if a.shi_label_input:
        with h5py.File(a.shi_label_input, "r") as f:
            _, have = obs_meta(f, "obs")
            label_cols = [c for c in SHI_LABEL_COLS if c != "scp_name" or c in have]
            cols = label_cols + [c for c in ("guide_umi_top",) if c in have]
            shi_label = frame(f, "obs", cols)
            lnames, _ = obs_meta(f, "var")
        df = pd.DataFrame({"obs_name": shi_label.index})
        for c in label_cols:
            df[c] = text(shi_label[c]).to_numpy()
        emit(df, "shi_label_input_cells.tsv.gz", a.shi_label_input)
        if shi_model is None or not pd.Index(lnames).equals(pd.Index(var.index)):
            emit(pd.DataFrame({"var_name": lnames}), "shi_label_input_genes.tsv", a.shi_label_input)
    if shi_model is not None:
        report["shi_umi_rank_z_check"] = shi_umi_check(shi_model, shi_label)
        print("umi_rank_z check: " + json.dumps(report["shi_umi_rank_z_check"]), flush=True)

    for name, path, fname in (("model", a.santinha_model_input, "santinha_model_input_cells.txt"),
                              ("label", a.santinha_label_input, "santinha_label_input_cells.txt")):
        if path:
            with h5py.File(path, "r") as f:
                names, _ = obs_meta(f, "obs")
            p = place(fname)
            pd.Series(names).to_csv(p, index=False, header=False)
            manifest.append(manifest_row(p, out, p.read_bytes(), len(names), path))
            print(f"wrote {p} ({len(names):,} rows)", flush=True)

    if a.genome_wide_label_input:
        with h5py.File(a.genome_wide_label_input, "r") as f:
            cells = frame(f, "obs", GW_COLS)
            genes = frame(f, "var", GW_VAR_COLS)
        df = pd.DataFrame({"obs_name": cells.index})
        for c in GW_COLS:
            df[c] = text(cells[c]).to_numpy()
        emit(df, "replogle_genome_wide_label_input_cells.tsv.gz", a.genome_wide_label_input)
        g = pd.DataFrame({"var_name": genes.index})
        for c in GW_VAR_COLS:
            g[c] = text(genes[c]).to_numpy()
        emit(g, "replogle_genome_wide_genes.tsv", a.genome_wide_label_input)

    pd.DataFrame(manifest).to_csv(out / "lists_manifest.tsv", sep="\t", index=False)
    (out / "extract_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"wrote {out / 'lists_manifest.tsv'} and {out / 'extract_report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
