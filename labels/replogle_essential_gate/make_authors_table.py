#!/usr/bin/env python3
"""The authors' per-element tests of the Replogle essential screen as a small TSV (gate readouts
R5b and R6).

Source: K562_essential_raw_bulk_01.h5ad of the Replogle et al. 2022 figshare deposit (item
20029387), the authors' pseudobulk per library element with energy_test_p_value,
anderson_darling_counts, mann_whitney_counts, core_control, fold_expr (on-target knockdown), cell
numbers and more. Only obs is read. Output (refuses to overwrite): <out> = obs with the index as
column 'gene_transcript' (2,285 rows: 2,176 targeting + 109 non-targeting elements, 97 of them
core controls), and <out stem>.json (source md5, counts).

Example:
  python -m labels.replogle_essential_gate.make_authors_table \\
      --src K562_essential_raw_bulk_01.h5ad --out authors_element_table.tsv
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="K562_essential_raw_bulk_01.h5ad")
    ap.add_argument("--out", required=True, help="output TSV")
    a = ap.parse_args()
    OUT = Path(a.out)
    js = OUT.with_suffix(".json")
    if OUT.exists() or js.exists():
        sys.exit(f"FATAL: {OUT} or {js} exists -- refusing to overwrite")
    b = ad.read_h5ad(a.src, backed="r")
    o = b.obs.copy()
    b.file.close()
    o.index.name = "gene_transcript"
    o = o.reset_index()
    ntc = o.gene_transcript.str.contains("non-targeting")
    assert len(o) == 2285 and int(ntc.sum()) == 109 and int((ntc & o.core_control).sum()) == 97
    assert o.gene_transcript.is_unique
    o.to_csv(OUT, sep="\t", index=False)
    info = {"source": a.src, "source_md5": md5(a.src), "rows": len(o),
            "targeting": int((~ntc).sum()), "non_targeting": int(ntc.sum()),
            "core_control": int(o.core_control.sum()), "tsv_md5": md5(OUT)}
    json.dump(info, open(js, "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
