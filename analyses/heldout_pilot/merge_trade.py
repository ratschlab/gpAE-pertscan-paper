"""Merge the TRADE tables of one pilot and cell type into trade_pairs.tsv.

run_trade.R runs a pilot either in one pass (--mode both, which writes trade_pairs.tsv itself) or
in two stages over chunks of its perturbations, one folder per chunk (c000, c001, ...): --mode ti
fits every perturbation of the chunk (trade_ti.tsv), and --mode jk then runs the jackknife of the
same perturbations (trade_jk.tsv, or trade_jk.sKKofNN.tsv per slice with --sub). This script checks
that every chunk finished both stages with the same settings and writes one table with the columns
of --mode both, one row per perturbation, sorted by perturbation. Every value is copied as written.
With --pertscan, the perturbations must be those of the pilot's pertscan table.

    python -m analyses.heldout_pilot.merge_trade --in <trade>/shi/s1/eighth_a/005 \\
        --pertscan <pairs>/pertscan/shi/s1/eighth_a/005/pertscan_pairs.tsv \\
        --out <pairs>/trade/shi/s1/eighth_a/005/trade_pairs.tsv
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# the columns run_trade.R writes (h_ti: the fit; h_jk: the jackknife)
H_TI = ["dataset", "split", "depth", "partition", "arm", "tn", "n_pilot", "n_val", "n_mice_pilot", "n_mice_used",
        "n_cells_arm", "n_cells_ctrl", "n_genes_filter", "n_genes_trade", "n_nonconv", "n_allzero", "ti", "me",
        "mean_eff", "sf_type", "status", "sec_full"]
H_JK = ["jk_groups", "jk_ok", "jk_mean", "jk_se", "z", "p", "status_jk", "sec_jk", "jk_tis"]
H_STAGE2 = ["dataset", "split", "depth", "partition", "arm", "ti", "status"] + H_JK
SETTINGS = ("split", "depth", "partition", "J_MAX", "mean_min", "n_genes_filter", "pilot_mice", "versions", "R")
CHUNK = re.compile(r"^c(\d{3})$")
SLICE = re.compile(r"^trade_jk\.s(\d{2})of(\d{2})\.tsv$")


def fail(msg):
    raise SystemExit(f"ERROR: {msg}")


def read_rows(path, header):
    """The table's rows as lists of the strings written (tab-separated, no field holds a tab)."""
    text = path.read_text()
    if "\r" in text:
        fail(f"{path}: carriage returns")
    lines = text.split("\n")
    if lines[-1] != "":
        fail(f"{path}: no final newline")
    lines = lines[:-1]
    if lines[0].split("\t") != header:
        fail(f"{path}: header {lines[0].split(chr(9))}, expected {header}")
    rows = [ln.split("\t") for ln in lines[1:]]
    if any(len(r) != len(header) for r in rows):
        fail(f"{path}: a row has not {len(header)} fields")
    return rows


def read_meta(path, mode, sub=""):
    if not path.is_file():
        fail(f"{path} missing")
    m = json.loads(path.read_text())
    if m.get("mode") != mode or (sub and m.get("sub") != sub):
        fail(f"{path}: mode {m.get('mode')}, sub {m.get('sub')} (expected {mode} {sub})")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="indir", required=True, help="folder with one subfolder per chunk (c000, ...)")
    ap.add_argument("--out", required=True, help="the merged table (trade_pairs.tsv)")
    ap.add_argument("--pertscan", help="the pilot's pertscan_pairs.tsv: the perturbations must be its arms")
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        fail(f"refusing to overwrite {out}")
    chunks = sorted((int(m.group(1)), p) for p in Path(a.indir).iterdir() if (m := CHUNK.match(p.name)))
    if not chunks:
        fail(f"no chunk folders c000, c001, ... in {a.indir}")
    settings, merged, n_arms = None, {}, 0
    for k, d in chunks:
        part = sorted(f.name for f in d.glob("*.part.tsv"))
        if part:
            fail(f"unfinished output in {d}: {part}")
        m1 = read_meta(d / "trade_ti_meta.json", "ti")
        if m1["chunk"] != k or m1["n_chunks"] != len(chunks) or [c for c, _ in chunks] != list(range(len(chunks))):
            fail(f"{d}: chunk {m1['chunk']} of {m1['n_chunks']}, but chunk folders {[c for c, _ in chunks]}")
        s = {key: m1.get(key) for key in SETTINGS}
        if settings is None:
            settings = s
        elif s != settings:
            fail(f"{d}: settings differ from c000's: {s} vs {settings}")
        stage1 = {r[4]: r for r in read_rows(d / "trade_ti.tsv", H_TI)}
        if len(stage1) != m1["n_arms"]:
            fail(f"{d}: {len(stage1)} perturbations in trade_ti.tsv, the run listed {m1['n_arms']}")
        slices = sorted((int(m.group(1)), int(m.group(2)), f) for f in d.iterdir() if (m := SLICE.match(f.name)))
        if slices:
            K = {n for _, n, _ in slices}
            if len(K) != 1 or [i for i, _, _ in slices] != list(range(K.pop())):
                fail(f"{d}: incomplete jackknife slices {[f.name for _, _, f in slices]}")
            tables = [(f, read_meta(d / f.name.replace(".tsv", "_meta.json"), "jk", f"{i}:{n}")) for i, n, f in slices]
        elif (d / "trade_jk.tsv").is_file():
            tables = [(d / "trade_jk.tsv", read_meta(d / "trade_jk_meta.json", "jk"))]
        else:
            fail(f"{d}: no jackknife table")
        stage2 = {}
        for f, m2 in tables:
            if {key: m2.get(key) for key in SETTINGS} != settings or m2.get("chunk") != k:
                fail(f"{f}: settings differ from the fit's")
            for r in read_rows(f, H_STAGE2):
                if r[4] in stage2:
                    fail(f"{d}: {r[4]} in two jackknife tables")
                stage2[r[4]] = r
        if set(stage2) != set(stage1):
            fail(f"{d}: the jackknife perturbations differ from the fit's")
        for arm, r1 in stage1.items():
            r2 = stage2[arm]
            if r2[:7] != [r1[H_TI.index(c)] for c in H_STAGE2[:7]]:
                fail(f"{d}: {arm}: the jackknife table's {H_STAGE2[:7]} differ from the fit's")
            if arm in merged:
                fail(f"{arm} in two chunks")
            merged[arm] = r1 + r2[7:]
        n_arms += len(stage1)
    arms = sorted(merged)
    if a.pertscan:
        ps = pd.read_csv(a.pertscan, sep="\t", usecols=["partition", "arm"], dtype=str)
        if sorted(ps.arm) != arms or set(ps.partition) != {settings["partition"]}:
            fail(f"the perturbations differ from {a.pertscan}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        fh.write("\t".join(H_TI + H_JK) + "\n")
        for arm in arms:
            fh.write("\t".join(merged[arm]) + "\n")
    status = Counter(f"{merged[a_][H_TI.index('status')]}/{merged[a_][len(H_TI) + H_JK.index('status_jk')]}"
                     for a_ in arms)
    print(f"{out}: {len(arms)} perturbations from {len(chunks)} chunks; status {dict(sorted(status.items()))}; "
          f"R {settings['R']}, {settings['versions']}")


if __name__ == "__main__":
    main()
