"""Source data of Extended Data Fig. 2c: the fraction of each gene-targeting perturbation's mean
expression change retained in the E-test's 50-PC space, by call group, for Shi, Frangieh and
Replogle essential.

The shares are those of `pc_capture.py`, joined into the master tables by
`analyses/pertscan_vs_etest/build_tables.py`; the call groups are the master tables' (pertscan SAM q
and E-test BH q < 0.05). True-negative perturbations are left out. A group of at least 10
perturbations is drawn as a box: median, quartiles (linear interpolation) and whiskers at the most
extreme values within 1.5 interquartile ranges of the box; smaller groups are drawn as points. The
dotted line of each dataset is its noise level: the median over its perturbations of the fraction
retained by a size-matched split of control cells.

Reads only the files listed in inputs.tsv; writes into --out-dir:
  ed_fig2c_shares.tsv       one row per gene-targeting perturbation
  ed_fig2c_boxes.tsv        per dataset and group: n, drawn as a box or as points, box statistics
  ed_fig2c_noise_level.tsv  per dataset: the noise level
  text_numbers.tsv          the medians quoted in the text

    python -m analyses.pc_capture.summarise --inputs <deposit root> --out-dir out
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
MASTER = "analyses/pertscan_vs_etest/master"
DATASETS = [("shi", "Shi"), ("frangieh", "Frangieh"), ("k562", "Replogle essential")]
CATS = ["both", "PertScan-only", "E-test-only", "neither"]
BOX_MIN_N = 10              # groups with fewer perturbations are drawn as points
WHIS = 1.5                  # whiskers: the most extreme values within 1.5 IQR of the box


def shares(inp):
    """Gene-targeting perturbations with their call group, captured share and noise share."""
    parts = []
    for key, name in DATASETS:
        m = pd.read_csv(inp.path(f"{MASTER}/master_{key}.tsv"), sep="\t")
        m = m[m.nontargeting.astype(str) != "True"]
        parts.append(pd.DataFrame({"dataset": name, "partition": m.partition, "perturbation": m.arm,
                                   "category": m.category, "share": m.pc_capture_share,
                                   "noise": m.pc_capture_noise_share}))
    return pd.concat(parts, ignore_index=True)


def box_stats(v, whis=WHIS):
    """Median, quartiles and whiskers as a box plot draws them (matplotlib's rule)."""
    v = np.asarray(v, float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo, hi = q1 - whis * iqr, q3 + whis * iqr
    inside_hi = v[v <= hi]
    inside_lo = v[v >= lo]
    whishi = inside_hi.max() if len(inside_hi) and inside_hi.max() >= q3 else q3
    whislo = inside_lo.min() if len(inside_lo) and inside_lo.min() <= q1 else q1
    return dict(median=med, q25=q1, q75=q3, whisker_low=whislo, whisker_high=whishi)


def boxes(p):
    rows = []
    for _, name in DATASETS:
        g = p[p.dataset == name]
        for cat in CATS:
            v = g[g.category == cat].share.dropna().values
            r = dict(dataset=name, category=cat, n=len(v), drawn_as="box" if len(v) >= BOX_MIN_N
                     else ("points" if len(v) else "none"))
            if len(v):
                r.update(box_stats(v))
                r.update(min=v.min(), max=v.max())
            rows.append(r)
    return pd.DataFrame(rows)


def noise_level(p):
    return pd.DataFrame([dict(dataset=name, noise_level=p[p.dataset == name].noise.median())
                         for _, name in DATASETS])


def text_numbers(b, nz):
    rows = []
    for r in b[b.category.isin(["both", "PertScan-only"])].itertuples(index=False):
        rows.append(dict(item="Extended Data Fig. 2c",
                         quantity=f"{r.dataset}: median fraction of {r.category} calls",
                         value=r.median))
    for r in nz.itertuples(index=False):
        rows.append(dict(item="Extended Data Fig. 2c", quantity=f"{r.dataset}: noise level",
                         value=r.noise_level))
    return pd.DataFrame(rows, dtype=object)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    os.makedirs(a.out_dir, exist_ok=True)
    p = shares(inp)
    b = boxes(p)
    nz = noise_level(p)
    for name, df in (("ed_fig2c_shares.tsv", p), ("ed_fig2c_boxes.tsv", b),
                     ("ed_fig2c_noise_level.tsv", nz), ("text_numbers.tsv", text_numbers(b, nz))):
        df.to_csv(os.path.join(a.out_dir, name), sep="\t", index=False)
        print(f"[summarise] {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
