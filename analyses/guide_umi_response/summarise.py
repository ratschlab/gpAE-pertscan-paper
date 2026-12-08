"""Source data of Supplementary Fig. 2: does a cell's guide UMI count track its response?

Per (cell type, perturbation) pair: Spearman rho between each guide-labelled cell's cross-fitted
perturbation score (top-50 signature, analyses/posterior_response/response_score.py) and its guide
UMI count, over the pair's guide-labelled cells that have a UMI value; pairs with fewer than 20 such
cells are left out. Also the partial rho given log10 library size (guide UMI counts grow with
library size) and the rho of the UMI count with library size. Santinha (a): guide-RNA UMIs per cell
(`gRNA_umi_count`); its 12 arrayed-validated pairs by DEG tier and the other 72 as ND. Shi (b):
UMIs of the assigned guide (`guide_umi_top`); pertscan tiers.

Reads only the files listed in inputs.tsv, from a data-deposit root, and writes:
  supp_fig2a_santinha_per_pair.tsv  Supplementary Fig. 2a: one row per Santinha pair
  supp_fig2b_shi_per_pair.tsv       Supplementary Fig. 2b: one row per Shi pair
  supp_fig2_group_summary.tsv       Supplementary Fig. 2a, 2b: per dataset and tier, the pairs,
                                    median and quartiles of rho, medians of the partial rho and of
                                    the UMI count's rho with library size
  text_numbers.tsv                  the pairs per tier printed in the caption

Example (from the repository root):
  python -m analyses.guide_umi_response.summarise --inputs <deposit root> --out-dir <dir>
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analyses.common.deposit import Inputs

HERE = Path(__file__).resolve().parent
FEATURES = "analyses/posterior_response/response_score"
UMI = "analyses/guide_umi_response/guide_umi"
UMI_COL = {"santinha": "gRNA_umi_count", "shi": "guide_umi_top"}
NAME = {"santinha": "Santinha", "shi": "Shi"}
MIN_CELLS_WITH_UMI = 20
GROUPS = ["STRONG", "MID", "WEAK", "ND"]
PANEL = {"santinha": "Supplementary Fig. 2a", "shi": "Supplementary Fig. 2b"}


def spear(x, y):
    """Spearman rho; NaN when either variable is constant."""
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spear(x, y, z):
    """Spearman of x and y after removing a linear fit on rank(z) from both ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.c_[np.ones_like(rz), rz]
    with np.errstate(all="ignore"):           # spurious matmul warnings of some BLAS builds
        ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
        ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if ex.std() == 0 or ey.std() == 0:
        return np.nan
    return float(np.corrcoef(ex, ey)[0, 1])


def pair_rhos(pos, umi_col, min_cells=MIN_CELLS_WITH_UMI):
    """One row per pair with at least min_cells guide-labelled cells that have a UMI value.
    pos: guide-labelled cells with columns ct, pert, z50, loglib and umi_col (NaN = no value)."""
    rows = []
    for (ct, pert), q in pos.groupby(["ct", "pert"], sort=False):
        q = q[q[umi_col].notna()]
        if len(q) < min_cells:
            continue
        rows.append(dict(cell_type=ct, perturbation=pert, n_cells=len(q),
                         rho=spear(q.z50.values, q[umi_col].values),
                         rho_partial_lib=partial_spear(q.z50.values, q[umi_col].values,
                                                       q.loglib.values),
                         rho_umi_lib=spear(q[umi_col].values, q.loglib.values),
                         median_umi=float(q[umi_col].median())))
    return pd.DataFrame(rows)


def per_pair(inp, ds):
    cells = pd.read_csv(inp.path(f"{FEATURES}/{ds}/cells.csv.gz"),
                        usecols=["idx", "obs_name", "ct", "pert", "is_ctrl", "loglib"])
    arr = np.load(inp.path(f"{FEATURES}/{ds}/arrays.npz"), allow_pickle=True)
    cells = cells.set_index("idx")
    pos = cells.loc[arr["pos_idx"]].copy()
    pos["z50"] = arr["z50_pos"]
    assert (~pos.is_ctrl).all()
    g = pd.read_csv(inp.path(f"{UMI}/guide_cols_{ds}.csv.gz"), usecols=["obs_name", UMI_COL[ds]])
    assert g.obs_name.is_unique
    pos = pos.merge(g, on="obs_name", how="left", validate="one_to_one")
    n_miss = int(pos[UMI_COL[ds]].isna().sum())
    r = pair_rhos(pos, UMI_COL[ds])
    if ds == "santinha":
        v = pd.read_csv(inp.path("labels/tables/santinha/validated_pairs.csv"))
        r = r.merge(v.rename(columns={"ed": "pos"}), on=["cell_type", "perturbation"], how="left",
                    validate="one_to_one")
        r["validated"] = r.pos.astype(bool)
        # the 12 validated pairs split by Wilcoxon DEG count (STRONG 4 / MID 5 / WEAK 3), the other
        # 72 ND
        t = pd.read_csv(inp.path("labels/tables/santinha/tiers.csv"))[["ct", "pert", "tier"]]
        t = t.rename(columns={"ct": "cell_type", "pert": "perturbation", "tier": "vtier"})
        assert t.vtier.value_counts().to_dict() == {"ND": 72, "MID": 5, "STRONG": 4, "WEAK": 3}
        r = r.merge(t, on=["cell_type", "perturbation"], how="left", validate="one_to_one")
        valid = r.vtier.isin(["WEAK", "MID", "STRONG"])
        assert (valid == r.validated).all(), "Santinha tiers != validated"
        r["group"] = r.vtier
    else:
        t = pd.read_csv(inp.path("labels/tables/shi/tiers.csv"))[["ct", "pert", "tier"]].rename(
            columns={"ct": "cell_type", "pert": "perturbation"})
        r = r.merge(t, on=["cell_type", "perturbation"], how="left", validate="one_to_one")
        r["group"] = r.tier
    assert r.group.notna().all()
    print(f"{NAME[ds]}: {len(pos):,} guide-labelled cells, {n_miss} without a guide UMI value, "
          f"{len(r)} pairs "
          f"(of {pos.groupby(['ct', 'pert']).ngroups})")
    return r


def group_summary(rs):
    out = []
    for ds, r in rs.items():
        for gname, q in r.groupby("group"):
            out.append(dict(dataset=NAME[ds], group=gname, n=len(q), median_rho=q.rho.median(),
                            q25=q.rho.quantile(.25), q75=q.rho.quantile(.75),
                            median_partial=q.rho_partial_lib.median(),
                            median_rho_umi_lib=q.rho_umi_lib.median()))
    return pd.DataFrame(out)


def text_numbers(rs):
    rows = []
    for ds, r in rs.items():
        for gname in GROUPS:
            rows.append(dict(item=PANEL[ds], quantity=f"{NAME[ds]}: pairs in {gname}",
                             value=int((r.group == gname).sum())))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="the data-deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check", action="store_true",
                    help="compare sizes and md5s with inputs.tsv first")
    a = ap.parse_args(argv)
    inp = Inputs(HERE, a.inputs, check=a.check)
    out = Path(a.out_dir)
    os.makedirs(out, exist_ok=True)
    rs = {ds: per_pair(inp, ds) for ds in ("santinha", "shi")}
    for ds, fname in (("santinha", "supp_fig2a_santinha_per_pair.tsv"),
                      ("shi", "supp_fig2b_shi_per_pair.tsv")):
        rs[ds].assign(dataset=NAME[ds]).to_csv(out / fname, sep="\t", index=False)
    group_summary(rs).to_csv(out / "supp_fig2_group_summary.tsv", sep="\t", index=False)
    text_numbers(rs).to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print(f"wrote 4 tables to {out}")


if __name__ == "__main__":
    main()
