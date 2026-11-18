"""Source data of Extended Data Fig. 2a, the shared-space rows of Extended Data Fig. 2b and
Supplementary Table 1: the E-test and pertscan one component at a time.

- Extended Data Fig. 2a (Santinha): validated (of 12) and non-validated (of 72) pairs called, AP
  and AUROC, for the E-test on all-gene and highly-variable-gene (HVG) PCAs (50 and 100 PCs) and
  on the 2,000 HVGs without PCA, for the shared-space ablation (pertscan's null and SAM FDR on the
  energy distance in a shared PCA: 50 PCs, target kept; 100 PCs, own target excluded) and for
  pertscan itself.
- Extended Data Fig. 2b, shared-space rows: perturbations called by the ablation per dataset (all
  partitions pooled) and its calls of true-negative perturbations.
- Supplementary Table 1 (Santinha, 100 PCs): every combination of PCA basis (all genes; 2,000
  HVGs), statistic (l2, E-distance, energy), permutation null (arm against control, the E-test's;
  cell-type shuffle, pertscan's) and calibration (permutation p with Benjamini-Hochberg, the
  E-test's; z with SAM-style FDR, pertscan's), with the share of control pseudo-perturbations with
  p < 0.05 (1,800 per basis, statistic and null) and of null families with a call (600), Wilson
  95% intervals. The printed table gives, per basis and statistic, the range over the four null
  and calibration combinations.

Writes into --out-dir: ed_fig2a_santinha_variants.tsv, ed_fig2b_shared_space.tsv,
supp_table1_combinations.tsv (24 rows), supp_table1_pseudo_calibration.tsv (12 rows),
supp_table1.tsv (the 6 printed rows) and text_numbers.tsv. Reads only the files of inputs.tsv.

    python -m analyses.etest_ablations.summarise --inputs <deposit root> --out-dir out
"""
import argparse
import os
from pathlib import Path

import pandas as pd

from analyses.common.deposit import Inputs
from analyses.common.intervals import wilson

HERE = Path(__file__).resolve().parent
DEP = "analyses/etest_ablations"
VARIANTS = f"{DEP}/santinha/santinha_variants_summary.tsv"
FIG1E_SUMMARY = f"{DEP}/santinha/fig1e_summary.tsv"
SANTINHA_MAIN = f"{DEP}/santinha/santinha_main.tsv"
SHI_CALLS = f"{DEP}/shared_space/shi_calls.tsv"
OTHER_CALLS = f"{DEP}/shared_space/summary_calls.tsv"
FACTORIAL = f"{DEP}/decomposition/factorial.tsv"
PSEUDO = f"{DEP}/decomposition/pseudo_arm_calibration.tsv"
FAMILIES = f"{DEP}/decomposition/pseudo_arm_families.tsv"

HVG_NO_PCA = "E-test HVG gene space BH q<.05 (2,000 HVGs, no PCA)"
HVG_NO_PCA_RANK = "E-test HVG gene space -log10 p"
SANTINHA_ROWS = [("shared PCA, 50 PCs", "shared PCA energy, 50 PC, target kept"),
                 ("shared PCA, 100 PCs", "shared PCA energy, 100 PC, own target excluded"),
                 ("selected genes", "PertScan published labels (top-100 L2, target kept)")]
SHARED_METHODS = {"shi": {"shared_50": "energy, 50 PC, target kept",
                          "shared_100": "energy, 100 PC, own target excluded"},
                  "other": {"shared_50": "energy, 50 PC, target kept",
                            "shared_100": "energy, 100 PC, exclusion set deleted"}}
BASIS = {"ps": "all-gene PCA", "et": "HVG PCA"}
STAT = {"l2": "ℓ2", "edist": "E-distance", "energy": "energy"}
NULL = {"n1": "arm vs control", "n2": "cell-type shuffle"}
CAL = {"p+BH": "p + BH", "z+SAM": "z + SAM"}


def read(inp, rel, **kw):
    return pd.read_csv(inp.path(rel), sep="\t", **kw)


# ---------------------------------------------------------------------------- Extended Data Fig. 2a
def santinha_variants(inp):
    v = read(inp, VARIANTS).set_index("variant")
    s = read(inp, FIG1E_SUMMARY)
    sm = read(inp, SANTINHA_MAIN).set_index("method")

    def fig1e(metric, method):
        r = s[(s.metric == metric) & (s.method == method) & (s.scope == "all 84 pairs")]
        assert len(r) == 1, (metric, method)
        return r.iloc[0]

    rows = []
    for label, key, main in (("all-gene PCA, 50 PCs", "all_50", True),
                             ("all-gene PCA, 100 PCs", "all_100", False),
                             ("HVG PCA, 50 PCs", "hvg_50", False),
                             ("HVG PCA, 100 PCs", "hvg_100", False)):
        r = v.loc[key]
        rows.append(dict(family="E-test", setting=label, main=main, validated=int(r.validated_bh),
                         nonvalidated=int(r.nonvalidated_bh), AP=float(r.ap), AUROC=float(r.auroc),
                         source=f"santinha_variants_summary.tsv: {key}"))
    rows.append(dict(
        family="E-test", setting="2,000 HVGs, no PCA", main=False,
        validated=int(fig1e("validated pairs called", HVG_NO_PCA).value_numeric),
        nonvalidated=int(fig1e("non-validated pairs called", HVG_NO_PCA).value_numeric),
        AP=float(fig1e("AP validated vs not (pooled)", HVG_NO_PCA_RANK).value_numeric),
        AUROC=float(fig1e("AUROC validated vs not (pooled)", HVG_NO_PCA_RANK).value_numeric),
        source="fig1e_summary.tsv: E-test HVG gene space"))
    for label, method in SANTINHA_ROWS:
        r = sm.loc[method]
        rows.append(dict(family="PertScan", setting=label, main=label == "selected genes",
                         validated=int(r["validated recovered (of 12)"]),
                         nonvalidated=int(r["non-validated called (of 72)"]),
                         AP=float(r["AP (pooled z, 84 arms)"]), AUROC=float(r["AUROC"]),
                         source=f"santinha_main.tsv: {method}"))
    df = pd.DataFrame(rows)
    for setting, key in (("shared PCA, 50 PCs", "sharedPCA_50"),
                         ("shared PCA, 100 PCs", "sharedPCA_100tx"), ("selected genes",
                                 "PertScan")):
        assert df.loc[df.setting == setting, "validated"].item() == int(v.loc[key, "validated_bh"])
    return df


# ---------------------------------------------------------------------------- Extended Data Fig. 2b
def shared_space(inp):
    """Calls of the shared-space ablation per dataset, all partitions pooled."""
    rows = []
    shi = read(inp, SHI_CALLS)
    sa = shi[shi.cell_type == "all"].set_index("method")
    rec = dict(dataset="Shi", pertscan_in_source=int(sa.calls["PertScan labels (410 set)"]))
    for col, meth in SHARED_METHODS["shi"].items():
        rec[col] = int(sa.loc[meth, "calls"])
        rec[f"{col}_true_negatives"] = int(sa.loc[meth, "nontargeting called"])
    rows.append(rec)
    sm = read(inp, SANTINHA_MAIN).set_index("method")      # Santinha: every call is one of 84 pairs
    rows.append(dict(dataset="Santinha", pertscan_in_source=int(sm.loc[SANTINHA_ROWS[2][1],
            "calls"]),
                     shared_50=int(sm.loc[SANTINHA_ROWS[0][1], "calls"]),
                     shared_100=int(sm.loc[SANTINHA_ROWS[1][1], "calls"])))
    oth = read(inp, OTHER_CALLS)
    for name, disp in (("Frangieh", "Frangieh"), ("Replogle", "Replogle essential")):
        t = oth[(oth.dataset == name) & (oth.partition == "all")].set_index("method")
        rec = dict(dataset=disp, pertscan_in_source=int(t.loc["PertScan labels", "calls"]))
        for col, meth in SHARED_METHODS["other"].items():
            rec[col] = int(t.loc[meth, "calls"])
            rec[f"{col}_true_negatives"] = int(t.loc[meth, "nontargeting_called"])
        rows.append(rec)
    cols = ["dataset", "shared_50", "shared_100", "shared_50_true_negatives",
            "shared_100_true_negatives", "pertscan_in_source"]
    return pd.DataFrame(rows)[cols]


# ---------------------------------------------------------------------------- Supplementary Table 1
def pseudo_calibration(inp):
    """Pseudo-perturbations with p < 0.05 and null families with a call, pooled over cell types."""
    cal = read(inp, PSEUDO)
    fam = read(inp, FAMILIES)
    rows = []
    for (b, nu, st), g in cal.groupby(["basis", "null", "stat"], sort=False):
        n = int(g.n_pseudo.sum())
        k = int(round((g.frac_p_lt_05 * g.n_pseudo).sum()))
        f = fam[(fam.basis == b) & (fam.null == nu) & (fam.stat == st)]
        nf = int(f.n_families.sum())
        kb = int(round((f.frac_families_any_call_BH * f.n_families).sum()))
        ks = int(round((f.frac_families_any_call_SAM * f.n_families).sum()))
        rows.append(dict(basis=b, null=nu, stat=st, n_pseudo=n, k_p_lt_05=k, rate_p_lt_05=k / n,
                         lo=wilson(k, n)[0], hi=wilson(k, n)[1], n_families=nf,
                         k_any_BH=kb, rate_any_BH=kb / nf, lo_BH=wilson(kb, nf)[0],
                         hi_BH=wilson(kb, nf)[1], k_any_SAM=ks, rate_any_SAM=ks / nf,
                         lo_SAM=wilson(ks, nf)[0], hi_SAM=wilson(ks, nf)[1]))
    return pd.DataFrame(rows)


def combinations(inp, c):
    """The 24 combinations of basis, statistic, null and calibration."""
    f = read(inp, FACTORIAL)
    rows = []
    for b in ("ps", "et"):
        for s in ("l2", "edist", "energy"):
            for n in ("n1", "n2"):
                cal = c[(c.basis == b) & (c.stat == s) & (c["null"] == n)].iloc[0]
                for k in ("p+BH", "z+SAM"):
                    r = f[(f.basis == b) & (f.statistic == s) & (f["null"] == n)
                          & (f.calibration == k)].iloc[0]
                    fam = "BH" if k == "p+BH" else "SAM"
                    tag = ""
                    if (s, n, k) == ("edist", "n1", "p+BH"):
                        tag = "E-test, as first run" if b == "et" else "E-test, all-gene PCA"
                    if (b, s, n, k) in (("ps", "energy", "n2", "z+SAM"), ("ps", "l2", "n2",
                            "z+SAM")):
                        tag = "PertScan, shared PCA"
                    rows.append(dict(
                        basis=BASIS[b], statistic=STAT[s], null=NULL[n], calibration=CAL[k],
                        validated_called_of_12=int(r.validated_called),
                        nonvalidated_called_of_72=int(r.nonvalidated_called),
                        AP=float(r.AP), AUROC=float(r.AUROC),
                        pseudo_p_lt_05=float(cal.rate_p_lt_05), pseudo_p_lt_05_lo=float(cal.lo),
                        pseudo_p_lt_05_hi=float(cal.hi), n_pseudo=int(cal.n_pseudo),
                        null_family_any_call=float(cal[f"rate_any_{fam}"]),
                        null_family_any_call_lo=float(cal[f"lo_{fam}"]),
                        null_family_any_call_hi=float(cal[f"hi_{fam}"]),
                        n_families=int(cal.n_families), corresponds_to=tag))
    return pd.DataFrame(rows)


def printed_table(t):
    """Per basis and statistic, the range over the four null and calibration combinations."""
    rows = []
    for (basis, st), g in t.groupby(["basis", "statistic"], sort=False):
        r = dict(basis=basis, statistic=st)
        for col, src in (("validated_called_of_12", "validated_called_of_12"),
                         ("nonvalidated_called_of_72", "nonvalidated_called_of_72"),
                         ("AP", "AP"), ("pseudo_p_lt_05", "pseudo_p_lt_05")):
            r[f"{col}_min"] = g[src].min()
            r[f"{col}_max"] = g[src].max()
        rows.append(r)
    return pd.DataFrame(rows)


def text_numbers(va, sh):
    rows = []
    v = va.set_index("setting")
    for setting, lab in (("all-gene PCA, 50 PCs", "E-test, 50 PCs"),
                         ("all-gene PCA, 100 PCs", "E-test, 100 PCs"),
                         ("shared PCA, 50 PCs", "shared-space ablation, 50 PCs"),
                         ("shared PCA, 100 PCs", "shared-space ablation, 100 PCs")):
        rows.append(dict(item="Extended Data Fig. 2a",
                         quantity=f"Santinha: validated pairs called by the {lab} (of 12)",
                         value=int(v.loc[setting, "validated"])))
    for r in sh.itertuples(index=False):
        for col in ("shared_50", "shared_100"):
            rows.append(dict(item="Extended Data Fig. 2b",
                             quantity=f"{r.dataset}: calls of the shared-space ablation, "
                                      f"{col.split('_')[1]} PCs", value=getattr(r, col)))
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
    va = santinha_variants(inp)
    sh = shared_space(inp)
    cal = pseudo_calibration(inp)
    comb = combinations(inp, cal)
    tables = {"ed_fig2a_santinha_variants.tsv": va, "ed_fig2b_shared_space.tsv": sh,
              "supp_table1_pseudo_calibration.tsv": cal, "supp_table1_combinations.tsv": comb,
              "supp_table1.tsv": printed_table(comb), "text_numbers.tsv": text_numbers(va, sh)}
    for name, df in tables.items():
        df.to_csv(os.path.join(a.out_dir, name), sep="\t", index=False)
        print(f"[summarise] {name}: {len(df)} rows")


if __name__ == "__main__":
    main()
