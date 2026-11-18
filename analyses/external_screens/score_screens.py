"""Calls, call groups and independent endpoints of pertscan and the E-test in eight further screens.

For each screen of Supplementary Table 3 this joins every perturbation's pertscan q-value (full
null) with its E-test q-value (50 PCs of all genes, own target kept, BH within each testing family),
forms the call groups at q < 0.05 (both tests, pertscan only, E-test only, neither) and scores both
tests against the screen's independent endpoints. A perturbation is one (testing family,
perturbation) pair, as both tests test it.
- Binary endpoints: recall of the positives with an exact (Clopper-Pearson) 95% CI, precision,
  and an exact McNemar test (two-sided binomial test at 0.5) of the positives that only one test
  calls. Tian's endpoints are scored on the perturbations that match exactly one row of the
  study's endpoint table (match tier primary_single_row).
- Continuous endpoints: rank-biserial correlation 2 U / (n1 n0) - 1 of the absolute endpoint
  value, U the Mann-Whitney statistic of the n1 called against the n0 uncalled perturbations.

Inputs (one folder each):
  --pertscan-dir   <study>_all_arms_shi_recipe.tsv (input, partition, perturbation,
                   shi_recipe_full_q, shi_recipe_full); Tian's table holds both Tian screens
  --etest-dir      <screen>/etest_target_kept_by_arm.tsv (collect_families.py)
  --endpoint-dir   <study>_orthogonal_arm_endpoints.tsv (input, partition, perturbation,
                   endpoint, type, value) and tian_endpoint_matches.tsv
Outputs (--out-dir, a new folder): external_calls.tsv (per screen), external_validation_binary.tsv
and external_validation_continuous.tsv (per screen and endpoint).

Example:
    python -m analyses.external_screens.score_screens --pertscan-dir pertscan \\
        --etest-dir etest --endpoint-dir endpoints --out-dir results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

SCREENS = ["datlinger", "jost", "norman", "papalexi", "schmidt", "shifrut", "tian_CRISPRi",
           "tian_CRISPRa"]
STUDIES = ["datlinger", "jost", "norman", "papalexi", "schmidt", "shifrut", "tian"]
KEY = ["input", "partition", "perturbation"]
ALPHA = 0.05                       # a call is q < 0.05, for both tests
MATCH_TIER = "primary_single_row"  # Tian: perturbations that match exactly one endpoint row
GROUPS = ("both", "pertscan_only", "etest_only", "neither")
MATCHES_FILE = "tian_endpoint_matches.tsv"


def study_of(screen):
    return "tian" if screen.startswith("tian_") else screen


def pertscan_file(study):
    return f"{study}_all_arms_shi_recipe.tsv"


def etest_file(screen):
    return f"{screen}/etest_target_kept_by_arm.tsv"


def endpoint_file(study):
    return f"{study}_orthogonal_arm_endpoints.tsv"


def read_table(path):
    """A per-perturbation table with its partition and perturbation labels kept as strings."""
    d = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""],
                    dtype={"partition": str})
    d["perturbation"] = d.perturbation.astype(str)
    return d


def read_endpoints(path):
    return pd.read_csv(path, sep="\t", dtype={"value": str, "partition": str, "perturbation": str})


def truthy(s):
    return s.astype(str).str.strip().eq("True").to_numpy()


def read_inputs(pertscan_paths, etest_paths, endpoint_paths, matches_path):
    """Read the inputs from {study: path}, {screen: path}, {study: path} and a path."""
    return ({s: read_table(p) for s, p in pertscan_paths.items()},
            {s: read_table(p) for s, p in etest_paths.items()},
            {s: read_endpoints(p) for s, p in endpoint_paths.items()},
            pd.read_csv(matches_path, sep="\t"))


def per_perturbation_calls(pertscan, etest, screens=SCREENS):
    """One row per (screen, family, perturbation): cells, controls, both tests' q-values and calls.

    pertscan  {study: pertscan table}; etest  {screen: E-test table}. Checks that both tests tested
    the same perturbations, that each stored call is q < 0.05 and that the E-test's q-values are BH
    within each family.
    """
    frames = []
    for screen in screens:
        p = pertscan[study_of(screen)]
        p = p[p["input"].astype(str) == screen]
        e = etest[screen].assign(input=screen)
        for fam, g in e.groupby("partition", sort=False):
            q = multipletests(g.pvalue.to_numpy(), method="fdr_bh")[1]
            assert np.allclose(q, g.q_bh.to_numpy(), rtol=0, atol=1e-15), (screen, fam)
        assert np.array_equal(truthy(e.call_bh), (e.q_bh < ALPHA).to_numpy()), screen
        p_call = (p.shi_recipe_full_q < ALPHA).to_numpy()
        assert np.array_equal(truthy(p.shi_recipe_full), p_call), screen
        m = p[KEY + ["shi_recipe_full_q"]].merge(
            e[KEY + ["n", "n_control", "pvalue", "q_bh"]], on=KEY, how="outer", validate="1:1",
            indicator=True)
        assert len(p) == len(e) == len(m) and (m["_merge"] == "both").all(), \
            f"{screen}: pertscan and the E-test tested different perturbations"
        frames.append(pd.DataFrame({
            "input": screen, "partition": m.partition, "perturbation": m.perturbation, "n": m.n,
            "n_control": m.n_control, "pertscan_q": m.shi_recipe_full_q, "etest_p": m.pvalue,
            "etest_q": m.q_bh, "pertscan": (m.shi_recipe_full_q < ALPHA).to_numpy(),
            "etest": (m.q_bh < ALPHA).to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def call_groups(calls):
    """Per screen: perturbations, families, controls per family, calls and call groups."""
    rows = []
    for screen, g in calls.groupby("input", sort=False):
        P, E = g.pertscan.to_numpy(bool), g.etest.to_numpy(bool)
        ctrl = g.groupby("partition").n_control.agg(["min", "max"])
        assert (ctrl["min"] == ctrl["max"]).all(), f"{screen}: one control group per family"
        rows.append(dict(input=screen, arms=len(g), families=g.partition.nunique(),
                         controls_min=int(ctrl["min"].min()), controls_max=int(ctrl["max"].max()),
                         pertscan=int(P.sum()), etest=int(E.sum()), both=int((P & E).sum()),
                         pertscan_only=int((P & ~E).sum()), etest_only=int((~P & E).sum()),
                         neither=int((~P & ~E).sum()), agreement=float((P == E).mean())))
    return pd.DataFrame(rows)


def scored_endpoints(endpoints, matches, studies=STUDIES):
    """The endpoint rows that are scored: binary rows (Tian's only for the primary_single_row
    matches) with their value as y, and continuous rows with their value as vnum."""
    V = pd.concat([endpoints[s] for s in studies], ignore_index=True)
    p = matches.match_tier == MATCH_TIER
    prim = set(zip("tian_" + matches.loc[p, "modality"], matches.loc[p, "library"],
                   matches.loc[p, "gene"], matches.loc[p, "endpoint"]))
    is_t = V["input"].str.startswith("tian")
    keep = ~is_t | pd.Series([k in prim for k in zip(V["input"], V["partition"], V["perturbation"],
                                                      V["endpoint"])])
    VB = V[keep & (V["type"] == "binary")].copy()
    VB["y"] = VB["value"].map({"True": True, "False": False})
    assert VB.y.notna().all(), "unparsed binary endpoint values"
    VC = V[V["type"] != "binary"].copy()
    VC["vnum"] = pd.to_numeric(VC["value"], errors="coerce")
    assert VC.vnum.notna().all(), "unparsed continuous endpoint values"
    return VB, VC


def clopper_pearson(k, n):
    """Exact 95% interval of a binomial proportion k / n; (nan, nan) when n is 0."""
    if n == 0:
        return (np.nan, np.nan)
    return (0.0 if k == 0 else stats.beta.ppf(.025, k, n - k + 1),
            1.0 if k == n else stats.beta.ppf(.975, k + 1, n - k))


def rank_biserial(v, called):
    """2 U / (n1 n0) - 1 of v between the called entries (U of these) and the uncalled ones; nan if
    a side is empty."""
    n1, n0 = int(called.sum()), int((~called).sum())
    if not (n1 and n0):
        return np.nan
    U = stats.mannwhitneyu(v[called], v[~called], alternative="two-sided").statistic
    return float(2 * U / (n1 * n0) - 1)


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p of b against c discordant pairs; nan without discordant pairs."""
    return float(stats.binomtest(b, b + c, .5).pvalue) if b + c else np.nan


def binary_validation(VB, calls):
    """One record per screen and binary endpoint, at full precision."""
    VB = VB.merge(calls, on=KEY, how="left", validate="m:1")
    assert VB.pertscan.notna().all(), "an endpoint perturbation was not tested"
    rows = []
    for (screen, ep), g in VB.groupby(["input", "endpoint"], sort=False):
        P, E = g.pertscan.astype(bool).values, g.etest.astype(bool).values
        y = g.y.astype(bool).values
        rec = dict(input=screen, endpoint=ep, n=len(g), positives=int(y.sum()),
                   prevalence=float(y.mean()))
        for name, msk in zip(GROUPS, (P & E, P & ~E, ~P & E, ~P & ~E)):
            rec[f"{name}_positives"] = int(y[msk].sum())
            rec[f"{name}_n"] = int(msk.sum())
        for meth, c in (("pertscan", P), ("etest", E)):
            kk, nn = int((c & y).sum()), int(y.sum())
            lo, hi = clopper_pearson(kk, nn)
            rec[f"{meth}_called"] = int(c.sum())
            rec[f"{meth}_called_positives"] = kk
            rec[f"{meth}_recall"] = kk / nn if nn else np.nan
            rec[f"{meth}_recall_ci_low"], rec[f"{meth}_recall_ci_high"] = lo, hi
            rec[f"{meth}_precision"] = kk / int(c.sum()) if c.sum() else np.nan
        b, c = int((P & ~E & y).sum()), int((~P & E & y).sum())
        rec["discordant_positives_pertscan_only"], rec["discordant_positives_etest_only"] = b, c
        rec["mcnemar_exact_p"] = mcnemar_exact(b, c)
        rows.append(rec)
    return pd.DataFrame(rows)


def continuous_validation(VC, calls):
    """One record per screen and continuous endpoint: calls and rank-biserial of |value| per
    test."""
    VC = VC.merge(calls, on=KEY, how="left", validate="m:1")
    assert VC.pertscan.notna().all(), "an endpoint perturbation was not tested"
    rows = []
    for (screen, ep), g in VC.groupby(["input", "endpoint"], sort=False):
        v = g["vnum"].astype(float).abs().values
        rec = dict(input=screen, endpoint=ep, n=len(g))
        for meth, c in (("pertscan", g.pertscan.astype(bool).values),
                        ("etest", g.etest.astype(bool).values)):
            rec[f"{meth}_called"] = int(c.sum())
            rec[f"{meth}_rank_biserial"] = rank_biserial(v, c)
        rows.append(rec)
    return pd.DataFrame(rows)


def score(pertscan, etest, endpoints, matches):
    """Per-perturbation calls, call groups, binary and continuous endpoint records."""
    calls = per_perturbation_calls(pertscan, etest)
    VB, VC = scored_endpoints(endpoints, matches)
    return calls, call_groups(calls), binary_validation(VB, calls), continuous_validation(VC, calls)


# --------------------------------------------------------------------- the three output tables
def calls_table(G):
    out = G.rename(columns={"etest": "etest_target_kept"})[
        ["input", "arms", "families", "pertscan", "etest_target_kept", "both", "pertscan_only",
         "etest_only", "neither", "agreement"]].copy()
    out["agreement"] = [round(a, 3) for a in out.agreement]
    return out


def binary_table(B):
    rows = []
    for r in B.to_dict("records"):
        rec = dict(input=r["input"], endpoint=r["endpoint"], n=r["n"], positives=r["positives"],
                   prevalence=round(r["prevalence"], 3))
        for name in GROUPS:
            rec[name] = f"{r[f'{name}_positives']}/{r[f'{name}_n']}"
        for meth in ("pertscan", "etest"):
            kk, nn, called = r[f"{meth}_called_positives"], r["positives"], r[f"{meth}_called"]
            lo, hi = r[f"{meth}_recall_ci_low"], r[f"{meth}_recall_ci_high"]
            rec[f"{meth}_recall"] = f"{kk}/{nn} ({lo:.2f}-{hi:.2f})" if nn else "-"
            rec[f"{meth}_precision"] = f"{kk}/{called}" if called else "-"
        b, c = r["discordant_positives_pertscan_only"], r["discordant_positives_etest_only"]
        rec["discordant_pos_P_E"] = f"{b}:{c}"
        rec["mcnemar_exact_p"] = round(r["mcnemar_exact_p"], 3) if b + c else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def continuous_table(Cc):
    return Cc[["input", "endpoint", "n", "pertscan_called", "pertscan_rank_biserial",
               "etest_called", "etest_rank_biserial"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pertscan-dir", required=True,
                    help="folder of the <study>_all_arms_shi_recipe.tsv tables")
    ap.add_argument("--etest-dir", required=True,
                    help="folder of the <screen>/etest_target_kept_by_arm.tsv tables")
    ap.add_argument("--endpoint-dir", required=True,
                    help="folder of the <study>_orthogonal_arm_endpoints.tsv tables and of "
                         "tian_endpoint_matches.tsv")
    ap.add_argument("--out-dir", required=True, help="new folder for the three tables")
    a = ap.parse_args(argv)
    pdir, edir, ndir = Path(a.pertscan_dir), Path(a.etest_dir), Path(a.endpoint_dir)
    inputs = read_inputs({s: pdir / pertscan_file(s) for s in STUDIES},
                         {s: edir / etest_file(s) for s in SCREENS},
                         {s: ndir / endpoint_file(s) for s in STUDIES}, ndir / MATCHES_FILE)
    calls, G, B, Cc = score(*inputs)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    calls_table(G).to_csv(out / "external_calls.tsv", sep="\t", index=False)
    binary_table(B).to_csv(out / "external_validation_binary.tsv", sep="\t", index=False)
    continuous_table(Cc).to_csv(out / "external_validation_continuous.tsv", sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(calls_table(G).to_string(index=False))
    print(binary_table(B).to_string(index=False))
    print(continuous_table(Cc).to_string(index=False))


if __name__ == "__main__":
    main()
