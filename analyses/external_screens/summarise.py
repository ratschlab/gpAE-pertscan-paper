"""Source data of Supplementary Table 3: pertscan and the E-test in eight further published screens.

Reads the per-perturbation pertscan and E-test tables and the endpoint tables listed in inputs.tsv,
recomputes the calls, call groups and endpoint scores with score_screens.py, and writes

  supp_table3_external_screens.tsv  one row per screen, each printed cell its own column:
                                    perturbations (perturbation x testing family pairs), families,
                                    control cells per family (min, max), calls per test, the call
                                    groups, and the printed endpoint values with their denominators
                                    (up to two endpoints per screen)
  supp_table3_endpoints.tsv         one row per screen and endpoint, printed or not: positives,
                                    calls, recall with its exact 95% CI, precision, call groups,
                                    McNemar p, rank-biserial
  text_numbers.tsv                  the printed numbers that are derived by hand (item, quantity,
                                    value)

Values are at full precision. Run from the repository root:

    python -m analyses.external_screens.summarise --inputs <deposit root> --out-dir <dir>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyses.common.deposit import Inputs
from analyses.external_screens import score_screens as S

HERE = Path(__file__).resolve().parent
DEPOSIT = "analyses/external_screens"
ITEM = "Supplementary Table 3"

DISPLAY = {"datlinger": "Datlinger", "jost": "Jost", "norman": "Norman", "papalexi": "Papalexi",
           "schmidt": "Schmidt", "shifrut": "Shifrut", "tian_CRISPRi": "Tian CRISPRi",
           "tian_CRISPRa": "Tian CRISPRa"}
DESIGN = {"datlinger": "knockout, Jurkat", "jost": "titrated CRISPRi, K562",
          "norman": "CRISPRa, K562", "papalexi": "knockout, THP-1",
          "schmidt": "CRISPRa, primary T cells", "shifrut": "knockout, primary CD8 T cells",
          "tian_CRISPRi": "CRISPRi, iPSC-derived neurons",
          "tian_CRISPRa": "CRISPRa, iPSC-derived neurons"}
# The endpoints the table prints, per screen: (endpoint, printed as, measure). Measures:
#   recall                 called positives per test, of the endpoint's positives
#   rank_biserial          rank-biserial per test, of the perturbations with an endpoint value
#   calls                  calls per test among the perturbations with an endpoint value (too few to
#                          score)
#   most_positives_called  the most positives a test calls on any of the screen's endpoints
PRINTED = {
    "datlinger": [("CD25", "CD25 flow", "calls")],
    "jost": [("gamma_day5", "growth", "rank_biserial")],
    "norman": [("chosen_guide_fitness", "fitness", "rank_biserial")],
    "papalexi": [("PD-L1_same_cell", "PD-L1 protein (same cells)", "recall")],
    "schmidt": [("IFNG", "IFN-γ screen", "recall"), ("IL2", "IL-2 screen", "recall")],
    "shifrut": [("proliferation_TableS4 / D1_Stim", "proliferation (donor 1)", "recall"),
                ("proliferation_TableS4 / D2_Stim", "proliferation (donor 2)", "recall")],
    "tian_CRISPRi": [("all binary endpoints", "survival, flow", "most_positives_called")],
    "tian_CRISPRa": [("Survival_noAO_CRISPRa", "survival", "recall")],
}
COUNTS = ["n", "positives", "both_positives", "both_n", "pertscan_only_positives",
          "pertscan_only_n", "etest_only_positives", "etest_only_n", "neither_positives",
          "neither_n", "pertscan_called", "pertscan_called_positives", "etest_called",
          "etest_called_positives", "discordant_positives_pertscan_only",
          "discordant_positives_etest_only"]


def deposit_path(name):
    return f"{DEPOSIT}/{name}"


def load(inputs):
    return S.read_inputs(
        {s: inputs.path(deposit_path("pertscan/" + S.pertscan_file(s))) for s in S.STUDIES},
        {s: inputs.path(deposit_path("etest/" + S.etest_file(s))) for s in S.SCREENS},
        {s: inputs.path(deposit_path("endpoints/" + S.endpoint_file(s))) for s in S.STUDIES},
        inputs.path(deposit_path("endpoints/" + S.MATCHES_FILE)))


def endpoint_rows(B, Cc):
    """Binary and continuous records in one table, screen by screen, the printed ones flagged."""
    E = pd.concat([B.assign(type="binary"), Cc.assign(type="continuous")], ignore_index=True,
                  sort=False)
    order = np.argsort(E.input.map(S.SCREENS.index).to_numpy(), kind="stable")
    E = E.iloc[order].reset_index(drop=True)
    printed = {(s, ep): lab for s, eps in PRINTED.items() for ep, lab, _ in eps}
    E["printed_as"] = [printed.get((s, ep), "") for s, ep in zip(E.input, E.endpoint)]
    tian_i = (E.input == "tian_CRISPRi") & (E.type == "binary")
    E.loc[tian_i, "printed_as"] = PRINTED["tian_CRISPRi"][0][1]
    E["printed"] = E.printed_as != ""
    for c in COUNTS:
        E[c] = E[c].astype("Int64")
    E.insert(0, "screen", E.input.map(DISPLAY))
    E = E.rename(columns={"input": "screen_key"})
    first = ["screen", "screen_key", "endpoint", "type", "printed", "printed_as", "n"]
    return E[first + [c for c in E.columns if c not in first]]


def endpoint_value(E, screen, endpoint, measure):
    """(pertscan, E-test, denominator) of one printed endpoint."""
    if measure == "most_positives_called":
        g = E[(E.screen_key == screen) & (E.type == "binary")]
        return (int(g.pertscan_called_positives.max()), int(g.etest_called_positives.max()),
                np.nan)
    r = E[(E.screen_key == screen) & (E.endpoint == endpoint)]
    assert len(r) == 1, (screen, endpoint)
    r = r.iloc[0]
    if measure == "recall":
        return int(r.pertscan_called_positives), int(r.etest_called_positives), int(r.positives)
    if measure == "rank_biserial":
        return float(r.pertscan_rank_biserial), float(r.etest_rank_biserial), int(r.n)
    if measure == "calls":
        return int(r.pertscan_called), int(r.etest_called), int(r.n)
    raise ValueError(measure)


def screen_table(G, E):
    rows = []
    for r in G.to_dict("records"):
        s = r["input"]
        rec = dict(screen=DISPLAY[s], screen_key=s, design=DESIGN[s], perturbations=r["arms"],
                   families=r["families"], controls_per_family_min=r["controls_min"],
                   controls_per_family_max=r["controls_max"], pertscan_calls=r["pertscan"],
                   etest_calls=r["etest"], pertscan_only=r["pertscan_only"], both=r["both"],
                   etest_only=r["etest_only"], neither=r["neither"])
        for i in (1, 2):
            spec = PRINTED[s][i - 1] if i <= len(PRINTED[s]) else None
            ps, et, of = endpoint_value(E, s, spec[0], spec[2]) if spec else (np.nan,) * 3
            rec.update({f"endpoint{i}": spec[0] if spec else "",
                        f"endpoint{i}_printed_as": spec[1] if spec else "",
                        f"endpoint{i}_measure": spec[2] if spec else "",
                        f"endpoint{i}_pertscan": ps, f"endpoint{i}_etest": et,
                        f"endpoint{i}_of": of})
        rows.append(rec)
    return pd.DataFrame(rows, dtype=object)     # object columns: counts stay integers


def text_numbers(G, E):
    rows = [(ITEM, "further published screens", len(G)),
            (ITEM, "studies the screens come from", G.input.map(S.study_of).nunique())]
    d = E[(E.screen_key == "datlinger") & (E.endpoint == "CD25")].iloc[0]
    for test, col in (("pertscan", "pertscan_called"), ("E-test", "etest_called")):
        rows.append((ITEM, "Datlinger, CD25 flow, not scorable: calls among the perturbations with "
                           f"a CD25 value, {test}", int(d[col])))
    t = E[(E.screen_key == "tian_CRISPRi") & (E.type == "binary")]
    most = int(max(t.pertscan_called_positives.max(), t.etest_called_positives.max()))
    rows.append((ITEM, "Tian CRISPRi: most endpoint positives called by either test, over its "
                       f"{len(t)} endpoints (printed as at most 3)", most))
    return pd.DataFrame(rows, columns=["item", "quantity", "value"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare sizes and md5s with inputs.tsv first")
    a = ap.parse_args(argv)
    calls, G, B, Cc = S.score(*load(Inputs(HERE, a.inputs, check=a.check_md5)))
    E = endpoint_rows(B, Cc)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    screen_table(G, E).to_csv(out / "supp_table3_external_screens.tsv", sep="\t", index=False)
    E.to_csv(out / "supp_table3_endpoints.tsv", sep="\t", index=False)
    text_numbers(G, E).to_csv(out / "text_numbers.tsv", sep="\t", index=False)
    print("wrote supp_table3_external_screens.tsv, supp_table3_endpoints.tsv and "
          f"text_numbers.tsv to {out}")


if __name__ == "__main__":
    main()
