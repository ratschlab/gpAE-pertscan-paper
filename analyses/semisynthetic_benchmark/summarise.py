"""Source-data tables of Fig. 1b, 1c, Extended Data Fig. 1a-d, Supplementary Fig. 1a-f and the
semi-synthetic screens of Supplementary Note 1: pertscan and the scPerturb E-test on the
semi-synthetic screens.

Reads only the files listed in ``inputs.tsv`` (the per-screen tables of the 80 set-A and 120 set-B
screens, the tables of ``aggregate.py``, ``tables_set_a.py``, ``tables_set_b.py``,
``pair_etest.py``, ``tables_by_level.py`` and ``etest_100_pcs.py``), and writes one table per
paper item into ``--out-dir``, plus ``text_numbers.tsv`` with the numbers printed in the text and
captions.

Set A (effect size) varies |log2 FC| between the planted perturbations of a screen, at one number of
affected genes per screen; set B (effect breadth) varies the number of affected genes, at one
|log2 FC| per screen.

    python -m analyses.semisynthetic_benchmark.summarise --inputs <deposit root> --out-dir out
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analyses.common.deposit import Inputs
from analyses.common.intervals import wilson

HERE = Path(__file__).resolve().parent
DEP = "analyses/semisynthetic_benchmark"
SCREENS = {1: f"{DEP}/screens/set_a", 2: f"{DEP}/screens/set_b"}
TABLES = f"{DEP}/tables"
AGG = f"{DEP}/aggregate"
SIM100 = f"{DEP}/etest_100_pcs/sim_per_arm.tsv"

SET_NAME = {1: "set A (effect size)", 2: "set B (effect breadth)"}
Q_LEVELS = [0.01, 0.05, 0.10, 0.20]
TOP_N = [50, 100, 250, 500, 1000]
SIZES = [25, 50, 100, 250, 500]          # cells per planted perturbation (meta.json probe_sizes)
PENETRANCE = 0.7                          # share of a planted perturbation's cells that respond
N_CONTROL = 773                           # control cells of every screen
POOL_FINGERPRINT = "013801e6e9a18c2a"     # the 23,679-cell pool every screen was drawn from
SET_B_LFC = {0.25: "set_b_L0p25", 0.5: "set_b_L0p5", 1.0: "set_b_L1"}
BAND_ORDER = ["[0,40)", "[40,75)", "[75,150)", "[150,350)", "[350,inf)"]
BAND_LABEL = {"[0,40)": "<40", "[40,75)": "40–75", "[75,150)": "75–150",
              "[150,350)": "150–350", "[350,inf)": "≥350"}
# the factor that varies between the screens of a set (meta.json key)
ACROSS = {1: "sparsities", 2: "lambdas"}


def read(inp, rel, **kw):
    return pd.read_csv(inp.path(rel), sep="\t", **kw)


# ----------------------------------------------------------------------------- the screens
def screen_files(inp, g, name):
    """Listed per-screen files of one set, in path order; the seed??? pattern leaves out the matched
    screens without responding cells (seed<nnn>_pi0)."""
    return inp.glob(f"{SCREENS[g]}/*/seed???/{name}")


def screen_tag(path):
    """'S10/seed009' for the per-screen file of a set-A screen."""
    p = Path(path)
    return f"{p.parent.parent.name}/{p.parent.name}"


def collect(inp):
    """Design levels and constants of the two sets, asserted against every screen's meta.json and
    sam_with_truth.tsv (Fig. 1b and the captions)."""
    meta, comp = {}, {}
    for g in (1, 2):
        ms = [json.load(open(f)) for f in screen_files(inp, g, "meta.json")]
        ts = [pd.read_csv(f, sep="\t") for f in screen_files(inp, g, "sam_with_truth.tsv")]
        assert len(ms) == len(ts)
        meta[g] = ms
        comp[g] = pd.DataFrame([dict(K=len(t), planted=int(t.is_planted.sum()),
                                     probe=int((t.role == "null_probe").sum()),
                                     real=int((t.role == "realistic").sum())) for t in ts])
    f = {}
    for g in (1, 2):
        ms = meta[g]
        one = lambda k: {json.dumps(m[k]) for m in ms}  # noqa: E731
        for k, v in [("n_genes", 11727), ("n_control", N_CONTROL), ("n_planted", 20),
                     ("penetrance", PENETRANCE), ("target_library_loss", 0.32), ("n_reps", 1001),
                     ("min_cells_per_perturbation", 25), ("control_in_shuffle", True),
                     ("probe_sizes", SIZES)]:
            assert one(k) == {json.dumps(v)}, (g, k, one(k))
        assert max(m["n_pool"] for m in ms) == 23679          # the extracted TH control pool
        assert {m["pool_fingerprint"] for m in ms} == {POOL_FINGERPRINT}
        f[g] = dict(n=len(ms), seeds=len({m["master_seed"] for m in ms}),
                    lam=sorted({l for m in ms for l in m["lambdas"]}),
                    S=sorted({s for m in ms for s in m["sparsities"]}),
                    crossing={m["crossing"] for m in ms},
                    n_pool=max(m["n_pool"] for m in ms), n_genes=ms[0]["n_genes"],
                    n_reps=ms[0]["n_reps"], library_loss=ms[0]["target_library_loss"],
                    min_cells=ms[0]["min_cells_per_perturbation"])
        c = comp[g]
        assert (c.planted == 20).all() and (c.probe == 30).all()
        f[g].update(K=(int(c.K.min()), int(c.K.max())),
                    null=(int((c.K - 20).min()), int((c.K - 20).max())),
                    real=(int(c.real.min()), int(c.real.max())))
    assert f[1]["crossing"] == {"magnitude_x_cells"} and f[2]["crossing"] == {"sparsity_x_cells"}
    assert f[1]["n"] == 80 and f[1]["seeds"] == 20 and f[2]["n"] == 120 and f[2]["seeds"] == 40
    assert f[1]["lam"] == [0.25, 0.5, 1.0, 2.0] and f[2]["lam"] == [0.25, 0.5, 1.0]
    assert f[1]["S"] == f[2]["S"] == [10, 50, 200, 1000]
    assert f[1]["K"] == f[2]["K"] == (123, 134)
    t23 = read(inp, f"{TABLES}/T23_etest_per_perturbation.tsv")
    f["etest_screens"] = t23.dataset.nunique()
    f["etest_S"] = sorted(t23.sparsity.unique().tolist())
    assert f["etest_screens"] == 15 and f["etest_S"] == [50, 200, 1000]
    return f


def first_median_screen(tabs):
    """The first screen, in the order given, whose number of perturbations K is the median K (the
    median truncated to an integer). Returns its key and K."""
    k_med = int(np.median([len(t) for t in tabs.values()]))
    return next(f for f in tabs if len(tabs[f]) == k_med), k_med


def screen_for_schematic(inp):
    """The screen drawn in Fig. 1b: the first set-A screen in path order with the median number of
    perturbations K. Returns its tag, K and its per-perturbation table."""
    files = screen_files(inp, 1, "sam_with_truth.tsv")
    assert len(files) == 80, len(files)
    tabs = {f: pd.read_csv(f, sep="\t", usecols=["perturbation", "role", "is_planted", "n_cells",
                                                 "lambda_log2fc", "n_affected_genes",
                                                 "penetrance"]) for f in files}
    f, k_med = first_median_screen(tabs)
    t = tabs[f]
    planted, probes, real = (t[t.role == r] for r in ("planted", "null_probe", "realistic"))
    assert len(planted) == 20 and planted.is_planted.all()
    assert (planted.penetrance == PENETRANCE).all()
    assert sorted(planted.n_cells) == sorted(SIZES * 4), "effect perturbations: not 4 x 5 sizes"
    assert len(probes) == 30 and sorted(probes.n_cells) == sorted(SIZES * 6)
    nulls = t[~t.is_planted]
    assert (nulls.penetrance == 0).all() and len(nulls) == len(probes) + len(real)
    return screen_tag(f), k_med, t


def fig1b(inp, f):
    """The schematic (one screen to scale) and its table."""
    tag, k, t = screen_for_schematic(inp)
    eff = t[t.is_planted].copy()
    # rows of the drawing: strongest effect on top; columns: 25 to 500 cells
    eff = eff.sort_values(["lambda_log2fc", "n_cells"], ascending=[False, True], kind="mergesort")
    eff = pd.DataFrame(dict(group="effect perturbation", perturbation=eff.perturbation,
                            role=eff.role, n_cells=eff.n_cells, log2fc=eff.lambda_log2fc,
                            de_genes=eff.n_affected_genes.astype("Int64"),
                            draw_order=np.arange(1, len(eff) + 1)))
    nul = t[~t.is_planted]
    # the null perturbations in descending order of size, row by row (ties keep the screen's order)
    order = np.argsort(-nul.n_cells.to_numpy(), kind="stable")
    nul = nul.iloc[order]
    nul = pd.DataFrame(dict(group="null perturbation", perturbation=nul.perturbation,
                            role=nul.role, n_cells=nul.n_cells, log2fc=np.nan,
                            de_genes=pd.array([pd.NA] * len(nul), dtype="Int64"),
                            draw_order=np.arange(1, len(nul) + 1)))
    ctl = pd.DataFrame([dict(group="control", perturbation="control", role="control",
                             n_cells=N_CONTROL, log2fc=np.nan, de_genes=pd.NA, draw_order=1)])
    ctl["de_genes"] = ctl.de_genes.astype("Int64")
    schematic = pd.concat([eff, nul, ctl], ignore_index=True)
    schematic.insert(0, "screen", f"set A {tag}")
    table = pd.DataFrame([
        dict(row=SET_NAME[1], quantity="|log2 FC| of the planted perturbations",
             values=", ".join(f"{x:g}" for x in f[1]["lam"])),
        dict(row=SET_NAME[2], quantity="DE genes of the planted perturbations",
             values=", ".join(f"{x:g}" for x in f[2]["S"])),
        dict(row="penetrance", quantity="share of a perturbation's cells that respond",
             values=f"{PENETRANCE:g}")])
    return schematic, table, (tag, k, t)


# ----------------------------------------------------------------------------- Fig. 1c
def etest_calls(t23):
    """BH (fdr_bh) over the perturbations of each screen on the 50-PC E-test p; pertscan call
    qval_l2_m100_sam < 0.05."""
    parts = []
    for ds, g in t23.groupby("dataset"):
        q_bh = multipletests(g.pvalue.values, method="fdr_bh")[1]
        parts.append(g.assign(et=q_bh < 0.05, ps=(g.qval_l2_m100_sam < 0.05).values))
    return pd.concat(parts)


def power_vs_etest(t23, t22=None, q4=None):
    """Pooled power, calls and false calls per number of affected genes; asserted against T22 (per
    screen) and Q4 (per level) when given."""
    t = etest_calls(t23)
    per = (t.assign(pl=t.is_planted, et_tp=t.et & t.is_planted, et_fp=t.et & ~t.is_planted,
                    ps_tp=t.ps & t.is_planted, ps_fp=t.ps & ~t.is_planted)
           .groupby("dataset").agg(S=("sparsity", "first"), planted=("pl", "sum"),
                                   et_calls=("et", "sum"), et_tp=("et_tp", "sum"),
                                   et_fp=("et_fp", "sum"), ps_calls=("ps", "sum"),
                                   ps_tp=("ps_tp", "sum"), ps_fp=("ps_fp", "sum")).reset_index())
    if t22 is not None:
        t22 = t22.assign(dataset="S" + t22.sparsity.astype(str) + "/" + t22.seed)
        m = per.merge(t22, on="dataset")
        assert len(m) == len(per) == len(t22)
        assert (m.et_calls == m.etest_BH_calls).all() and (m.et_tp == m.etest_BH_TP).all()
        assert (m.ps_calls == m.pertscan_calls).all() and (m.ps_tp == m.pertscan_TP).all()
    s = per.groupby("S")[["planted", "et_calls", "et_tp", "et_fp", "ps_calls", "ps_tp",
                          "ps_fp"]].sum()
    if q4 is not None:
        q4 = q4.set_index(["sparsity", "method"])
        for S in s.index:
            assert q4.loc[(S, "pertscan"), "n_called"] == s.loc[S, "ps_calls"]
            assert q4.loc[(S, "etest"), "n_called"] == s.loc[S, "et_calls"]
            for meth, key in (("pertscan", "ps_tp"), ("etest", "et_tp")):
                power = s.loc[S, key] / s.loc[S, "planted"]
                assert abs(q4.loc[(S, meth), "power"] - power) < 1e-12
    return s


def power_by(t23, var):
    """Planted perturbations only: called / n per (number of affected genes, level of var)."""
    t = etest_calls(t23)
    p = t[t.is_planted]
    return (p.groupby(["sparsity", var]).agg(n=("ps", "size"), ps_tp=("ps", "sum"),
                                             et_tp=("et", "sum")).reset_index())


def fig1c_left(inp):
    t23 = read(inp, f"{TABLES}/T23_etest_per_perturbation.tsv")
    t22 = read(inp, f"{TABLES}/T22_etest_vs_pertscan_per_dataset.tsv")
    q4 = read(inp, f"{TABLES}/Q4_etest_vs_pertscan_set_a_by_sparsity_EXACT.tsv")
    assert t23.dataset.nunique() == 15
    s = power_vs_etest(t23, t22, q4)
    ext = power_by(t23, "n_cells")
    tot = ext.groupby("sparsity")[["n", "ps_tp", "et_tp"]].sum()
    assert (tot.n.values == s.planted.values).all() and (tot.ps_tp.values == s.ps_tp.values).all()
    assert (tot.et_tp.values == s.et_tp.values).all()
    rows = []
    for test, k_tp in (("pertscan", "ps_tp"), ("E-test", "et_tp")):
        for S in s.index:
            k, n = int(s.loc[S, k_tp]), int(s.loc[S, "planted"])
            lo, hi = wilson(k, n)
            rows.append(dict(line="pooled", test=test, de_genes=int(S), n_planted=n, n_called=k,
                             power=k / n, ci_lo=lo, ci_hi=hi))
        for cells in (25, 500):        # the thin lines: fewest and most cells per perturbation
            r = ext[ext.n_cells == cells].set_index("sparsity").loc[s.index]
            for S in s.index:
                k, n = int(r.loc[S, k_tp]), int(r.loc[S, "n"])
                rows.append(dict(line=f"{cells} cells", test=test, de_genes=int(S), n_planted=n,
                                 n_called=k, power=k / n, ci_lo=np.nan, ci_hi=np.nan))
    return pd.DataFrame(rows), s


def per_screen_calls(inp, g):
    """One row per (screen, q): calls R and false calls V of pertscan at m = 100, re-derived from
    the per-screen tables, with the screen's level of the factor that varies between screens."""
    rows = []
    files = screen_files(inp, g, "sam_with_truth.tsv")
    for f in files:
        meta = json.load(open(Path(f).parent / "meta.json"))
        assert len(meta[ACROSS[g]]) == 1, (f, ACROSS[g])
        d = pd.read_csv(f, sep="\t", usecols=["qval_l2_m100_sam", "is_planted"])
        for q in Q_LEVELS:
            c = d.qval_l2_m100_sam < q
            rows.append(dict(screen=screen_tag(f), level=float(meta[ACROSS[g]][0]), q=q,
                             R=int(c.sum()), V=int((c & ~d.is_planted).sum())))
    return pd.DataFrame(rows), len(files)


def fig1c_right(inp):
    t02 = read(inp, f"{TABLES}/T02_calibration_pooled.tsv")
    t28 = read(inp, f"{TABLES}/T28_set_b_calibration.tsv")
    tabs = {1: t02[(t02.arm == "production") & (t02.top_n == 100)].set_index("q_level"),
            2: t28[(t28.arm == "pooled") & (t28.metric == "l2_m100")].set_index("q_level")}
    rows = []
    for g in (1, 2):
        tab = tabs[g].loc[Q_LEVELS]
        ps, nfiles = per_screen_calls(inp, g)
        tot = ps.groupby("q")[["R", "V"]].sum()
        for q in Q_LEVELS:   # re-derive sum V / sum R from the per-screen tables
            assert tot.loc[q, "R"] == tab.loc[q, "total_calls"]
            assert tot.loc[q, "V"] == tab.loc[q, "total_false"]
            assert abs(tot.loc[q, "V"] / tot.loc[q, "R"] - tab.loc[q, "realised_fdr"]) < 1e-12
        assert int(tab.n_screens.iloc[0]) == nfiles == {1: 80, 2: 120}[g]
        for q in Q_LEVELS:
            r = tab.loc[q]
            rows.append(dict(set=SET_NAME[g], m=100, q=q, realised_fdr=r.realised_fdr,
                             ci_lo=r.ci_lo, ci_hi=r.ci_hi, total_calls=int(r.total_calls),
                             total_false=int(r.total_false), n_screens=int(r.n_screens)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Extended Data Fig. 1
def calib(inp):
    """Realised FDR per (m, q) of both sets; set B's two stored routes must agree."""
    t02 = read(inp, f"{TABLES}/T02_calibration_pooled.tsv")
    t02 = t02[t02.arm == "production"]
    t28 = read(inp, f"{TABLES}/T28_set_b_calibration.tsv")
    t28 = t28[t28.arm == "pooled"]
    agg = read(inp, f"{AGG}/set_b_all/calibration.tsv")
    a = t28.pivot_table(index="top_n", columns="q_level", values="realised_fdr")
    b = agg.pivot_table(index="top_n", columns="q_level", values="realised_fdr")
    assert np.allclose(a.values, b.loc[a.index, a.columns].values, atol=1e-12)
    return {1: t02, 2: t28}


def ed_fig1a(cal):
    rows = []
    for g in (1, 2):
        t = cal[g].set_index(["top_n", "q_level"])
        for m in TOP_N:
            for q in Q_LEVELS:
                r = t.loc[(m, q)]
                rows.append(dict(set=SET_NAME[g], m=m, q=q, realised_fdr=r.realised_fdr,
                                 ci_lo=r.ci_lo, ci_hi=r.ci_hi, total_calls=int(r.total_calls),
                                 total_false=int(r.total_false), n_screens=int(r.n_screens)))
    return pd.DataFrame(rows)


def ed_fig1b(inp):
    t09 = read(inp, f"{TABLES}/T09_false_calls_by_null_perturbation_size.tsv")
    t09 = t09[(t09.arm == "production") & (t09.q_level == 0.05)]
    g2 = read(inp, f"{AGG}/set_b_all/null_calls_by_n.tsv")
    g2 = g2[g2.q_level == 0.05].copy()
    g2["top_n"] = g2.metric.str.replace("l2_m", "").astype(int)
    rows = []
    for g, t in ((1, t09), (2, g2)):
        t = t.set_index(["top_n", "n_band"])
        for m in TOP_N:
            for b in BAND_ORDER:
                r = t.loc[(m, b)]
                rows.append(dict(set=SET_NAME[g], m=m, null_cells=BAND_LABEL[b], band=b,
                                 n_tests=int(r.n_tests), n_called=int(r.n_called), rate=r.rate,
                                 false_calls_per_1000=r.rate * 1000))
    return pd.DataFrame(rows)


def power_surface(inp):
    t04 = read(inp, f"{TABLES}/T04_power_surface_full.tsv")
    return t04[t04.arm == "production"]


def ed_fig1c(ps):
    sub = ps[(ps.top_n == 100) & (ps.q_level == 0.05)]
    rows = []
    for S in (10, 50, 200, 1000):
        s = sub[sub.sparsity == S]
        n = s.n_trials.unique()
        assert len(n) == 1 and n[0] == 20, n      # 20 screens x 1 perturbation per cell
        for lam in (2.0, 1.0, 0.5, 0.25):
            for cells in SIZES:
                r = s[(s.lambda_log2fc == lam) & (s.n_cells == cells)]
                assert len(r) == 1
                r = r.iloc[0]
                rows.append(dict(de_genes=S, log2fc=lam, cells=cells, n_trials=int(r.n_trials),
                                 n_hits=int(r.n_hits), power=r.power, ci_lo=r.ci_lo,
                                 ci_hi=r.ci_hi))
    return pd.DataFrame(rows)


def ed_fig1d(cal, ps):
    pw = ps.groupby(["top_n", "q_level"])[["n_hits", "n_trials"]].sum()
    pw["power"] = pw.n_hits / pw.n_trials
    fdr = cal[1].set_index(["top_n", "q_level"]).realised_fdr
    rows = []
    for m in TOP_N:
        for q in Q_LEVELS:
            rows.append(dict(m=m, q=q, realised_fdr=fdr.loc[(m, q)],
                             n_hits=int(pw.loc[(m, q), "n_hits"]),
                             n_trials=int(pw.loc[(m, q), "n_trials"]),
                             power=pw.loc[(m, q), "power"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- Supplementary Fig. 1
def g2_power(inp, lam):
    p = read(inp, f"{AGG}/{SET_B_LFC[lam]}/power_cells.tsv")
    return p[p.q_level == 0.05]


def g2_calib(inp, lam):
    c = read(inp, f"{AGG}/{SET_B_LFC[lam]}/calibration.tsv")
    return c[c.q_level == 0.05].set_index("top_n")


def check_t33(inp):
    """T33 (|log2 FC| 0.5 and 1) holds the same set-B power cells as the aggregate tables."""
    t33 = read(inp, f"{TABLES}/T33_set_b_power_surface_full.tsv")
    for lam in (0.5, 1.0):
        a = t33[(t33.lambda_log2fc == lam) & (t33.q_level == 0.05)].set_index(
            ["sparsity", "n_cells", "top_n"]).power
        b = g2_power(inp, lam).set_index(["sparsity", "n_cells", "top_n"]).power
        a = a.sort_index()
        assert np.allclose(a.values, b.loc[a.index].values, atol=1e-12), lam


def supp_fig1a(inp):
    rows = []
    for lam in (0.25, 0.5, 1.0):
        g = g2_power(inp, lam).groupby(["sparsity", "top_n"])[["n_hits", "n_trials"]].sum()
        for S in (10, 50, 200, 1000):
            for m in TOP_N:
                h, n = g.loc[(S, m), "n_hits"], g.loc[(S, m), "n_trials"]
                rows.append(dict(log2fc=lam, de_genes=S, m=m, n_hits=int(h), n_trials=int(n),
                                 power=h / n))
    return pd.DataFrame(rows)


def supp_fig1b(inp, ps):
    t03 = read(inp, f"{TABLES}/T03_calibration_by_sparsity.tsv")
    t03 = t03[(t03.arm == "production") & (t03.q_level == 0.05)]
    t04 = ps[ps.q_level == 0.05]
    pw = t04.groupby(["sparsity", "top_n"])[["n_hits", "n_trials"]].sum()
    rows = []
    for m in TOP_N:
        for S in (10, 50, 200, 1000):
            r = t03[((t03.sparsity == str(S)) | (t03.sparsity == S)) & (t03.top_n == m)]
            assert len(r) == 1
            r = r.iloc[0]
            h, n = pw.loc[(S, m), "n_hits"], pw.loc[(S, m), "n_trials"]
            rows.append(dict(de_genes=S, m=m, realised_fdr=float(r.realised_fdr),
                             total_calls=int(r.total_calls), total_false=int(r.total_false),
                             n_hits=int(h), n_trials=int(n), power=h / n))
    return pd.DataFrame(rows)


def supp_fig1c(inp):
    rows = []
    for m in TOP_N:
        for lam in (0.25, 0.5, 1.0):
            c = g2_calib(inp, lam).loc[m]
            p = g2_power(inp, lam)
            p = p[p.top_n == m]
            h, n = p.n_hits.sum(), p.n_trials.sum()
            rows.append(dict(log2fc=lam, m=m, realised_fdr=float(c.realised_fdr),
                             total_calls=int(c.total_calls), total_false=int(c.total_false),
                             n_hits=int(h), n_trials=int(n), power=h / n))
    return pd.DataFrame(rows)


def supp_fig1d(inp):
    t = read(inp, f"{TABLES}/T35_set_b_paired_topn_contrasts.tsv")
    t = t[t.ref_top_n == 50]
    groups = [("pooled", "all screens"), ("lambda_0.25", "log2FC 0.25"),
              ("lambda_0.5", "log2FC 0.5"), ("lambda_1.0", "log2FC 1")]
    rows = []
    for arm, lab in groups:
        r = t[t.arm == arm].set_index("alt_top_n")
        for alt in (100, 250, 500, 1000):
            x = r.loc[alt]
            rows.append(dict(screens=lab, m=50, m_alt=alt, n_screens=int(x.n_screens),
                             mean_true_ref=x.mean_tp_ref, mean_true_alt=x.mean_tp_alt,
                             mean_diff=x.mean_diff, boot_ci_lo=x.boot_ci_lo,
                             boot_ci_hi=x.boot_ci_hi, wins=int(x.wins), ties=int(x.ties),
                             losses=int(x.losses), wilcoxon_p=x.wilcoxon_p))
    return pd.DataFrame(rows)


def supp_fig1ef(inp):
    a = read(inp, SIM100)
    planted = a.is_planted.astype(bool)
    p = a[planted]
    n_screens = a.screen.nunique()
    tests = [("ps", "pertscan"), ("e50", "E-test, 50 PCs"), ("e100", "E-test, 100 PCs")]
    rows = []
    for panel, var, col, levels in (("e", "log2fc", "lambda_log2fc", [0.25, 0.5, 1.0, 2.0]),
                                    ("f", "de_genes", "sparsity", [50, 200, 1000])):
        for key, lab in tests:
            for L in levels:
                sel = np.isclose(p[col], L)
                k, n = int(p[sel][key].sum()), int(sel.sum())
                lo, hi = wilson(k, n)
                rows.append(dict(panel=panel, variable=var, level=L, test=lab, n_planted=n,
                                 n_called=k, power=k / n, ci_lo=lo, ci_hi=hi,
                                 n_screens=n_screens))
    fp = {lab: int((a[key].astype(bool) & ~planted).sum()) for key, lab in tests}
    calls = {lab: int(a[key].astype(bool).sum()) for key, lab in tests}
    return pd.DataFrame(rows), fp, calls, n_screens


# ----------------------------------------------------------------------------- Supplementary Note 1
def supp_note1(inp):
    """Power before the first null call on the 15 set-A screens of the E-test comparison.

    Each test gets one threshold over the 15 screens, the largest score among their null
    perturbations, and calls the perturbations whose score exceeds it. The scores are pertscan's z
    at m = 100 (from the screens' sam_with_truth.tsv) and, for the E-test, the permutation p-value
    (smaller is stronger). Returns power per test, overall and per number of affected genes and
    cells per perturbation, the number of null perturbations and the number of screens."""
    a = read(inp, SIM100)
    cols = ["perturbation", "is_planted", "n_cells", "z_l2_m100", "qval_l2_m100_sam"]
    z = pd.concat([read(inp, f"{SCREENS[1]}/{tag}/sam_with_truth.tsv", usecols=cols)
                   .assign(screen=tag) for tag in sorted(a.screen.unique())])
    a = a.merge(z, on=["screen", "perturbation"], how="left", suffixes=("", "_screen"),
                validate="one_to_one")
    assert a.z_l2_m100.notna().all()
    assert np.allclose(a.qval_l2_m100_sam, a.qval_l2_m100_sam_screen, rtol=0, atol=1e-12)
    assert (a.is_planted.astype(bool) == a.is_planted_screen.astype(bool)).all()
    assert (a.n_cells == a.n_cells_screen).all()
    planted = a.is_planted.astype(bool).to_numpy()
    score = {"pertscan": a.z_l2_m100, "E-test, 50 PCs": -a.pvalue_50,
             "E-test, 100 PCs": -a.pvalue_100}
    rows = []
    for test, sc in score.items():
        sc = sc.to_numpy()
        p = a[planted].assign(called=sc[planted] > sc[~planted].max())
        rows.append(dict(test=test, de_genes="all", n_cells="all", planted=len(p),
                         called=int(p.called.sum())))
        for S in sorted(p.sparsity.unique()):
            for n in SIZES:
                g = p[(p.sparsity == S) & (p.n_cells == n)]
                rows.append(dict(test=test, de_genes=int(S), n_cells=n, planted=len(g),
                                 called=int(g.called.sum())))
    t = pd.DataFrame(rows)
    t["power"] = t.called / t.planted
    return t, int((~planted).sum()), a.screen.nunique()


def supp_note1_text(t, n_null, n_screens):
    rows = []

    def add(quantity, value):
        rows.append(dict(item="Supplementary Note 1", quantity=quantity, value=value))

    add(f"null perturbations of the {n_screens} set-A screens of the E-test comparison", n_null)
    for r in t[t.de_genes == "all"].itertuples(index=False):
        add(f"{r.test}: power before its first null call (of {r.planted} planted perturbations)",
            r.power)
    for (test, S), x in t[t.de_genes != "all"].groupby(["test", "de_genes"], sort=False):
        ok = x[x.power >= 0.5]
        add(f"{test}: fewest cells per perturbation with 50% power before its first null call, "
            f"{S} DE genes", int(ok.n_cells.min()) if len(ok) else "not reached (up to 500)")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- text numbers
def text_numbers(f, schem, s, ef, fp, calls, n_sim, ed1c, ed1d, s1a, s1d):
    tag, k, t = schem
    nulls = t[~t.is_planted]
    real = nulls[nulls.role == "realistic"]
    rows = []

    def add(item, quantity, value):
        rows.append(dict(item=item, quantity=quantity, value=value))

    # Fig. 1b and the captions of Fig. 1, Extended Data Fig. 1, Supplementary Fig. 1 and Methods
    for g in (1, 2):
        add("Fig. 1b", f"{SET_NAME[g]}: screens", f[g]["n"])
        add("Fig. 1b", f"{SET_NAME[g]}: seeds per level", f[g]["seeds"])
        add("Fig. 1b", f"{SET_NAME[g]}: perturbations per screen, min", f[g]["K"][0])
        add("Fig. 1b", f"{SET_NAME[g]}: perturbations per screen, max", f[g]["K"][1])
        add("Fig. 1b", f"{SET_NAME[g]}: null perturbations per screen, min", f[g]["null"][0])
        add("Fig. 1b", f"{SET_NAME[g]}: null perturbations per screen, max", f[g]["null"][1])
    add("Fig. 1b", f"{SET_NAME[1]}: DE genes, one level per screen",
        ", ".join(f"{x:g}" for x in f[1]["S"]))
    add("Fig. 1b", f"{SET_NAME[2]}: |log2 FC|, one level per screen",
        ", ".join(f"{x:g}" for x in f[2]["lam"]))
    add("Fig. 1b", "effect perturbations per screen", 20)
    add("Fig. 1b", "null perturbations of fixed size per screen (6 x 25, 50, 100, 250, 500 cells)",
        30)
    add("Fig. 1b", "cells per effect perturbation", ", ".join(str(x) for x in SIZES))
    add("Fig. 1b", "control cells per screen", N_CONTROL)
    add("Fig. 1b", "penetrance (share of a planted perturbation's cells that respond)", PENETRANCE)
    add("Fig. 1b", "background library loss", f[1]["library_loss"])
    add("Fig. 1b", "cells in the pool (Shi TH Prkcd Grin2c Glut non-targeting controls)",
        f[1]["n_pool"])
    add("Fig. 1b", "genes", f[1]["n_genes"])
    add("Fig. 1b", "pertscan replicates per screen (observed + permutations)", f[1]["n_reps"])
    add("Fig. 1b", "minimum cells per perturbation", f[1]["min_cells"])
    add("Fig. 1b", "screens of the E-test comparison (set A)", f["etest_screens"])
    add("Fig. 1b", "DE genes of the E-test comparison", ", ".join(str(x) for x in f["etest_S"]))
    add("Fig. 1b", "screen drawn", f"set A {tag}")
    add("Fig. 1b", "screen drawn: perturbations K", k)
    add("Fig. 1b", "screen drawn: null perturbations", len(nulls))
    add("Fig. 1b", "screen drawn: null perturbations of fixed size", len(nulls) - len(real))
    add("Fig. 1b", "screen drawn: null perturbations sized like real perturbations", len(real))
    add("Fig. 1b", "screen drawn: cells in null perturbations", int(nulls.n_cells.sum()))
    # Fig. 1c (left) and the main text
    for test, key in (("pertscan", "ps_tp"), ("E-test, 50 PCs", "et_tp")):
        for S in s.index:
            add("Fig. 1c", f"power of {test} at {S} DE genes (main text)",
                s.loc[S, key] / s.loc[S, "planted"])
    for S in s.index:
        r = ef[(ef.panel == "f") & (ef.level == S) & (ef.test == "E-test, 100 PCs")].iloc[0]
        add("Supplementary Fig. 1f", f"power of the E-test with 100 PCs at {S} DE genes "
            "(main text)", r.power)
    tot = s[["ps_calls", "ps_fp", "et_calls", "et_fp"]].sum()
    add("Fig. 1c", "pertscan calls on the 15 screens", int(tot.ps_calls))
    add("Fig. 1c", "pertscan false calls on the 15 screens", int(tot.ps_fp))
    add("Fig. 1c", "E-test (50 PCs) calls on the 15 screens", int(tot.et_calls))
    add("Fig. 1c", "E-test (50 PCs) false calls on the 15 screens", int(tot.et_fp))
    add("Fig. 1c", "planted perturbations per point", int(s.planted.iloc[0]))
    for lab, v in fp.items():
        add("Supplementary Fig. 1e, 1f", f"false calls of {lab} on null perturbations "
            f"({n_sim} screens)", v)
        add("Supplementary Fig. 1e, 1f", f"calls of {lab} ({n_sim} screens)", calls[lab])
    add("Supplementary Fig. 1e", "planted perturbations per point",
        int(ef[ef.panel == "e"].n_planted.iloc[0]))
    add("Supplementary Fig. 1f", "planted perturbations per point",
        int(ef[ef.panel == "f"].n_planted.iloc[0]))
    add("Extended Data Fig. 1c", "planted perturbations per cell", int(ed1c.n_trials.iloc[0]))
    add("Extended Data Fig. 1d", "planted perturbations per point", int(ed1d.n_trials.iloc[0]))
    add("Supplementary Fig. 1a", "effect perturbations per point", int(s1a.n_trials.iloc[0]))
    for lab in ("all screens", "log2FC 0.25"):
        add("Supplementary Fig. 1d", f"screens ({lab})",
            int(s1d[s1d.screens == lab].n_screens.iloc[0]))
    return pd.DataFrame(rows)


def write(df, out, name):
    df.to_csv(out / name, sep="\t", index=False)
    print(f"[summarise] {name}: {len(df)} rows")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inputs", required=True, help="deposit root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--check-md5", action="store_true",
                    help="compare every input's size and md5 with inputs.tsv first")
    a = ap.parse_args()
    inp = Inputs(HERE, a.inputs, check=a.check_md5)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    f = collect(inp)
    schematic, table, schem = fig1b(inp, f)
    write(schematic, out, "fig1b_schematic.tsv")
    write(table, out, "fig1b_table.tsv")
    left, s = fig1c_left(inp)
    write(left, out, "fig1c_left_power.tsv")
    write(fig1c_right(inp), out, "fig1c_right_fdr.tsv")

    cal = calib(inp)
    ps = power_surface(inp)
    write(ed_fig1a(cal), out, "ed_fig1a_fdr.tsv")
    write(ed_fig1b(inp), out, "ed_fig1b_false_calls.tsv")
    ed1c = ed_fig1c(ps)
    write(ed1c, out, "ed_fig1c_power_m100.tsv")
    ed1d = ed_fig1d(cal, ps)
    write(ed1d, out, "ed_fig1d_power_vs_fdr.tsv")

    check_t33(inp)
    s1a = supp_fig1a(inp)
    write(s1a, out, "supp_fig1a_power_vs_m.tsv")
    write(supp_fig1b(inp, ps), out, "supp_fig1b_power_vs_fdr.tsv")
    write(supp_fig1c(inp), out, "supp_fig1c_power_vs_fdr.tsv")
    s1d = supp_fig1d(inp)
    write(s1d, out, "supp_fig1d_paired_m.tsv")
    ef, fp, calls, n_sim = supp_fig1ef(inp)
    write(ef, out, "supp_fig1ef_power_vs_etest.tsv")

    sn1, n_null, n_sn1 = supp_note1(inp)
    write(sn1, out, "supp_note1_power_before_first_null_call.tsv")

    text = pd.concat([text_numbers(f, schem, s, ef, fp, calls, n_sim, ed1c, ed1d, s1a, s1d),
                      supp_note1_text(sn1, n_null, n_sn1)], ignore_index=True)
    write(text, out, "text_numbers.tsv")


if __name__ == "__main__":
    main()
