"""Per-arm tables of the E-test on a PCA of all genes, at 50 and 100 PCs, for four datasets.

Writes one table per dataset and PCA size, in the format of the E-test columns of the master
tables of analyses/pertscan_vs_etest/ (--master-dir: master_<ds>.tsv for ds in shi, frangieh,
k562 = Replogle essential, santinha). At 50 PCs, Shi, Frangieh and Replogle essential come from
the master tables: their inputs have no var['highly_variable'] column, so their PCA already used
all genes. The other tables come from the E-test outputs in --runs-dir:

  santinha_<cell type>_allgenes_<n>pc/ (n = 50, 100)   reference_etest.py, --pca-mask-var none
  shi_<L4_5|Pvalb|TH>_100pc_combined/                  reference_etest.py + reference_combine.py
  frangieh_<coculture|IFNg|untreated>_100pc_combined/  reference_etest.py + reference_combine.py
  replogle_essential_100pc/test/part*/results.tsv      sufficient_stat_etest.py test, 4 chunks

The cell counts of a *_combined/ folder are read from its *_chunk*/ folders when present. The
arms and cell counts of every run must equal the master table's. q-values: BH, Holm and
Holm-Sidak within each partition over every tested arm, non-targeting arms included, without the
control row; a call is q < 0.05. Datasets whose runs are missing are skipped and listed.

Outputs in --out-dir: etest_allgene_<ds>_<n>pc.tsv, one row per arm: dataset, partition, arm,
nontargeting, n_cells_etest, etest_edist, etest_p, etest_q_bh, etest_q_holm, etest_q_holm_sidak,
etest_call_bh, etest_call_holm, n_pcs, pca_genes, source.

Example:
    python baselines/etest/write_allgene_tables.py --master-dir tables/master \\
        --runs-dir etest --out-dir etest/allgene
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

SHI_PART = {"L4_5": "L4-5 IT CTX Glut", "Pvalb": "Pvalb Gaba", "TH": "TH Prkcd Grin2c Glut"}
COLS = ["dataset", "partition", "arm", "nontargeting", "n_cells_etest", "etest_edist", "etest_p",
        "etest_q_bh", "etest_q_holm", "etest_q_holm_sidak", "etest_call_bh", "etest_call_holm",
        "n_pcs", "pca_genes", "source"]


def qvals(d):
    for k, meth in (("etest_q_bh", "fdr_bh"), ("etest_q_holm", "holm"),
                    ("etest_q_holm_sidak", "holm-sidak")):
        d[k] = np.nan
        for _, idx in d.groupby("partition").groups.items():
            d.loc[idx, k] = multipletests(d.loc[idx, "etest_p"].values, method=meth)[1]
    d["etest_call_bh"] = d.etest_q_bh < 0.05
    d["etest_call_holm"] = d.etest_q_holm < 0.05
    return d


def from_master(ds, master):
    m = pd.read_csv(master.format(ds), sep="\t", low_memory=False)
    d = m[["dataset", "partition", "arm", "nontargeting", "n_cells_etest", "etest_edist",
           "etest_p"]].copy()
    d = qvals(d)
    assert np.allclose(d.etest_q_bh, m.etest_q_bh, atol=1e-12) and \
        np.allclose(d.etest_q_holm, m.etest_q_holm, atol=1e-12)
    return d


def attach(ds, runs, master):
    """runs: DataFrame partition, arm, etest_edist, etest_p, n_cells_run -> merged onto the
    master table's arm list."""
    m = pd.read_csv(master.format(ds), sep="\t", low_memory=False)
    d = m[["dataset", "partition", "arm", "nontargeting", "n_cells_etest"]].merge(
        runs, on=["partition", "arm"], how="outer", indicator=True)
    assert (d._merge == "both").all(), d[d._merge != "both"][["partition", "arm"]].head()
    assert (d.n_cells_run.astype(int) == d.n_cells_etest.astype(int)).all()
    return qvals(d.drop(columns=["_merge", "n_cells_run"]))


def ref_runs(dirs, part_of, must_allgene_flag=False):
    parts = []
    for d, part in dirs:
        f = os.path.join(d, "etest_results.tsv")
        if not os.path.exists(f):
            return None
        m = json.load(open(os.path.join(d, "meta.json")))
        if must_allgene_flag:
            assert m.get("pca_mask_var") == "none" and m.get("n_genes_pca", 0) > 2000, (d, m)
        r = pd.read_csv(f, sep="\t")
        r = r[r.perturbation != m["control_condition"]]
        cc = sorted(glob.glob(os.path.join(os.path.dirname(d),
                                           os.path.basename(d).replace("_combined", "_chunk*"),
                                           "cell_counts.tsv"))) or \
            [os.path.join(d, "cell_counts.tsv")]
        c = pd.concat([pd.read_csv(x, sep="\t") for x in cc]).drop_duplicates("perturbation")
        r = r.merge(c[["perturbation", "n_cells"]], on="perturbation", how="left")
        parts.append(pd.DataFrame({"partition": part, "arm": r.perturbation, "etest_edist": r.edist,
                                   "etest_p": r.pvalue, "n_cells_run": r.n_cells}))
    return pd.concat(parts)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-dir", required=True,
                    help="folder with master_<ds>.tsv (ds: shi, frangieh, k562, santinha)")
    ap.add_argument("--runs-dir", required=True, help="folder with the E-test run folders")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    RES = a.runs_dir
    OUT = a.out_dir
    MASTER = os.path.join(a.master_dir, "master_{}.tsv")
    os.makedirs(OUT, exist_ok=True)
    done, missing = [], []

    def write(ds, npc, d, source):
        d = d.assign(n_pcs=npc, pca_genes="all", source=source)[COLS]
        p = os.path.join(OUT, f"etest_allgene_{ds}_{npc}pc.tsv")
        d.to_csv(p, sep="\t", index=False)
        done.append((ds, npc, int(d.etest_call_bh.sum()), int(d.etest_call_holm.sum()), len(d)))

    # 50 PCs: the reference runs of the master tables (all genes)
    for ds in ("shi", "frangieh", "k562"):
        write(ds, 50, from_master(ds, MASTER),
              "reference run of the master table; input has no highly variable gene column")
    # Santinha: the explicit all-gene runs
    for npc in (50, 100):
        cts = ["Deep_layer_neurons", "Interneurons", "Supp_layer_neurons"]
        runs = ref_runs([(os.path.join(RES, f"santinha_{ct}_allgenes_{npc}pc"), ct) for ct in cts],
                        None, must_allgene_flag=True)
        if runs is None:
            missing.append(("santinha", npc))
        else:
            write("santinha", npc, attach("santinha", runs, MASTER),
                  f"reference runner, --pca-mask-var none, {npc} PCs")
    # Replogle essential at 100 PCs
    parts = sorted(glob.glob(os.path.join(RES, "replogle_essential_100pc", "test", "part*",
                                          "results.tsv")))
    if len(parts) == 4:
        r = pd.concat([pd.read_csv(f, sep="\t") for f in parts])
        runs = pd.DataFrame({"partition": "K562", "arm": r.perturbation, "etest_edist": r.edist,
                             "etest_p": r.pvalue, "n_cells_run": r.n})
        write("k562", 100, attach("k562", runs, MASTER),
              "sufficient-statistic runner, --n-pcs 100")
    else:
        missing.append(("k562", 100))
    # Shi and Frangieh at 100 PCs
    shi = ref_runs([(os.path.join(RES, f"shi_{t}_100pc_combined"), p) for t, p in SHI_PART.items()],
                   None)
    if shi is None:
        missing.append(("shi", 100))
    else:
        write("shi", 100, attach("shi", shi, MASTER), "reference runner, --n-pcs 100")
    fr = ref_runs([(os.path.join(RES, f"frangieh_{c}_100pc_combined"), c)
                   for c in ("coculture", "IFNg", "untreated")], None)
    if fr is None:
        missing.append(("frangieh", 100))
    else:
        write("frangieh", 100, attach("frangieh", fr, MASTER), "reference runner, --n-pcs 100")
    for ds, npc, nb, nh, n in done:
        print(f"wrote {ds} {npc} PCs: {n} arms, BH {nb} [Holm {nh}]")
    for ds, npc in missing:
        print(f"pending: {ds} {npc} PCs")


if __name__ == "__main__":
    main()
