#!/usr/bin/env python3
"""Wilcoxon tests of every perturbation against the control pool in one streamed pass, then the
per-perturbation DEG counts (Replogle genome-wide).

Usage:
  python -m labels.deg_counts.streaming_deg_counts accumulate --h5ad FILE --out-base DIR \\
      --name NAME [--block-rows N] [--threads T] [--max-rows N]
  python -m labels.deg_counts.streaming_deg_counts summarize --run-dir DIR [--top-k 10]

accumulate: reads obs/var (anndata backed), checks a single partition, codes every perturbation
  label (control is one group), streams X once (streaming_wilcoxon.stream_accumulate) and saves
  the sufficient statistics in a NEW directory <out-base>/<name>_<timestamp>.
summarize: from the saved statistics, per perturbation: scanpy-identical Wilcoxon z / p / BH q
  over all genes, the DEG counts under the definitions below, the own target's statistics, and
  the top non-target genes. Writes per_arm.tsv, top_genes.tsv, Z.npy and Q.npy (float32,
  perturbations x genes, row order = per_arm.tsv).

DEG definitions (q < 0.05, two-sided):
  n_deg                    BH over ALL genes, target counted (the tier definition)
  n_deg_excl_target        same BH family, the target row not counted (Fig. 2b: own target removed)
  n_deg_rebh_excl_target   BH re-run without the target gene
  n_deg_tc*                same three with a tie-corrected variance (zero ties exact; see
                           streaming_wilcoxon)
Target = the gene whose var name equals the perturbation label (exact match, pertscan's
exclude_target_gene rule). The count without the target and the listed neighbour genes
(n_deg_excl_target_list) is computed from Q.npy by count_without_listed.py.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from labels.deg_counts import streaming_wilcoxon as sm

CONTROL = "control"


def cmd_accumulate(a):
    out = sm.new_out_dir(a.out_base, a.name)
    sm.log(f"output {out}")
    obs, var, shape = sm.read_obs_var(a.h5ad)
    sm.log(f"{a.h5ad}: {shape[0]:,} cells x {shape[1]:,} genes")
    parts = obs[a.partition_col].astype(str).unique()
    if len(parts) != 1:
        raise SystemExit(f"expected one partition in {a.partition_col}, got {parts}")
    lab = obs[a.label_col].astype(str)
    labels = np.array(sorted(lab.unique()))
    if CONTROL not in labels:
        raise SystemExit("no control label")
    code_of = {l: i for i, l in enumerate(labels)}
    codes = lab.map(code_of).to_numpy().astype(np.int64)
    ctrl_code = code_of[CONTROL]
    genes = pd.DataFrame({"gene": var.index.astype(str)})
    for c in var.columns:
        genes[c] = var[c].astype(str).to_numpy()
    acc, counts, ctrl_sorted, zero_ctrl, timing = sm.stream_accumulate(
        a.h5ad, codes, len(labels), ctrl_code, block_rows=a.block_rows, threads=a.threads,
        max_rows=a.max_rows)
    sm.save_accumulators(out, acc, counts, labels, genes, ctrl_sorted, zero_ctrl)
    sm.write_json(out / "run.json", {
        "step": "accumulate", "h5ad": a.h5ad, "h5ad_size": Path(a.h5ad).stat().st_size,
        "shape": list(shape), "partition": parts.tolist(), "label_col": a.label_col,
        "control": CONTROL, "n_groups": len(labels),
        "n_control": int(counts[ctrl_code]), "block_rows": a.block_rows, "threads": a.threads,
        "max_rows": a.max_rows, "timing": timing, "versions": sm.versions(),
        "scripts": sm.script_md5s([Path(__file__).resolve(), Path(sm.__file__).resolve()]),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    sm.log(f"saved accumulators to {out}")
    print(f"RUN_DIR {out}")


def summarize(run_dir, top_k=10):
    run_dir = Path(run_dir)
    acc, groups, genes, ctrl_sorted, zero_ctrl = sm.load_accumulators(run_dir, mmap=True)
    labels = groups["group"].astype(str).to_numpy()
    counts = groups["n_cells"].to_numpy().astype(np.int64)
    ci = int(np.flatnonzero(labels == CONTROL)[0])
    n2 = int(counts[ci])
    gnames = genes["gene"].astype(str).to_numpy()
    gpos = {g: i for i, g in enumerate(gnames)}
    G = len(gnames)
    ctrl_nz_ties = sm.control_nonzero_ties(ctrl_sorted)
    S1c, S2c, Ec, NZc = (np.asarray(acc[k][ci], dtype=np.float64) for k in ("S1", "S2", "E", "NZ"))
    arms = [i for i in range(len(labels)) if i != ci and counts[i] > 0]
    Z = np.zeros((len(arms), G), dtype=np.float32)
    Q = np.zeros((len(arms), G), dtype=np.float32)
    rows, tops = [], []
    t = time.time()
    for r, k in enumerate(arms):
        lab = labels[k]
        n1 = int(counts[k])
        U = np.asarray(acc["U"][k], dtype=np.float64)
        z = sm.wilcoxon_z(U, n1, n2)
        p = sm.two_sided_p(z)
        q = sm.bh_statsmodels(p)
        nz = np.asarray(acc["NZ"][k])
        ztc = sm.wilcoxon_z_tiecorrected(U, n1, n2, nz, zero_ctrl, ctrl_nz_ties)
        ptc = sm.two_sided_p(ztc)
        qtc = sm.bh_statsmodels(ptc)
        Z[r] = z
        Q[r] = q
        sig = q < 0.05
        sigtc = qtc < 0.05
        tp = gpos.get(lab, -1)
        rec = {"arm": lab, "n_cells": n1, "n_ctrl": n2, "genes_tested": G,
               "target_in_features": tp >= 0,
               "n_deg": int(sig.sum()), "n_deg_up": int((sig & (z > 0)).sum()),
               "n_deg_down": int((sig & (z < 0)).sum()), "n_deg_tc": int(sigtc.sum())}
        if tp >= 0:
            keep = np.ones(G, bool)
            keep[tp] = False
            q_re = sm.bh_statsmodels(p[keep])
            qtc_re = sm.bh_statsmodels(ptc[keep])
            S1, S2, E = (float(acc[k_][k, tp]) for k_ in ("S1", "S2", "E"))
            tw, _, twp, m1, m0 = sm.welch_from_sums(S1, S2, n1, S1c[tp], S2c[tp], n2)
            absz = np.abs(z)
            rec.update({
                "target_is_deg": bool(sig[tp]), "n_deg_excl_target": int(sig.sum() - sig[tp]),
                "n_deg_rebh_excl_target": int((q_re < 0.05).sum()),
                "n_deg_tc_excl_target": int(sigtc.sum() - sigtc[tp]),
                "n_deg_tc_rebh_excl_target": int((qtc_re < 0.05).sum()),
                "target_z": float(z[tp]), "target_p": float(p[tp]), "target_q": float(q[tp]),
                "target_rank_absz": int((absz > absz[tp]).sum() + 1),
                "target_welch_t": float(tw), "target_welch_p": float(twp),
                "target_mean_arm": float(m1), "target_mean_ctrl": float(m0),
                "target_dlog1p": float(m1 - m0),
                "target_cp10k_arm": E / n1, "target_cp10k_ctrl": float(Ec[tp]) / n2,
                "target_cp10k_ratio": (E / n1) / (float(Ec[tp]) / n2) if Ec[tp] > 0 else np.nan,
                "target_frac_nz_arm": float(nz[tp]) / n1,
                "target_frac_nz_ctrl": float(NZc[tp]) / n2})
        else:
            rec.update({"target_is_deg": False, "n_deg_excl_target": int(sig.sum()),
                        "n_deg_rebh_excl_target": int(sig.sum()),
                        "n_deg_tc_excl_target": int(sigtc.sum()),
                        "n_deg_tc_rebh_excl_target": int(sigtc.sum())})
        order = np.lexsort((np.arange(G), -np.abs(z)))
        order = order[order != tp][:top_k]
        for j, g in enumerate(order):
            tops.append((lab, j + 1, gnames[g], float(z[g]), float(p[g]), float(q[g])))
        rec["top1_gene"] = gnames[order[0]]
        rec["top1_z"] = float(z[order[0]])
        rec["top1_q"] = float(q[order[0]])
        rows.append(rec)
        if r % 1000 == 0:
            sm.log(f"  summarized {r:,}/{len(arms):,} arms ({time.time() - t:.0f}s)")
    per_arm = pd.DataFrame(rows)
    per_arm.to_csv(run_dir / "per_arm.tsv", sep="\t", index=False)
    pd.DataFrame(tops, columns=["arm", "rank", "gene", "z", "p", "q"]).to_csv(
        run_dir / "top_genes.tsv", sep="\t", index=False)
    np.save(run_dir / "Z.npy", Z)
    np.save(run_dir / "Q.npy", Q)
    sm.write_json(run_dir / "summarize.json", {
        "step": "summarize", "arms": len(arms), "genes": G, "n_ctrl": n2, "top_k": top_k,
        "versions": sm.versions(),
        "scripts": sm.script_md5s([Path(__file__).resolve(), Path(sm.__file__).resolve()]),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")})
    sm.log(f"wrote per_arm.tsv ({len(per_arm)} arms), top_genes.tsv, Z.npy, Q.npy")
    return per_arm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("accumulate")
    a1.add_argument("--h5ad", required=True)
    a1.add_argument("--out-base", required=True)
    a1.add_argument("--name", required=True)
    a1.add_argument("--label-col", default="perturbation")
    a1.add_argument("--partition-col", default="cell_type")
    a1.add_argument("--block-rows", type=int, default=16384)
    a1.add_argument("--threads", type=int, default=8)
    a1.add_argument("--max-rows", type=int, default=None)
    a2 = sub.add_parser("summarize")
    a2.add_argument("--run-dir", required=True)
    a2.add_argument("--top-k", type=int, default=10)
    a = ap.parse_args()
    if a.cmd == "accumulate":
        cmd_accumulate(a)
    else:
        summarize(a.run_dir, a.top_k)


if __name__ == "__main__":
    main()
