"""pertscan on one pilot of the held-out pilot screens: one split, pilot depth and cell type (cluster).

The paper's configuration (labels/configs/shi.yaml) with the minimum cells per perturbation lowered
from 40 to 10, run on the evaluable perturbations only (at least 10 cells in the pilot and in the
held-out part; pilot_common.evaluable), so pertscan's own filters drop nothing (checked). Writes
into --out, which must not hold a table yet:
  pertscan_pairs.tsv        one row per evaluable perturbation: its cell numbers, whether it is a
                            true negative, pertscan's z (z_l2) and q (qval_l2_sam);
  pertscan_cell_counts.tsv  pertscan's cell counts;
  pertscan_meta.json        the parameters, call numbers, package versions and input md5s.
summarise.py reads the tables from <pairs>/pertscan/shi/<split>/<depth>/<005|052|151>/
(depth: eighth_a, eighth_b, shallow or deep).

    python -m analyses.heldout_pilot.run_pertscan --h5ad shi_005.h5ad --splits <splits dir> \\
        --split s1 --depth shallow --cell-type "005 L4-5 IT CTX Glut" \\
        --out <pairs>/pertscan/shi/s1/shallow/005 --n-jobs 8
"""
import argparse
import contextlib
import io
import json
import os
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd

from analyses.heldout_pilot import pilot_common as H


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5ad", required=True, help="the cell type's object (prepare_shi.py)")
    ap.add_argument("--splits", required=True, help="folder of shi_universe.tsv and shi_mouse_roles.tsv")
    ap.add_argument("--split", required=True, choices=H.SPLITS)
    ap.add_argument("--depth", required=True, choices=list(H.DEPTHS))
    ap.add_argument("--cell-type", required=True, choices=H.PARTITIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()
    ds, split, depth, part, out = H.DATASET, args.split, args.depth, args.cell_type, args.out
    H.refuse_existing(f"{out}/pertscan_pairs.tsv")
    os.makedirs(out, exist_ok=True)
    u = H.universe(args.splits)
    X, o, genes = H.load_partition(args.h5ad, part, u)
    role = H.roles(args.splits, split, o)
    ev = H.evaluable(u, part, o, role, depth)
    arms = set(ev.loc[ev.evaluable, "arm"])
    cells = role.isin(H.DEPTHS[depth]).values & (o.is_ctrl.values | o.pert.isin(arms).values)
    obs = pd.DataFrame({H.PARTITION_COL: o[H.PARTITION_COL].astype(str).values[cells],
                        H.PERT_COL: o.pert.values[cells]}, index=o.obs_name.values[cells])
    a = ad.AnnData(X=X[cells], obs=obs, var=pd.DataFrame(index=genes))
    del X
    n_block_expected = len(arms & set(genes))
    H.log(f"{ds} {split} {depth} {part}: {a.n_obs} cells, {len(arms)} arms "
          f"({int(ev.loc[ev.evaluable, 'tn'].sum())} true negatives), {int(o.is_ctrl.values[cells].sum())} controls; "
          f"own targets among genes {n_block_expected}")
    import pertscan
    params = dict(cell_type_column=H.PARTITION_COL, perturbation_column=H.PERT_COL,
                  control_condition=H.CTRL, top_n_features=100, gene_s0_percentile=5, s0_percentile=5,
                  n_reps=1000, n_jobs=args.n_jobs, control_in_shuffle=True, signed_selection=False,
                  min_cells_per_perturbation=H.N_MIN, min_cells_per_pert_per_ct=H.N_MIN, already_normalized=True,
                  backend="loky", low_memory=False, strata_column=None, exclude_target_gene=True, verbose=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(Tee(sys.stdout, buf)):
        res = pertscan.run_permutation_test(a, **params)
    blk = re.findall(r"blocking own target gene for (\d+)/(\d+)", buf.getvalue())
    if not blk or int(blk[0][0]) != n_block_expected or int(blk[0][1]) != len(arms):
        raise SystemExit(f"target blocking {blk} != expected {n_block_expected}/{len(arms)}")
    s = res.sam_fdr_df.copy().rename(columns={res.partition_column: "partition"})
    tested = set(s.perturbation.astype(str))
    if tested != arms:
        raise SystemExit(f"tested arms != evaluable arms ({len(tested)} vs {len(arms)}; "
                         f"missing {sorted(arms - tested)[:5]}, extra {sorted(tested - arms)[:5]})")
    t = ev[ev.evaluable].merge(s[["perturbation", "z_l2", "qval_l2_sam"]], left_on="arm", right_on="perturbation")
    t = t.drop(columns=["perturbation", "evaluable"])
    for c, v in (("partition", part), ("depth", depth), ("split", split), ("dataset", ds)):
        t.insert(0, c, v)
    t.to_csv(f"{out}/pertscan_pairs.tsv", sep="\t", index=False)
    res.cell_counts_df.to_csv(f"{out}/pertscan_cell_counts.tsv", sep="\t", index=False)
    params.pop("n_jobs")
    tn = t[t.tn]
    meta = dict(dataset=ds, split=split, depth=depth, partition=part, n_cells=int(a.n_obs), n_arms=len(arms),
                n_calls=int((t.qval_l2_sam < 0.05).sum()), n_tn_calls=int(((t.qval_l2_sam < 0.05) & t.tn).sum()),
                tn_frac_z_pos=float((tn.z_l2 > 0).mean()) if len(tn) else None,
                tn_corr_z_logn=float(np.corrcoef(tn.z_l2, np.log(tn.n_pilot))[0, 1]) if len(tn) > 2 else None,
                blocking=blk[0], params=params,
                **H.provenance([args.h5ad, __file__, H.__file__] + H.split_files(args.splits)))
    json.dump(meta, open(f"{out}/pertscan_meta.json", "w"), indent=2, default=str)
    H.log(f"done: {meta['n_calls']} calls ({meta['n_tn_calls']} true negatives); true negatives z > 0: "
          f"{meta['tn_frac_z_pos']}, corr(z, log n): {meta['tn_corr_z_logn']}")


if __name__ == "__main__":
    main()
