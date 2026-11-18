"""Cap the controls at 1,000 per condition and keep the pairs with at least 76 cells (Frangieh).

Input: <dir>/frangieh_all_cells.h5ad from 01_build_h5ad.py. Nothing is re-normalised or
re-filtered: every output holds source rows as they are, in the source order. The "cell types" are
the three culture conditions (untreated, IFNg, coculture). Only perturbation == 'control' (the
pooled non-targeting guides) is capped; the 37 intergenic labels (ONE_NON-GENE_SITE_*) are
negative controls treated like any other perturbation. Controls are sampled uniformly without
replacement with one numpy default_rng(0), over the conditions in sorted string order (IFNg,
coculture, untreated); a condition with at most 1,000 controls keeps all of them.

Outputs in <dir> (the script refuses to run if any of them exists):
  frangieh_label_input.h5ad                  the label input and the primary input of the redraw;
                                             uns['ctrl_subsample'] = seed, cap, control counts
  frangieh_kept_controls.tsv                 obs_name, cell_type of the sampled controls
  frangieh_left_out_controls.tsv             obs_name, cell_type of the controls left out
  frangieh_label_input_<condition>.h5ad      one per condition, for the E-test baseline
  frangieh_model_input_before_redraw.h5ad    the label input without the non-control pairs with
                                             fewer than 76 cells (the model input after the
                                             redraw); obs['train_split'] = 'train', uns['frozen']
Every file is read back and checked against the source rows, one matrix at a time in row blocks,
so the peak memory stays near the source plus one matrix (under 10 GB).

Usage: python data_prep/frangieh/02_cap_controls_select_pairs.py --dir <dir>
"""
import argparse
import re
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

SOURCE = "frangieh_all_cells"
CONTROL = "control"
NON_TARGETING = "non-targeting"
INTERGENIC = "intergenic"
INTERGENIC_PREFIX = "ONE_NON-GENE_SITE_"
CTRL_CAP = 1000
SEED = 0
MIN_PAIR_CELLS = 76  # the per-pair filter of every model input
REPORT_MIN = 40      # a looser threshold, reported in the summary tables only
BLOCK = 16384        # rows per block in the read-back comparison
META = ("obs", "var", "obsm", "uns")
MATRICES = ("X", "layers/counts")
SURPLUS_TSV = "frangieh_left_out_controls.tsv"


def safe_name(ct):
    return re.sub(r"[^A-Za-z0-9]+", "_", ct).strip("_")


def output_paths(d, cell_types):
    return {
        "label_input": d / "frangieh_label_input.h5ad",
        "kept_controls": d / "frangieh_kept_controls.tsv",
        "surplus_controls": d / SURPLUS_TSV,
        "frozen": d / "frangieh_model_input_before_redraw.h5ad",
        **{ct: d / f"frangieh_label_input_{safe_name(ct)}.h5ad" for ct in cell_types},
    }


def read_part(path, key):
    with h5py.File(path, "r") as f:
        return read_elem(f[key])


def check_source_labels(obs):
    """The labels this script relies on: control == non-targeting, intergenic == its prefix."""
    assert obs.index.is_unique, "source obs_names not unique"
    pert = obs["perturbation"].astype(str)
    gtype = obs["guide_type"].astype(str)
    assert ((pert == CONTROL) == (gtype == NON_TARGETING)).all(), "control != non-targeting"
    assert (pert.str.startswith(INTERGENIC_PREFIX) == (gtype == INTERGENIC)).all(), \
        "intergenic labels do not match guide_type"
    assert (obs["train_split"].astype(str) == "train").all()


def take_rows(adata, keep, consume=False):
    """adata[keep].copy(), with the two big matrices sliced one at a time.

    X and counts are detached before anndata subsets obs/var/obsm/uns, then sliced one after the
    other. consume=True drops each of adata's matrices once sliced (adata is unusable afterwards),
    so peak memory is the result plus one source matrix.
    """
    X, counts = adata.X, adata.layers.pop("counts")
    adata.X = None
    out = adata[keep].copy()
    out.X = X[keep]
    if consume:
        del X
    out.layers["counts"] = counts[keep]
    if not consume:
        adata.X, adata.layers["counts"] = X, counts
    return out


def cap_controls(adata):
    ct = adata.obs["cell_type"].astype(str).to_numpy()
    ctrl = (adata.obs["perturbation"] == CONTROL).to_numpy()
    keep = ~ctrl
    rng = np.random.default_rng(SEED)
    before, after = {}, {}
    for c in sorted(np.unique(ct)):
        idx = np.flatnonzero(ctrl & (ct == c))
        if len(idx) > CTRL_CAP:
            idx = rng.choice(idx, CTRL_CAP, replace=False)
        keep[idx] = True
        before[c], after[c] = int((ctrl & (ct == c)).sum()), len(idx)
    print("controls per cell type:", {c: f"{before[c]} -> {after[c]}" for c in before})
    surplus = pd.DataFrame({"obs_name": adata.obs_names[ctrl & ~keep],
                            "cell_type": ct[ctrl & ~keep]})
    out = take_rows(adata, keep, consume=True)
    out.uns["ctrl_subsample"] = {
        "seed": SEED, "cap_per_cell_type": CTRL_CAP, "control": CONTROL,
        "method": "numpy default_rng(seed).choice without replacement, cell types in sorted order",
        "cell_type_order": sorted(before),
        "capped": ("perturbation == 'control' only (pooled non-targeting NO_SITE_* guides); "
                   "intergenic ONE_NON-GENE_SITE_* labels and targeting cells untouched"),
        "n_controls_before": before, "n_controls_after": after,
        "surplus_controls": SURPLUS_TSV,
    }
    return out, surplus


def pair_sizes(obs):
    """Cells per non-control (cell_type, perturbation) pair, indexed by plain strings."""
    obs = obs.loc[obs["perturbation"] != CONTROL, ["cell_type", "perturbation"]].astype(str)
    return obs.groupby(["cell_type", "perturbation"]).size()


def is_intergenic(n):
    return n.index.get_level_values(1).str.startswith(INTERGENIC_PREFIX)


def freeze(adata):
    n = pair_sizes(adata.obs)
    small = n[n < MIN_PAIR_CELLS]
    key = pd.MultiIndex.from_frame(adata.obs[["cell_type", "perturbation"]].astype(str))
    keep = (adata.obs["perturbation"] == CONTROL).to_numpy() | ~key.isin(small.index)
    intg = is_intergenic(small)
    print(f"frozen: dropping {len(small)} labels < {MIN_PAIR_CELLS} cells ({int(small.sum())} "
          f"cells): {int((~intg).sum())} targeting pairs, {int(intg.sum())} of "
          f"{int(is_intergenic(n).sum())} intergenic (condition, label) pairs; "
          f"{len(n) - len(small)} kept")
    out = take_rows(adata, keep, consume=True)
    out.obs["train_split"] = pd.Categorical(["train"] * out.n_obs)
    out.uns["frozen"] = {
        "min_cells": MIN_PAIR_CELLS,
        "rule": "drop non-control (cell_type, perturbation) labels with < min_cells cells; "
                "controls kept",
        "dropped_cell_type": small.index.get_level_values(0).to_numpy(),
        "dropped_perturbation": small.index.get_level_values(1).to_numpy(),
        "dropped_guide_type": np.where(intg, INTERGENIC, "targeting"),
        "dropped_n_cells": small.to_numpy().astype(np.int64),
    }
    return out


def plain(df):
    return df.apply(lambda s: s.astype(str) if isinstance(s.dtype, pd.CategoricalDtype) else s)


def same_bytes(a, b):
    return (a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.indptr, b.indptr)
            and a.indices.tobytes() == b.indices.tobytes() and a.data.tobytes() == b.data.tobytes())


def same_rows(src, idx, out):
    """out is byte-identical to src[idx], compared in row blocks to bound memory."""
    if (out.dtype, out.shape, out.indptr.dtype) != (src.dtype, (len(idx), src.shape[1]),
                                                    src.indptr.dtype):
        return False
    return all(same_bytes(src[idx[b:b + BLOCK]], out[b:b + BLOCK])
               for b in range(0, len(idx), BLOCK))


def same_obsm(a, b):
    if isinstance(b, pd.DataFrame):
        return isinstance(a, pd.DataFrame) and a.equals(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_meta(path, src, extra_uns):
    """obs/var/obsm/uns of `path` against the source; returns (obs, uns, source row index)."""
    out = {k: read_part(path, k) for k in META}
    obs = out["obs"]
    idx = src["obs"].index.get_indexer(obs.index)
    assert obs.index.is_unique and (idx >= 0).all() and np.all(np.diff(idx) > 0), path
    assert plain(obs).equals(plain(src["obs"].iloc[idx])), f"{path}: obs differs"
    assert out["var"].equals(src["var"]), f"{path}: var differs"
    assert set(out["obsm"]) == set(src["obsm"]), f"{path}: obsm keys differ"
    for k, v in src["obsm"].items():
        s = v.iloc[idx] if isinstance(v, pd.DataFrame) else v[idx]
        assert same_obsm(out["obsm"][k], s), f"{path}: obsm['{k}'] differs"
    assert set(out["uns"]) == set(src["uns"]) | set(extra_uns), f"{path}: uns keys differ"
    for k, v in src["uns"].items():
        assert out["uns"][k] == v, f"{path}: uns['{k}'] not carried over"
    return obs, out["uns"], idx


def check_matrices(paths, src_path, idx):
    """X and counts of every output byte-identical to their source rows, one matrix at a time."""
    for key in MATRICES:
        src = read_part(src_path, key)
        for name, path in paths.items():
            assert same_rows(src, idx[name], read_part(path, key)), f"{path}: {key} differs"
        del src
        print(f"  {key}: all {len(paths)} files byte-identical to their source rows")


def summary(obs, name, ctrl_before):
    ct = obs["cell_type"].astype(str)
    n = pair_sizes(obs)
    intg = is_intergenic(n)
    cols = {"cells": ct.value_counts(),
            "ctrl before": ctrl_before,
            "ctrl after": (obs["perturbation"] == CONTROL).groupby(ct).sum()}
    for lab, s in (("tgt", n[~intg]), ("intg", n[intg])):
        cols[f"{lab} pairs"] = s.groupby(level=0).size()
        cols[f"{lab}>={REPORT_MIN}"] = (s >= REPORT_MIN).groupby(level=0).sum()
        cols[f"{lab}>={MIN_PAIR_CELLS}"] = (s >= MIN_PAIR_CELLS).groupby(level=0).sum()
        cols[f"{lab} median"] = s.groupby(level=0).median()
    tab = pd.DataFrame(cols).reindex(sorted(ct.unique()))
    total = {c: tab[c].sum() for c in tab.columns if not c.endswith("median")}
    total["tgt median"], total["intg median"] = n[~intg].median(), n[intg].median()
    tab.loc["total"] = pd.Series(total)
    counts = [c for c in tab.columns if not c.endswith("median")]
    tab[counts] = tab[counts].fillna(0).astype(int)
    print(f"\n{name}  (tgt = targeting (condition, gene) pairs; intg = intergenic (condition, "
          f"label) pairs; median = cells per pair)\n{tab.to_string()}")


def validate(paths, src_path, cell_types):
    print("\nvalidating written files against the source")
    src = {k: read_part(src_path, k) for k in META}
    files = {k: paths[k] for k in ["label_input", *cell_types, "frozen"]}
    idx = {}

    obs, uns, idx["label_input"] = check_meta(paths["label_input"], src, ["ctrl_subsample"])
    ctrl = (obs["perturbation"] == CONTROL).to_numpy()
    src_ctrl = src["obs"]["perturbation"] == CONTROL
    assert (~ctrl).sum() == (~src_ctrl).sum(), "perturbed or intergenic cells lost"
    n_src = src_ctrl.groupby(src["obs"]["cell_type"].astype(str)).sum()
    n_out = pd.Series(ctrl).groupby(obs["cell_type"].astype(str).to_numpy()).sum()
    assert n_out.equals(np.minimum(n_src, CTRL_CAP)), "control cap not applied as specified"
    rec = uns["ctrl_subsample"]
    assert (rec["n_controls_before"] == n_src.to_dict()
            and rec["n_controls_after"] == n_out.to_dict())
    kept = pd.read_csv(paths["kept_controls"], sep="\t")
    assert kept["obs_name"].tolist() == obs.index[ctrl].tolist()
    assert kept["cell_type"].tolist() == obs["cell_type"].astype(str)[ctrl].tolist()
    surplus = pd.read_csv(paths["surplus_controls"], sep="\t")
    src_ctrl_names = src["obs"].index[src_ctrl.to_numpy()]
    assert surplus["obs_name"].tolist() == src_ctrl_names[
        ~src_ctrl_names.isin(kept["obs_name"])].tolist(), "surplus != source controls minus kept"
    assert surplus["cell_type"].tolist() == src["obs"].loc[surplus["obs_name"], "cell_type"].astype(
        str).tolist()
    assert surplus.groupby("cell_type").size().to_dict() == {
        c: n_src[c] - CTRL_CAP for c in n_src.index if n_src[c] > CTRL_CAP}
    print(f"  {paths['label_input'].name}: {len(obs)} cells, obs/var/obsm/uns match; "
          f"{len(kept)} kept + {len(surplus)} surplus controls = {int(src_ctrl.sum())} source "
          "controls")

    for ct in cell_types:
        o, _, idx[ct] = check_meta(paths[ct], src, ["ctrl_subsample"])
        assert o.index.equals(obs.index[(obs["cell_type"] == ct).to_numpy()]), \
            f"{ct}: not the label input's subset"
        print(f"  {paths[ct].name}: {len(o)} cells, the label input's {ct} rows")

    fz, fz_uns, idx["frozen"] = check_meta(paths["frozen"], src, ["ctrl_subsample", "frozen"])
    n_all, n_fz = pair_sizes(obs), pair_sizes(fz)
    assert (n_fz >= MIN_PAIR_CELLS).all() and n_fz.equals(n_all[n_all >= MIN_PAIR_CELLS])
    small = n_all[n_all < MIN_PAIR_CELLS]
    assert list(zip(fz_uns["frozen"]["dropped_cell_type"], fz_uns["frozen"]["dropped_perturbation"],
                    fz_uns["frozen"]["dropped_n_cells"])) == [(*k, v) for k, v in small.items()]
    assert fz.index[(fz["perturbation"] == CONTROL).to_numpy()].equals(obs.index[ctrl]), \
        "controls not kept"
    assert (fz["train_split"] == "train").all()
    print(f"  {paths['frozen'].name}: {len(fz)} cells, obs/var/obsm/uns match, "
          f"{len(n_fz)} labels >= {MIN_PAIR_CELLS} kept, {len(small)} dropped")

    check_matrices(files, src_path, idx)

    ctrl_before = n_src.rename(None)
    summary(src["obs"], src_path.name, ctrl_before)
    summary(obs, paths["label_input"].name, ctrl_before)
    summary(fz, paths["frozen"].name, ctrl_before)
    intg = n_all[is_intergenic(n_all)]
    print(f"\nintergenic (condition, label) pairs in the label input: {len(intg)}, "
          f"{int((intg >= MIN_PAIR_CELLS).sum())} with >= {MIN_PAIR_CELLS} cells (kept in the "
          f"model input), {int((intg < MIN_PAIR_CELLS).sum())} dropped; "
          f"cells per pair min/median/max {intg.min()}/{intg.median():g}/{intg.max()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help=f"holds {SOURCE}.h5ad; outputs go here too")
    args = p.parse_args()

    d = Path(args.dir)
    src_path = d / f"{SOURCE}.h5ad"
    obs = read_part(src_path, "obs")
    check_source_labels(obs)
    cell_types = sorted(obs["cell_type"].astype(str).unique())
    paths = output_paths(d, cell_types)
    exists = [str(q) for q in paths.values() if q.exists()]
    if exists:
        raise SystemExit("refusing to overwrite existing outputs:\n  " + "\n  ".join(exists))

    src = ad.read_h5ad(src_path)
    assert src.obs_names.is_unique and src.layers["counts"].dtype == np.int32
    print(f"source: {src.n_obs} cells x {src.n_vars} genes")
    capped, surplus = cap_controls(src)
    del src  # its matrices were consumed by cap_controls; re-read for validation
    print(f"label input: {capped.n_obs} cells")
    capped.write_h5ad(paths["label_input"], compression="gzip")
    ctrl = (capped.obs["perturbation"] == CONTROL).to_numpy()
    pd.DataFrame({"obs_name": capped.obs_names[ctrl],
                  "cell_type": capped.obs["cell_type"].astype(str).to_numpy()[ctrl]}).to_csv(
        paths["kept_controls"], sep="\t", index=False)
    surplus.to_csv(paths["surplus_controls"], sep="\t", index=False)
    for ct in cell_types:
        take_rows(capped, (capped.obs["cell_type"] == ct).to_numpy()).write_h5ad(
            paths[ct], compression="gzip")

    frozen = freeze(capped)
    del capped  # consumed by freeze
    print(f"frozen: {frozen.n_obs} cells")
    frozen.write_h5ad(paths["frozen"], compression="gzip")
    del frozen

    validate(paths, src_path, cell_types)


if __name__ == "__main__":
    main()
