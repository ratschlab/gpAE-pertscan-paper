"""Write the scoring configs of the latent scorer from the dataset table and the latent manifest.

One config per value of the ``config`` column of the manifest (scoring/latents.tsv). A config
holds the data block of its dataset (scoring/datasets.tsv: cell-type and perturbation columns,
control label, cell types, label folder, label column and threshold), the per-dataset scorer
settings (``silhouette_grid`` for Santinha, ``min_pert_cells`` for the simulated screens), the
responder selection folder of responding-half configs, and its latents (``methods``), in manifest
order. Rows of the scheme ``control_null`` are surplus-control encodings read by the held-out
control null analysis; they get no config.

Paths:
- datasets.tsv paths start with ``{repo}`` (this repository) or ``{data}`` (--data-root);
- latents.tsv paths (``latent``, ``selection``) are relative to --latent-root, e.g.
  ``<dataset>/<method>/seed<N>/latent.h5ad`` for a trained model.

Writes <out-dir>/<config>.yaml and <out-dir>/commands.txt, one scorer command per config and
statistic (scores go to <scores-dir>/<config>_cal_<statistic>/).

Example (from the repository root; the five-seed benchmark configs):
  python -m scoring.make_configs --latent-root /path/to/latents --data-root /path/to/data \\
      --family five_seed_benchmark --out-dir configs --scores-dir scores
"""
import argparse
import csv
import json
import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STATISTICS = ("l2", "energy", "silhouette")
NO_CONFIG_SCHEMES = {"control_null"}
# The simulated screens are scored with the Monte-Carlo check and the Hotelling column on (l2
# only); z does not depend on either.
_MC_HOTELLING = "--set validate_mc=true --set hotelling_analytic=true"
EXTRA_FLAGS = {("simulated_screens", "l2"): _MC_HOTELLING,
               ("simulated_penetrance", "l2"): _MC_HOTELLING}


def read_tsv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def resolve(path, data_root):
    """Replace a leading {repo} or {data} by the repository root or the data root."""
    if path.startswith("{repo}/"):
        return os.path.join(REPO, path[len("{repo}/"):])
    if path.startswith("{data}/"):
        if data_root is None:
            raise SystemExit(f"{path} needs --data-root")
        return os.path.join(data_root, path[len("{data}/"):])
    raise ValueError(f"path must start with {{repo}} or {{data}}: {path}")


def build_configs(datasets, latents, latent_root, data_root, families=None, configs=None):
    """{config name: OrderedDict config} for the selected manifest rows."""
    ds_by_key = {d["dataset"]: d for d in datasets}
    groups = OrderedDict()
    for r in latents:
        if r["scheme"] in NO_CONFIG_SCHEMES:
            continue
        if families and r["family"] not in families:
            continue
        if configs and r["config"] not in configs:
            continue
        groups.setdefault(r["config"], []).append(r)
    out = OrderedDict()
    for name, rows in groups.items():
        for col in ("dataset", "cell_types", "selection"):
            vals = {r[col] for r in rows}
            if len(vals) != 1:
                raise ValueError(f"config {name}: rows disagree on {col}: {sorted(vals)}")
        d = ds_by_key[rows[0]["dataset"]]
        cell_types = (rows[0]["cell_types"] or d["cell_types"]).split(";")
        cfg = OrderedDict()
        cfg["task_name"] = name
        cfg["original_data"] = OrderedDict([
            ("h5ad_path", resolve(d["data_object"], data_root)),
            ("cell_type_column", d["cell_type_column"]),
            ("perturbation_column", d["perturbation_column"]),
            ("control_condition", d["control"]),
            ("cell_types_of_interest", cell_types)])
        cfg["significance"] = OrderedDict([
            ("dir", resolve(d["label_dir"], data_root)),
            ("column", d["label_column"]),
            ("threshold", float(d["label_threshold"]))])
        if d["silhouette_grid"]:
            cfg["silhouette_grid"] = int(d["silhouette_grid"])
        if d["min_pert_cells"]:
            cfg["min_pert_cells"] = int(d["min_pert_cells"])
        if rows[0]["selection"]:
            cfg["responder_selection_dir"] = os.path.join(latent_root, rows[0]["selection"])
        cfg["methods"] = [OrderedDict([("name", r["name"]),
                                       ("latent_h5ad", os.path.join(latent_root, r["latent"]))])
                          for r in rows]
        names = [m["name"] for m in cfg["methods"]]
        if len(set(names)) != len(names):
            raise ValueError(f"config {name}: duplicate method names")
        out[name] = (cfg, rows)
    return out


def _q(v):
    """A YAML scalar: strings double-quoted (JSON quoting is valid YAML), numbers as they are."""
    return json.dumps(v) if isinstance(v, str) else repr(v)


def to_yaml(cfg, rows):
    r0 = rows[0]
    roles = sorted({r["role"] for r in rows})
    lines = [f"# Scoring config {cfg['task_name']} ({r0['family'].replace('_', ' ')}, "
             f"dataset {r0['dataset']}).",
             "# Written by scoring/make_configs.py from scoring/datasets.tsv and "
             "scoring/latents.tsv."]
    if "anchor" in roles:
        lines.append("# Rows marked 'anchor' re-score a latent with stored scores from another "
                     "config, as a check.")
    lines += [f"task_name: {_q(cfg['task_name'])}", "", "original_data:"]
    od = cfg["original_data"]
    for k in ("h5ad_path", "cell_type_column", "perturbation_column", "control_condition"):
        lines.append(f"  {k}: {_q(od[k])}")
    lines.append("  cell_types_of_interest:")
    lines += [f"    - {_q(c)}" for c in od["cell_types_of_interest"]]
    lines += ["", "significance:"]
    for k, v in cfg["significance"].items():
        lines.append(f"  {k}: {_q(v)}")
    lines.append("")
    for k in ("silhouette_grid", "min_pert_cells", "responder_selection_dir"):
        if k in cfg:
            lines.append(f"{k}: {_q(cfg[k])}")
    lines.append("methods:")
    for m, r in zip(cfg["methods"], rows):
        note = f"{r['method']}" + (f", seed {r['seed']}" if r["seed"] else "") + (
            f", {r['scheme'].replace('_', ' ')}" if r["scheme"] != "all_cells" else "") + (
            " (anchor)" if r["role"] == "anchor" else "")
        lines += [f"  # {note}", f"  - name: {_q(m['name'])}",
                  f"    latent_h5ad: {_q(m['latent_h5ad'])}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--latents", default=os.path.join(HERE, "latents.tsv"),
                    help="latent manifest (default: scoring/latents.tsv)")
    ap.add_argument("--datasets", default=os.path.join(HERE, "datasets.tsv"),
                    help="dataset table (default: scoring/datasets.tsv)")
    ap.add_argument("--latent-root", required=True, help="folder the manifest's paths are under")
    ap.add_argument("--data-root", default=None,
                    help="folder of the data objects and simulated screens "
                         "({data} in datasets.tsv)")
    ap.add_argument("--out-dir", required=True, help="where the configs are written")
    ap.add_argument("--scores-dir", default="scores",
                    help="output root written into commands.txt (default: scores)")
    ap.add_argument("--family", action="append", default=[],
                    help="only configs of this family (repeatable; default: all)")
    ap.add_argument("--config", action="append", default=[],
                    help="only this config (repeatable; default: all)")
    ap.add_argument("--statistics", default=",".join(STATISTICS),
                    help="statistics listed in commands.txt (default: l2,energy,silhouette)")
    a = ap.parse_args(argv)
    built = build_configs(read_tsv(a.datasets), read_tsv(a.latents), a.latent_root, a.data_root,
                          set(a.family), set(a.config))
    if not built:
        sys.exit("no config selected")
    os.makedirs(a.out_dir, exist_ok=True)
    cmds = []
    for name, (cfg, rows) in built.items():
        path = os.path.join(a.out_dir, f"{name}.yaml")
        with open(path, "w") as f:
            f.write(to_yaml(cfg, rows))
        for stat in a.statistics.split(","):
            extra = EXTRA_FLAGS.get((rows[0]["family"], stat))
            cmds.append(f"python -m scoring.benchmark_permutation_null --config {path} "
                        f"--statistic {stat} --out-dir {a.scores_dir}/{name}_cal_{stat}"
                        + (f" {extra}" if extra else ""))
    with open(os.path.join(a.out_dir, "commands.txt"), "w") as f:
        f.write("\n".join(cmds) + "\n")
    print(f"[make_configs] {len(built)} configs, {len(cmds)} scorer commands -> {a.out_dir}")


if __name__ == "__main__":
    main()
