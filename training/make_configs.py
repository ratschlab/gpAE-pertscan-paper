"""Write the experiment configs of the paper's gpAE, NB-VAE, CRPS and MSE-AE runs.

For every dataset, backbone and seed this writes the experiment YAML that `gpAE train` reads, with
gpAE's own config writer and default recipe (gpae.hyperparams and gpae.config, the code behind
`gpAE init`) plus the seed. One file per dataset, backbone and seed drives these models:

    backbone      command (run in <out-dir>)                         model
    nb_vae        gpAE train --experiment <name>                     gpAE-NB
    nb_vae        gpAE train --unweighted --experiment <name>        NB-VAE
    hurdle_crps   gpAE train --experiment <name>                     gpAE-CRPS
    hurdle_crps   gpAE train --unweighted --experiment <name>        CRPS
    mse           gpAE train --mse --experiment <name>               MSE-AE

The derived settings (training steps, Bonferroni alpha, Hill n, KL weight, variance moderation)
follow from the dataset statistics in training/dataset_stats.tsv or, with --stats data, from the
model-input files as `gpAE init` computes them; differences from the table are then reported.

Inputs and outputs:
  training/datasets.tsv        column names, control label and cell types of each dataset
  training/dataset_stats.tsv   the dataset statistics of the paper's configs
  <data-dir>/<dataset>_model_input.h5ad   written into each config (read only with --stats data)
  <out-dir>/conf/experiment/<dataset>_<backbone>_seed<seed>.yaml   the configs
  <out-dir>/commands.tsv       one row per run: dataset, model, seed, experiment, command

Example:
  python training/make_configs.py --data-dir <data> --out-dir runs
  cd runs && gpAE train --experiment shi_nb_vae_seed42
"""
import argparse
import contextlib
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS_TSV = HERE / "datasets.tsv"
STATS_TSV = HERE / "dataset_stats.tsv"

DATASETS = ("shi", "santinha", "frangieh", "replogle_essential", "replogle_genome_wide")
BACKBONES = ("nb_vae", "hurdle_crps", "mse")
SEEDS = (42, 1, 2, 3, 4)
# backbone -> (model, `gpAE train` flags) for each model one config of that backbone trains
MODELS = {
    "nb_vae": (("gpAE-NB", ""), ("NB-VAE", "--unweighted")),
    "hurdle_crps": (("gpAE-CRPS", ""), ("CRPS", "--unweighted")),
    "mse": (("MSE-AE", "--mse"),),
}
# what `gpAE init` writes without --batch-size / --budget-scale (both decide the step counts)
BATCH_SIZE = 512
BUDGET_SCALE = 1.0


def read_tsv(path):
    """Rows of a tab-separated table as dicts, keyed by the header."""
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def load_wiring(path=DATASETS_TSV):
    """{dataset: wiring} from datasets.tsv; list-valued columns are split at ';'."""
    out = {}
    for row in read_tsv(path):
        row = dict(row)
        row["cell_types"] = row["cell_types"].split(";")
        row["backbones"] = row["backbones"].split(";")
        out[row["dataset"]] = row
    return out


def load_recorded_stats(path=STATS_TSV):
    """{dataset: stats} from dataset_stats.tsv, in the form gpae.hyperparams.derive_all takes."""
    out = {}
    for row in read_tsv(path):
        out[row["dataset"]] = {
            "N_cells": int(row["n_cells"]),
            "N_genes": int(row["n_genes"]),
            "N_CT": int(row["n_cell_types"]),
            "N_pert_per_CT": int(row["n_perturbations_per_cell_type"]),
            "N_pairs": int(row["n_pairs"]),
            "median_cells_per_pert": int(row["median_cells_per_pair"]),
            "n_ctrl": int(row["n_control_cells"]),
            "pert_counts_per_ct": [int(x) for x in row["pairs_per_cell_type"].split(";")],
            "min_cells": int(row["min_cells_per_pair"]),
        }
    return out


def data_stats(h5ad, wiring, min_cells):
    """The statistics `gpAE init` computes from a model-input file."""
    from gpae.hyperparams import compute_dataset_stats
    return compute_dataset_stats(h5ad_path=str(h5ad), ct_col=wiring["cell_type_column"],
                                 pert_col=wiring["perturbation_column"],
                                 ctrl=wiring["control_label"], cell_types=wiring["cell_types"],
                                 min_cells=min_cells)


def recipe_settings():
    """The settings of gpAE's default recipe (what `gpAE init` applies without flags)."""
    from gpae.hyperparams import DEFAULT_RECIPE, resolve_recipe
    settings, overrides = resolve_recipe(DEFAULT_RECIPE, {})
    return DEFAULT_RECIPE, settings, overrides


def derive_params(stats):
    """The derived parameters, as gpae.cli.cmd_init computes them under the default recipe."""
    from gpae.hyperparams import BUDGET_TAPER_N, derive_all
    recipe, settings, overrides = recipe_settings()
    if stats["min_cells"] != settings["min_cells"]:
        raise ValueError(f"statistics computed with min_cells {stats['min_cells']}, but the recipe "
                         f"uses {settings['min_cells']}")
    params = derive_all(stats, batch_size=BATCH_SIZE, budget_scale=BUDGET_SCALE,
                        budget_rule=settings["budget_rule"], budget_taper_n=BUDGET_TAPER_N,
                        cap_rule=settings["cap_rule"], cap_fixed=settings["cap_fixed"],
                        refinement=settings["refinement"])
    params.update(recipe=recipe, recipe_overrides=list(overrides), clf_tau=settings["clf_tau"])
    return params, settings


def experiment_name(dataset, backbone, seed):
    return f"{dataset}_{backbone}_seed{seed}"


def write_config(out_path, name, dataset, backbone, seed, wiring, params, settings, data_dir):
    """Write one experiment YAML with gpae.config.write_experiment_yaml, then its seed."""
    from gpae.config import write_experiment_yaml
    h5ad = Path(data_dir) / wiring["data_file"]
    with contextlib.redirect_stdout(io.StringIO()):
        write_experiment_yaml(
            params=params, experiment_name=name, data_raw_path=str(h5ad),
            data_processed_dir=str(Path(data_dir)), data_processed_file_name=h5ad.name,
            u_column=wiring["guide_score_column"], guide_column=wiring["guide_column"],
            perturbation_column=wiring["perturbation_column"], cell_types=wiring["cell_types"],
            cell_type_column=wiring["cell_type_column"],
            control_condition=wiring["control_label"], output_path=str(out_path),
            backbone=backbone, clf_tau=settings["clf_tau"], lib_size_conditioning=True,
            lib_size_column=wiring["lib_size_column"], use_all_as_train=True)
    with open(out_path, "a") as fh:
        fh.write(f"# random seed of this run (the paper trained seeds "
                 f"{', '.join(map(str, SEEDS))})\nseed: {seed}\n")


def compare_stats(recorded, computed):
    """Lines naming each statistic that differs between the recorded and computed values."""
    keys = ("N_cells", "N_genes", "N_CT", "N_pert_per_CT", "N_pairs", "median_cells_per_pert",
            "n_ctrl", "pert_counts_per_ct")
    return [f"{k}: recorded {recorded[k]}, computed {computed[k]}" for k in keys
            if recorded[k] != computed[k]]


def make_configs(data_dir, out_dir, datasets=DATASETS, backbones=BACKBONES, seeds=SEEDS,
                 stats_source="recorded", wiring=None, recorded=None):
    """Write every config and commands.tsv; return the rows of commands.tsv."""
    wiring = wiring or load_wiring()
    recorded = recorded or load_recorded_stats()
    exp_dir = Path(out_dir) / "conf" / "experiment"
    exp_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in datasets:
        w = wiring[ds]
        stats = recorded[ds]
        if stats_source == "data":
            stats = data_stats(Path(data_dir) / w["data_file"], w, recorded[ds]["min_cells"])
            diffs = compare_stats(recorded[ds], stats)
            for line in diffs:
                print(f"[{ds}] statistics differ from those behind the paper's configs: {line}")
        params, settings = derive_params(stats)
        for bb in backbones:
            if bb not in w["backbones"]:
                continue
            for seed in seeds:
                name = experiment_name(ds, bb, seed)
                write_config(exp_dir / f"{name}.yaml", name, ds, bb, seed, w, params, settings,
                             data_dir)
                for model, flags in MODELS[bb]:
                    cmd = " ".join(x for x in ("gpAE train", flags, "--experiment", name) if x)
                    rows.append({"dataset": ds, "model": model, "seed": seed, "experiment": name,
                                 "command": cmd})
    with open(Path(out_dir) / "commands.tsv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["dataset", "model", "seed", "experiment", "command"],
                            delimiter="\t", lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", required=True,
                    help="folder holding <dataset>_model_input.h5ad; written into the configs")
    ap.add_argument("--out-dir", required=True,
                    help="writes conf/experiment/*.yaml and commands.tsv here; run gpAE train here")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--stats", choices=["recorded", "data"], default="recorded",
                    help="'recorded' (default): the statistics behind the paper's configs; "
                         "'data': computed from the model-input files, as gpAE init does")
    a = ap.parse_args(argv)
    rows = make_configs(a.data_dir, a.out_dir, a.datasets, a.backbones, a.seeds, a.stats)
    n_cfg = len({r["experiment"] for r in rows})
    print(f"wrote {n_cfg} configs to {Path(a.out_dir) / 'conf' / 'experiment'} and "
          f"{len(rows)} training commands to {Path(a.out_dir) / 'commands.tsv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
