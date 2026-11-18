"""Prepare one fit for decoding: its cohort latent and its decoder manifest (reconstruct_subset.py).

The decoder draws its 10,000 cells on the latent's cell order, so every method of a dataset must
present the same cells in the same order. This script
1. checks that the inputs exist and, when given, the md5 of the data object and the sha256 of the
   model config and checkpoint;
2. fixes the cohort: all cells of the latent, or with --pairs only the cells of the listed
   (cell type, perturbation) pairs and the control cells of the listed cell types (Santinha: the
   84 evaluated pairs and their controls, 38,941 cells); the cell set must be in the data
   object;
3. puts the cells in data-object order and adds the perturbation and cell-type columns from the
   data object when the latent lacks them; when anything changed, writes the cohort latent to
   <out-dir>/cohort/<key>.h5ad (with a .json record: source md5, cohort hash, what changed);
4. writes the decoder manifest <out-dir>/manifests/<key>.json ({"runs": [row]}).
Refuses to overwrite an existing cohort latent or manifest that differs.

Example (Santinha gpAE-NB, seed 42):
  python -m scoring.reconstruction.prep_row --key santinha__gpae_nb__s42 --dataset santinha \\
      --method gpAE-NB --seed 42 --kind gpae --data data/santinha_model_input.h5ad \\
      --latent latents/santinha/gpae_nb_seed42.h5ad --checkpoint runs/.../model.pt \\
      --config runs/.../config.yaml --cell-type-column cell_types_broad \\
      --perturbation-column perturbation --control control \\
      --pairs labels/tables/santinha/validated_pairs.csv \\
      --cell-types Interneurons,Deep_layer_neurons,Supp_layer_neurons --out-dir recon
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

KINDS = ("gpae", "mse", "scvi", "cvi", "cvip")


def digest(p, alg="sha256"):
    h = hashlib.new(alg)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_pairs(path):
    import pandas as pd
    t = pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tsv.gz")) else ",")
    if "ct" in t.columns and "cell_type" not in t.columns:
        t = t.rename(columns={"ct": "cell_type", "pert": "perturbation"})
    return set(zip(t["cell_type"].astype(str), t["perturbation"].astype(str)))


def build_row(a):
    row = dict(key=a.key, dataset=a.dataset, method=a.method, seed=a.seed, kind=a.kind,
               data=os.path.abspath(a.data), checkpoint=os.path.abspath(a.checkpoint),
               cell_type_column=a.cell_type_column, perturbation_column=a.perturbation_column)
    if a.config:
        row["config"] = os.path.abspath(a.config)
    for k in ("data_md5", "config_sha256", "expected_checkpoint_sha256"):
        if getattr(a, k):
            row[k] = getattr(a, k)
    if a.kind in ("cvi", "cvip"):
        row.update(background_label=a.control, expected_background_count=a.background_count,
                   background_evidence=a.background_evidence)
    if a.kind == "cvip":
        row.update(training_split=os.path.abspath(a.training_split),
                   training_split_sha256=digest(a.training_split), cvip_module=a.cvip_module)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", required=True, help="name of the fit, e.g. shi__gpae_nb__s42")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--method", required=True, help="paper method name, e.g. gpAE-NB")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--kind", required=True, choices=KINDS, help="decoder adapter")
    ap.add_argument("--data", required=True, help="the data object the model trained on")
    ap.add_argument("--latent", required=True, help="the model's latent of the data object")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", help="model config (gpae, mse)")
    ap.add_argument("--cell-type-column", required=True)
    ap.add_argument("--perturbation-column", required=True)
    ap.add_argument("--control", default="control", help="control label")
    ap.add_argument("--pairs", help="pair table; restricts the cohort to these pairs + controls")
    ap.add_argument("--cell-types", help="comma-separated cell types of the cohort (with --pairs)")
    ap.add_argument("--data-md5", help="expected md5 of the data object (checked)")
    ap.add_argument("--config-sha256", help="expected sha256 of the model config (checked)")
    ap.add_argument("--expected-checkpoint-sha256", help="checked by the decoder")
    ap.add_argument("--background-count", type=int,
                    help="ContrastiveVI(+): number of background (control) cells in training")
    ap.add_argument("--background-evidence", default="training data: control label",
                    help="ContrastiveVI(+): where the background membership comes from")
    ap.add_argument("--training-split", help="ContrastiveVI+: obs_name,group table of training")
    ap.add_argument("--cvip-module", default="models.contrastive_vi_plus",
                    help="ContrastiveVI+: module that defines ContrastiveVIPlusModel")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    import anndata as ad
    import pandas as pd

    for p in [a.data, a.latent, a.checkpoint] + ([a.config] if a.config else []):
        if not os.path.exists(p):
            sys.exit(f"missing input {p}")
    if a.data_md5 and digest(a.data, "md5") != a.data_md5:
        sys.exit("data object md5 differs from --data-md5")
    if a.config_sha256 and digest(a.config) != a.config_sha256:
        sys.exit("config sha256 differs from --config-sha256")
    if a.kind in ("cvi", "cvip") and a.background_count is None:
        sys.exit("--background-count is needed for ContrastiveVI and ContrastiveVI+")
    if a.kind == "cvip" and not a.training_split:
        sys.exit("--training-split is needed for ContrastiveVI+")
    row = build_row(a)
    ct, pert = a.cell_type_column, a.perturbation_column
    D = ad.read_h5ad(a.data, backed="r")
    obs = D.obs[[ct, pert]].copy()
    D.file.close()
    data_names = pd.Index(obs.index.astype(str))
    L = ad.read_h5ad(a.latent)
    names = pd.Index(L.obs_names.astype(str))
    assert names.is_unique and data_names.is_unique
    rec = dict(key=a.key, source=os.path.abspath(a.latent), source_md5=digest(a.latent, "md5"))
    if a.pairs:
        P = read_pairs(a.pairs)
        cts = a.cell_types.split(",") if a.cell_types else sorted({c for c, _ in P})
        c_s, p_s = obs[ct].astype(str).to_numpy(), obs[pert].astype(str).to_numpy()
        keep = np.array([(c in cts) and (((c, q) in P) or q == a.control)
                         for c, q in zip(c_s, p_s)])
        cohort = data_names[keep]                     # data-object order
        rec["cohort"] = dict(rule="cells of the listed pairs and the controls of the cell types",
                             n=int(len(cohort)), n_controls=int((p_s[keep] == a.control).sum()),
                             pairs=os.path.abspath(a.pairs), cell_types=cts)
    else:
        missing = names.difference(data_names)
        assert not len(missing), f"{len(missing)} latent cells are not in the data object"
        cohort = data_names[data_names.isin(names)]   # the latent's cells, in data-object order
        rec["cohort"] = dict(rule="all cells of the latent", n=int(len(cohort)))
    miss = cohort.difference(names)
    assert len(miss) == 0, f"{len(miss)} cohort cells missing from the latent"
    rec["cohort"]["sha256"] = hashlib.sha256("\n".join(cohort).encode()).hexdigest()
    added = [col for col in (pert, ct) if col not in L.obs.columns]
    reordered = not names.equals(cohort)
    if reordered or added:
        B = L[cohort].copy()
        assert pd.Index(B.obs_names.astype(str)).equals(cohort)
        for col in (pert, ct):
            ref = obs.loc[cohort, col].astype(str).to_numpy()
            if col in B.obs.columns:
                assert np.array_equal(B.obs[col].astype(str).to_numpy(), ref), \
                    f"latent obs[{col}] differs from the data object"
            else:
                B.obs[col] = obs.loc[cohort, col].values
        X = B.X if isinstance(B.X, np.ndarray) else B.X.toarray()
        assert np.isfinite(X).all()
        outp = os.path.join(a.out_dir, "cohort", f"{a.key}.h5ad")
        if os.path.exists(outp):
            s = json.load(open(outp + ".json"))
            assert s["source_md5"] == rec["source_md5"] and \
                s["cohort"]["sha256"] == rec["cohort"]["sha256"], "existing cohort latent differs"
        else:
            os.makedirs(os.path.dirname(outp), exist_ok=True)
            B.write_h5ad(outp)
            rec.update(n_in=int(L.n_obs), n_out=int(B.n_obs), reordered=bool(reordered),
                       obs_columns_added_from_data=added, output_md5=digest(outp, "md5"))
            json.dump(rec, open(outp + ".json", "w"), indent=1)
        row["latent"] = os.path.abspath(outp)
    else:
        row["latent"] = os.path.abspath(a.latent)
    man = os.path.join(a.out_dir, "manifests", f"{a.key}.json")
    txt = json.dumps(dict(runs=[row]), indent=1, sort_keys=True)
    if os.path.exists(man):
        assert open(man).read() == txt, f"existing manifest {man} differs"
    else:
        os.makedirs(os.path.dirname(man), exist_ok=True)
        open(man, "w").write(txt)
    print(json.dumps(dict(manifest=man, latent=row["latent"], cohort=rec["cohort"]), indent=1))


if __name__ == "__main__":
    main()
