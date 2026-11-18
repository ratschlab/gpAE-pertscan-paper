"""Per-cell guide UMI counts: the guide, UMI and library columns of the model inputs' obs.

Reads only the obs of each model input (anndata backed mode; the expression stays on disk). For
every dataset it writes:
  obs_columns_<key>.tsv    every obs column with its dtype and 3 example values (documents which
                           objects carry guide UMI counts)
  guide_cols_<key>.csv.gz  obs_name, cell_type, perturbation and every column whose name looks like
                           a guide, UMI or library column (regular expression PATTERN below)
  info.json                the files read, their sizes and the columns kept
Supplementary Fig. 2 uses `gRNA_umi_count` (Santinha, guide-RNA UMIs per cell) and `guide_umi_top`
(Shi, UMIs of the assigned guide). Frangieh's `UMI_count` is the cell's RNA library size and the
Replogle deposits hold no guide UMI counts, so neither enters the figure. Refuses to write into an
existing folder.

Example:
  python -m analyses.guide_umi_response.guide_umi_columns \\
      --model-input santinha=<data>/santinha_model_input.h5ad \\
      --model-input shi=<data>/shi_model_input.h5ad --out guide_umi
"""
import argparse
import json
import os
import re
import time

import pandas as pd

PATTERN = re.compile(r"umi|guide|grna|sgrna|sgid|lib|ncount|n_count|total_counts", re.I)


def guide_columns(obs):
    """obs_name, cell_type and perturbation (where present), then every column matching PATTERN."""
    keep = [c for c in ("cell_type", "perturbation") if c in obs.columns]
    keep += [c for c in obs.columns if PATTERN.search(c) and c not in keep]
    out = obs[keep].copy()
    out.insert(0, "obs_name", obs.index.astype(str))
    return out, keep


def main(argv=None):
    import anndata as ad
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-input", action="append", required=True, metavar="KEY=PATH",
                    help="dataset key and its model input, e.g. "
                         "shi=<data>/shi_model_input.h5ad (repeatable)")
    ap.add_argument("--out", required=True, help="new output folder")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; refusing to overwrite")
    files = dict(x.split("=", 1) for x in a.model_input)
    os.makedirs(a.out)
    info = {}
    for ds, path in files.items():
        t0 = time.time()
        if not os.path.exists(path):
            info[ds] = {"path": path, "missing": True}
            print(f"[{ds}] missing {path}", flush=True)
            continue
        adata = ad.read_h5ad(path, backed="r")
        obs = adata.obs
        rows = []
        for c in obs.columns:
            ex = obs[c].head(3).astype(str).tolist()
            rows.append((c, str(obs[c].dtype), " | ".join(ex)))
        pd.DataFrame(rows, columns=["column", "dtype", "examples"]).to_csv(
            os.path.join(a.out, f"obs_columns_{ds}.tsv"), sep="\t", index=False)
        out, keep = guide_columns(obs)
        out.to_csv(os.path.join(a.out, f"guide_cols_{ds}.csv.gz"), index=False)
        info[ds] = {"path": path, "size": os.path.getsize(path), "n_obs": int(adata.n_obs),
                    "columns_kept": keep, "sec": round(time.time() - t0, 1)}
        adata.file.close()
        print(f"[{ds}] n_obs {adata.n_obs:,} kept {keep} ({time.time() - t0:.0f} s)", flush=True)
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
