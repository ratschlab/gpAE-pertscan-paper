"""Own-target redraw of Replogle essential, and its list of excluded genes for the labels.

Calls data_prep/common/impute_target_genes.py on the model input before the redraw (the pairs with
at least 76 cells; the labels are made on the file with all pairs, before the redraw). Each
perturbed cell's own target count, and that of each extra gene of its label, is redrawn from one
of the k = 25 controls nearest in the top 10 PCs (seed 0). The NTCelem_* arms are untouched,
ncounts is set to the row sum, UMI_count_authors is shifted by the count change and X follows
f64_mul. The wrapper refuses if a target's own Ensembl id is measured under another name, so no
--alias is needed. The BLAS / OpenMP thread count can swap a near-tied donor (data_prep/README.md
sets it). Writes --out-name (default replogle_essential_model_input.h5ad), the sidecars
<prefix>_{pairs.tsv,cells.tsv.gz,labels.tsv} and the list <prefix>_extra_genes.tsv.

Extra genes: the flagged CRISPRi neighbours (--neighbours, from 04_neighbour_genes.py de;
--flag-column flagged, the primary BH family, or flagged_per_target) and the other Ensembl models
of a target's symbol (--self-aliases, from 04_neighbour_genes.py self-aliases), resolved through
var['gene_ids'] into one TSV that both --extra-genes-tsv and pertscan's exclude_genes_tsv read.
Rows that do not apply to the file are printed and dropped, inconsistent inputs are refused, and
an existing list is reused only if identical. If no row resolves, only own targets are redrawn
(never give that header-only list to pertscan). --resolve-only writes the list to --extra-out and
exits; on the label input it gives the labels' list, which adds the flagged targets with 40-75
cells.

Usage (from the repository root):
  python -m data_prep.replogle_essential.05_redraw_own_target \\
      --input <dir>/replogle_essential_model_input_before_redraw.h5ad \\
      [--neighbours <stem>_neighbours.tsv] [--self-aliases <stem>_self_aliases.tsv] [<options>]
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd

DEFAULT_SCRIPT = str(Path(__file__).resolve().parents[1] / "common" / "impute_target_genes.py")
NULL_PREFIX = "NTCelem_"
CONTROL = "control"
OUT_NAME = "replogle_essential_model_input.h5ad"
SIDECAR_PREFIX = "replogle_essential_redraw"
EXTRA_COLS = ["perturbation", "gene", "gene_id", "source", "tss_dist_bp", "z", "adj_p",
              "flag_column"]
# flag column -> its adjusted p
FLAG_COLUMNS = {"flagged": "adj_p", "flagged_per_target": "adj_p_target"}
ALIAS_COLS = ["perturbation", "target_gene_id", "alias_gene_id", "alias_symbol",
              "expected_var_name"]
NOTE = ("Replogle K562 essential: obs mitopercent and core_adjusted_UMI_count were computed by the "
        "authors on the original expression of all genes and are left as they are (not model "
        "features); UMI_count_authors is shifted by the count change; umi_rank_z is 0 (no guide "
        "UMIs deposited); the NTCelem_* per-element null arms and the controls are untouched")
NOTE_EXTRA = ("; extra genes imputed with the target in that label's cells (--extra-genes-tsv, "
              "column source): 'neighbour' = the flagged cis neighbour (04_neighbour_genes.py: "
              "nearest non-self gene < 5 kb of the target's TSS, Welch z < -1 and BH adj_p < 0.1 "
              "on these data; flag column {flag}); 'own_target_alias' = another Ensembl model of "
              "the target's own symbol (02 renamed it SYMBOL_ENSG...; HSPA14, TBCE)")


def k562_args(frozen, seed=0, extra_tsv=None, flag_column="flagged", out_name=OUT_NAME,
              prefix=SIDECAR_PREFIX):
    args = ["--input", str(frozen), "--out-name", out_name, "--sidecar-prefix", prefix,
            "--compression", "source",
            "--partition-col", "cell_type", "--pert-col", "perturbation", "--control", CONTROL,
            "--non-gene-prefix", NULL_PREFIX, "--multi-sep", "", "--counts-layer", "counts",
            "--lib-col", "ncounts", "--shift-col", "UMI_count_authors",
            "--stale-col", "core_adjusted_UMI_count", "--stale-col", "mitopercent",
            "--guide-type-col", "guide_type", "--guide-type-control", "non-targeting",
            "--guide-type-non-gene", "null_arm",
            "--x-convention", "f64_mul", "--max-ulp", "1", "--report-col", "gem_group", "--note",
            NOTE,
            "--donor-match", "state", "--seed", str(seed), "--k", "25", "--n-pcs", "10"]
    if extra_tsv is not None:
        args += ["--extra-genes-tsv", str(extra_tsv)]
        args[args.index("--note") + 1] = NOTE + NOTE_EXTRA.format(flag=flag_column)
    return args


def extra_path(frozen, prefix=SIDECAR_PREFIX):
    return Path(frozen).with_name(f"{prefix}_extra_genes.tsv")


def file_md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def read_file_meta(path):
    import h5py
    try:
        from anndata.io import read_elem
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem
    with h5py.File(path, "r") as f:
        var = read_elem(f["var"])
        obs = read_elem(f["obs"])
    return obs, var


def label_ids(obs):
    """{target label: its Ensembl id} from the last field of obs gene_transcript (controls / null
    arms excluded)."""
    lab = obs["perturbation"].astype(str)
    tgt = (lab != CONTROL) & ~lab.str.startswith(NULL_PREFIX)
    t = pd.DataFrame({"label": lab[tgt].to_numpy(),
                      "gid": obs.loc[tgt, "gene_transcript"].astype(str).str.extract(
                          r"_(ENSG\d+)$")[0].to_numpy()}
                     ).drop_duplicates()
    if t["gid"].isna().any():
        raise SystemExit(f"gene_transcript without a trailing Ensembl id for "
                         f"{t.loc[t['gid'].isna(), 'label'].tolist()[:5]}")
    if t["label"].duplicated().any():
        raise SystemExit(f"labels with several Ensembl ids: "
                         f"{t.loc[t['label'].duplicated(keep=False)].values.tolist()[:5]}")
    return dict(zip(t["label"], t["gid"]))


def id_to_name(var, path):
    if "gene_ids" not in var or var["gene_ids"].astype(str).duplicated().any():
        raise SystemExit(f"{path}: var gene_ids missing or not unique")
    return dict(zip(var["gene_ids"].astype(str), var.index.astype(str)))


def check_no_alias(obs, var, path):
    """Every target whose OWN Ensembl id is a var gene must be that var gene under its own label:
    otherwise its knockdown would sit in a column the redraw does not touch (an --alias would be
    needed)."""
    ids = label_ids(obs)
    id2name = id_to_name(var, path)
    bad = [(l, g, id2name[g]) for l, g in ids.items() if g in id2name and id2name[g] != l]
    if bad:
        raise SystemExit(f"targets measured under another var name (an alias is needed, refusing): "
                         f"{bad[:10]}")
    return len(ids), sum(g in id2name for g in ids.values())


def resolve_neighbours(obs, var, path, nb_path, flag_col):
    """04's per-target table -> 'neighbour' rows for this file (rows flagged in `flag_col`). Returns
    (rows, dropped)."""
    nb = pd.read_csv(nb_path, sep="\t", dtype=str, keep_default_na=False)
    adj_col = FLAG_COLUMNS[flag_col]
    need = ["perturbation", "neighbour_gene_id", flag_col, "tss_dist_bp", "z", adj_col, "status"]
    miss = [c for c in need if c not in nb.columns]
    if miss:
        raise SystemExit(f"{nb_path}: no column(s) {miss}")
    if nb["perturbation"].duplicated().any():
        raise SystemExit(f"{nb_path}: duplicate perturbation rows")
    if not set(nb[flag_col]) <= {"True", "False"}:
        raise SystemExit(f"{nb_path}: {flag_col} must be True/False, got "
                         f"{sorted(set(nb[flag_col]))}")
    fl = nb[nb[flag_col] == "True"]
    if (fl["status"] != "tested").any():
        raise SystemExit(f"{nb_path}: flagged rows whose status is not 'tested'")
    bad = fl[(fl["perturbation"] == CONTROL) | fl["perturbation"].str.startswith(NULL_PREFIX)]
    if len(bad):
        raise SystemExit(f"{nb_path}: control / null-arm labels flagged: "
                         f"{bad['perturbation'].tolist()}")
    id2name = id_to_name(var, path)
    labels = set(obs["perturbation"].astype(str))
    keep, drop = [], []
    for r in fl.itertuples(index=False):
        gene = id2name.get(r.neighbour_gene_id)
        if r.perturbation not in labels:
            drop.append((r.perturbation, r.neighbour_gene_id, gene
                         or "", "neighbour", "label not in this file"))
        elif gene is None:
            drop.append((r.perturbation, r.neighbour_gene_id, "", "neighbour", "neighbour not a "
                                                                               "var gene of this "
                                                                               "file"))
        elif gene == r.perturbation:
            drop.append((r.perturbation, r.neighbour_gene_id, gene, "neighbour", "neighbour is the "
                                                                                 "label's own "
                                                                                 "target"))
        else:
            keep.append((r.perturbation, gene, r.neighbour_gene_id, "neighbour", r.tss_dist_bp, r.z,
                         getattr(r, adj_col), flag_col))
    return keep, drop


def resolve_aliases(obs, var, path, al_path, flag_col):
    """The pre-registered self-alias list -> 'own_target_alias' rows for this file. Returns (rows,
    dropped)."""
    al = pd.read_csv(al_path, sep="\t", dtype=str, keep_default_na=False)
    if list(al.columns) != ALIAS_COLS:
        raise SystemExit(f"{al_path}: columns {list(al.columns)} != {ALIAS_COLS}")
    if al.duplicated(["perturbation", "alias_gene_id"]).any() or (al == "").any().any():
        raise SystemExit(f"{al_path}: duplicate or empty rows")
    id2name = id_to_name(var, path)
    ids = label_ids(obs)
    keep, drop = [], []
    for r in al.itertuples(index=False):
        if r.perturbation not in ids:
            drop.append((r.perturbation, r.alias_gene_id, "", "own_target_alias", "label not in "
                                                                                  "this file"))
            continue
        if ids[r.perturbation] != r.target_gene_id:
            raise SystemExit(f"{al_path}: {r.perturbation}: target_gene_id {r.target_gene_id} != "
                             f"the label's Ensembl id "
                             f"{ids[r.perturbation]} in {Path(path).name}: refusing")
        gene = id2name.get(r.alias_gene_id)
        if gene != r.expected_var_name:
            raise SystemExit(f"{al_path}: {r.perturbation}: {r.alias_gene_id} resolves to var name "
                             f"{gene!r} in "
                             f"{Path(path).name}, pre-registered {r.expected_var_name!r}: refusing")
        if gene == r.perturbation:
            raise SystemExit(f"{al_path}: {r.perturbation}: the alias is the label's own column "
                             f"(not an alias)")
        keep.append((r.perturbation, gene, r.alias_gene_id, "own_target_alias", "", "", "",
                     flag_col))
    return keep, drop


def write_extra(res, path):
    """Write the resolved TSV (+ <path>.md5); an existing file must be byte-identical."""
    text = res.to_csv(sep="\t", index=False)
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"{path} exists with different content: refusing to overwrite (delete "
                             f"it if stale)")
        print(f"reusing the identical {path.name}", flush=True)
    else:
        path.write_text(text)
    h = file_md5(path)
    m = path.with_name(path.name + ".md5")
    line = f"{h}  {path.name}\n"
    if m.exists() and m.read_text() != line:
        raise SystemExit(f"{m} exists and does not match {path.name}: refusing")
    m.write_text(line)
    return h


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", dest="frozen", required=True,
                    help="the model input before the redraw (with --resolve-only: the label "
                         "input)")
    ap.add_argument("--neighbours", default=None,
                    help="<stem>_neighbours.tsv from 04_neighbour_genes.py de: impute each flagged "
                         "label's neighbour too")
    ap.add_argument("--flag-column", choices=sorted(FLAG_COLUMNS), default="flagged",
                    help="which BH family's flag to use: flagged (primary: BH across the tested "
                         "nearest neighbours) or flagged_per_target (per-target BH over all "
                         "measured genes); default flagged")
    ap.add_argument("--self-aliases", default=None,
                    help="<stem>_self_aliases.tsv from 04_neighbour_genes.py self-aliases "
                         "(pre-registered): impute the "
                         "other Ensembl models of each target's symbol too")
    ap.add_argument("--expect-self-aliases-md5", default=None,
                    help="refuse unless --self-aliases has this md5")
    ap.add_argument("--extra-out", default=None,
                    help="path of the resolved TSV (default <sidecar prefix>_extra_genes.tsv "
                         "next to --input)")
    ap.add_argument("--out-name", default=OUT_NAME, help="file name of the model input")
    ap.add_argument("--sidecar-prefix", default=SIDECAR_PREFIX,
                    help="stem of the redraw's sidecar tables")
    ap.add_argument("--resolve-only", action="store_true",
                    help="write the resolved TSV and exit (nothing imputed)")
    ap.add_argument("--script", default=DEFAULT_SCRIPT)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--mem-budget-gb", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    lists = a.neighbours or a.self_aliases
    if (a.resolve_only or a.extra_out) and not lists:
        raise SystemExit("--resolve-only / --extra-out need --neighbours and/or --self-aliases")
    if a.expect_self_aliases_md5:
        if not a.self_aliases:
            raise SystemExit("--expect-self-aliases-md5 needs --self-aliases")
        got = file_md5(a.self_aliases)
        if got != a.expect_self_aliases_md5:
            raise SystemExit(f"{a.self_aliases}: md5 {got} != --expect-self-aliases-md5 "
                             f"{a.expect_self_aliases_md5} "
                             "(not the pre-registered self-alias list): refusing")
    print(f"flag column: {a.flag_column} (adjusted p column {FLAG_COLUMNS[a.flag_column]})",
          flush=True)
    obs, var = read_file_meta(a.frozen)
    n_t, n_meas = check_no_alias(obs, var, a.frozen)
    print(f"{Path(a.frozen).name}: {n_t:,} target labels, {n_meas:,} measured under their own "
          f"label; no --alias "
          "needed", flush=True)
    extra = None
    if lists:
        keep, drop = [], []
        if a.neighbours:
            k_, d_ = resolve_neighbours(obs, var, a.frozen, a.neighbours, a.flag_column)
            keep += k_
            drop += d_
            print(f"neighbours {a.neighbours} (md5 {file_md5(a.neighbours)}), flag column "
                  f"{a.flag_column}: {len(k_)} "
                  "rows resolved", flush=True)
        if a.self_aliases:
            k_, d_ = resolve_aliases(obs, var, a.frozen, a.self_aliases, a.flag_column)
            keep += k_
            drop += d_
            print(f"self-aliases {a.self_aliases} (md5 {file_md5(a.self_aliases)}): {len(k_)} rows "
                  f"resolved", flush=True)
        res = pd.DataFrame(keep, columns=EXTRA_COLS).sort_values(["perturbation", "gene"],
                                                                 kind="stable"
                                                                ).reset_index(drop=True)
        dup = res.duplicated(["perturbation", "gene"], keep=False)
        if dup.any():
            raise SystemExit(f"a (label, gene) is listed twice: "
                             f"{res.loc[dup].values.tolist()[:10]}")
        out = Path(a.extra_out) if a.extra_out else extra_path(a.frozen, a.sidecar_prefix)
        h = write_extra(res, out)
        print(f"extra genes against {Path(a.frozen).name}: {len(res)} rows "
              f"({res['source'].value_counts().to_dict()}), "
              f"{res['gene'].nunique()} genes -> {out} md5 {h}; not used {len(drop)}", flush=True)
        if drop:
            print(pd.DataFrame(drop,
                               columns=["perturbation", "gene_id", "var_name", "source", "reason"]
                               ).to_string(index=False), flush=True)
        if a.resolve_only:
            return 0
        if len(res):
            extra = out
        else:
            print("NOTE: no extra gene resolves in this file -> own-target redraw only "
                  "(no --extra-genes-tsv)", flush=True)
    script = Path(a.script)
    if not script.is_file():
        raise SystemExit(f"impute script not found: {script}")
    args = k562_args(a.frozen, a.seed, extra, a.flag_column, a.out_name, a.sidecar_prefix)
    if a.preflight:
        args.append("--preflight")
    if a.mem_budget_gb:
        args += ["--mem-budget-gb", str(a.mem_budget_gb)]
    print(f"impute script {script}", flush=True)
    print(f"wrapper {Path(__file__).resolve()}", flush=True)
    print("argv: " + " ".join(repr(x) if (x == "" or " " in x) else x for x in args), flush=True)
    return subprocess.run([sys.executable, str(script), *args]).returncode


if __name__ == "__main__":
    sys.exit(main())
