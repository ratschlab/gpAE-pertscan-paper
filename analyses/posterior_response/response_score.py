"""Per-cell features of one dataset, including the cross-fitted perturbation score.

The cross-fitted perturbation score of Extended Data Fig. 3b, 3c and Supplementary Fig. 2 (Methods):
per (cell type, perturbation) pair, the guide-labelled cells and the cell type's controls are each
split in two halves. On one half, an unweighted Welch t of every gene picks the top 50 (and 200)
genes, and the signature is the unit vector of the mean difference on them; the other half is
projected onto it, centred on the training controls' means and standardised by its held-out
controls. The halves then swap roles, so no cell is scored with genes chosen on its own expression.
The split seeds derive from the md5 of the cell type and perturbation (`stable_seed`). The score
uses the expression the models trained on, which for Shi, Frangieh and Replogle essential has the
own target redrawn, so the score cannot see the knockdown of the own target.

Inputs: --run-nb and --run-crps (latents of the seed-42 gpAE-NB and gpAE-CRPS runs: cell order and
stored pseudo-posteriors), --config (the gpAE-NB run's resolved config), --data (the expression
object the runs trained on; Santinha: santinha_label_input.h5ad) and, for Shi, Frangieh and
Replogle essential, --redraw-cells (the per-cell table of data_prep/common/impute_target_genes.py).
Outputs, in the new folder --out, in the cell order of the gpAE run: cells.csv.gz (per-cell
covariates, stored pseudo-posteriors and own-target count; cell-cycle and programme scores for the
cell lines), pairs.csv (offsets into the arrays), arrays.npz (cross-fitted perturbation scores z50 /
z200 of each pair's cells and held-out controls, signature genes), programmes.json and
provenance.json.

Example:
  python -m analyses.posterior_response.response_score --dataset frangieh \\
      --run-nb <runs>/frangieh_nb/encoded_cells_<name>__all_iter1.h5ad \\
      --run-crps <runs>/frangieh_crps/encoded_cells_<name>__all_iter1.h5ad \\
      --config <runs>/frangieh_nb/config.yaml --data <data>/frangieh_model_input.h5ad \\
      --redraw-cells <data>/frangieh_model_input_cells.tsv.gz --out response_score/frangieh
"""
import argparse
import hashlib
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

DATASETS = ("santinha", "shi", "frangieh", "replogle_essential")
BATCH_COLUMN = {"shi": "sample_label", "santinha": "lane", "replogle_essential": "gem_group",
                "frangieh": None}
TOPS = (50, 200)
T0 = time.time()

# Tirosh et al. 2016 cell-cycle lists, plus the current HGNC symbols of three renamed members
# (MLF1IP -> CENPU, FAM64A -> PIMREG, HN1 -> JPT1)
S_GENES = ["MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7",
           "DTL",
           "PRIM1", "UHRF1", "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP",
           "CCNE2",
           "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN",
           "DSCC1",
           "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8", "MLF1IP",
           "CENPU"]
G2M_GENES = ["HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2",
             "CKS1B",
             "MKI67", "TMPO", "CENPF", "TACC3", "FAM64A", "PIMREG", "SMC4", "CCNB2", "CKAP2L",
             "CKAP2", "AURKB",
             "BUB1", "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "HN1",
             "JPT1", "CDC20",
             "TTK", "CDC25C", "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2",
             "KIF23",
             "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3",
             "GAS2L3",
             "CBX5", "CENPA"]
# a short canonical interferon-gamma response core (JAK-STAT1/IRF1 axis, class I/II antigen
# presentation); scored on the genes present
IFNG_CANON = ["STAT1", "IRF1", "GBP1", "GBP2", "GBP4", "GBP5", "CXCL9", "CXCL10", "CXCL11", "IDO1",
              "CIITA",
              "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1", "CD74", "PSMB8", "PSMB9", "PSMB10",
              "TAP1",
              "TAP2", "B2M", "HLA-A", "HLA-B", "HLA-C", "HLA-E", "SOCS1", "WARS", "WARS1", "IFI30",
              "ISG15",
              "CD274", "UBE2L6", "PARP14", "BATF2", "NLRC5", "IFITM1"]


def log(msg):
    print(f"[perturbation score {time.time() - T0:7.0f}s] {msg}", flush=True)


def md5(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_seed(*parts, base=20261030):
    return int(base + int(hashlib.md5("||".join(map(str, parts)).encode()).hexdigest()[:8],
                          16) % 100003)


def decode(arr):
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in arr])


def read_h5_index(grp):
    key = grp.attrs.get("_index", "_index")
    return decode(grp[key][:])


def read_obs_column(grp, key):
    g = grp[key]
    if isinstance(g, h5py.Group):  # categorical
        cats = decode(g["categories"][:])
        codes = g["codes"][:]
        out = np.where(codes >= 0, cats[np.clip(codes, 0, None)], "nan")
        return out
    v = g[:]
    return decode(v) if v.dtype.kind in "OSU" else v


def read_csr_rows(grp, rows, n_cols, block, dtype=np.float32, max_gap=64):
    """rows: increasing file-row indices. Returns CSR (len(rows) x n_cols) with int32 indices.
    Rows are read in windows of nearby rows (gap <= max_gap), so scattered rows never pull the
    whole matrix."""
    rows = np.asarray(rows, np.int64)
    assert np.all(np.diff(rows) > 0)
    indptr = grp["indptr"][:].astype(np.int64)
    parts = []
    runs = np.split(rows, np.where(np.diff(rows) > max_gap)[0] + 1)
    for run in runs:
        for b0 in range(0, len(run), block):
            rb = run[b0:b0 + block]
            r0, r1 = int(rb[0]), int(rb[-1]) + 1
            lo, hi = indptr[r0], indptr[r1]
            d = grp["data"][lo:hi].astype(dtype, copy=False)
            ix = grp["indices"][lo:hi].astype(np.int32, copy=False)
            M = sp.csr_matrix((d, ix, indptr[r0:r1 + 1] - lo), shape=(r1 - r0, n_cols))
            parts.append(M[rb - r0])
            del d, ix, M
    return sp.vstack(parts, format="csr")


def cross_fitted_scores(get_rows, ct_vals, pert_vals, ct_cats, pert_nc, ctrl, extra=None):
    """The cross-fitted perturbation score of every pair. get_rows(idx) returns the dense float32
    expression rows of the run cells idx. extra(c, p, cidx) may add per-pair entries (own-target
    counts). Returns pairs, z_pos, z_ctl, pos_idx_all, top50, ctrl_idx_by_ct."""
    pairs, z_pos = [], {k: [] for k in TOPS}
    z_ctl = {k: [] for k in TOPS}
    pos_idx_all, top50 = [], []
    ctrl_idx_by_ct = {}
    off_p = off_c = 0
    for c in ct_cats:
        cidx = np.where((ct_vals == c) & (pert_vals == ctrl))[0]
        ctrl_idx_by_ct[c] = cidx.tolist()
        if cidx.size == 0:
            continue
        Xc = get_rows(cidx)
        rs = np.random.RandomState(stable_seed("ctrl", c))
        cf = np.zeros(cidx.size, int)
        cf[rs.permutation(cidx.size)[cidx.size // 2:]] = 1
        cstat = {}
        for k in (0, 1):
            Xk = Xc[cf == k]
            cstat[k] = (Xk.mean(0), Xk.var(0, ddof=1), Xk.shape[0])
        cmask_rows = {k: np.where(cf == k)[0] for k in (0, 1)}
        for p in pert_nc:
            pidx = np.where((ct_vals == c) & (pert_vals == p))[0]
            if pidx.size == 0:
                continue
            Xp = get_rows(pidx)
            rs = np.random.RandomState(stable_seed(c, p))
            pf = np.zeros(pidx.size, int)
            pf[rs.permutation(pidx.size)[pidx.size // 2:]] = 1
            zp = {K: np.empty(pidx.size, np.float32) for K in TOPS}
            zc = {K: np.empty(cidx.size, np.float32) for K in TOPS}
            tops = []
            for k in (0, 1):            # held-out half k, signature from half 1-k
                tr = Xp[pf != k]
                mp, vp, n_p = tr.mean(0), tr.var(0, ddof=1), tr.shape[0]
                mc, vc, n_c = cstat[1 - k]
                diff = mp - mc
                t = diff / np.sqrt(vp / n_p + vc / n_c + 1e-6)
                order_g = np.argsort(-np.abs(t))
                tops.append(order_g[:50])
                for K in TOPS:
                    g = order_g[:K]
                    w = diff[g] / max(np.linalg.norm(diff[g]), 1e-12)
                    sp_ = (Xp[pf == k][:, g] - mc[g]) @ w
                    sc_ = (Xc[cmask_rows[k]][:, g] - mc[g]) @ w
                    mu0, sd0 = sc_.mean(), sc_.std(ddof=1)
                    sd0 = sd0 if sd0 > 0 else 1.0
                    zp[K][pf == k] = (sp_ - mu0) / sd0
                    zc[K][cmask_rows[k]] = (sc_ - mu0) / sd0
            for K in TOPS:
                z_pos[K].append(zp[K])
                z_ctl[K].append(zc[K])
            pos_idx_all.append(pidx)
            top50.append(np.stack(tops).astype(np.int32))
            row = dict(ct=c, pert=p, n_pos=int(pidx.size), n_ctrl=int(cidx.size), off_pos=off_p,
                       off_ctrl=off_c)
            if extra is not None:
                row.update(extra(c, p, cidx))
            row.update(d50=float(zp[50].mean()), d200=float(zp[200].mean()),
                       var_ratio50=float(zp[50].var(ddof=1) / max(zc[50].var(ddof=1), 1e-12)))
            pairs.append(row)
            off_p += pidx.size
            off_c += cidx.size
        log(f"{c}: {sum(1 for q in pairs if q['ct'] == c)} pairs scored")
    return pairs, z_pos, z_ctl, pos_idx_all, top50, ctrl_idx_by_ct


def run(a):
    import yaml
    cfg = yaml.safe_load(open(a.config))
    ct_col = cfg["cell_type_column"]
    pert_col = cfg["data"]["perturbation_column"]
    ctrl = cfg["control_condition"]

    # -------------------------------------------------- run cells (order of the classifier)
    with h5py.File(a.run_nb, "r") as f:
        run_names = read_h5_index(f["obs"])
        ct_vals = read_obs_column(f["obs"], ct_col).astype(str)
        pert_vals = read_obs_column(f["obs"], pert_col).astype(str)
        post_nb = f["obs"]["posterior"][:].astype(np.float32)
        ct_cats = decode(f["obs"][ct_col]["categories"][:]).tolist()
        pert_cats = decode(f["obs"][pert_col]["categories"][:]).tolist()
    with h5py.File(a.run_crps, "r") as f:
        names_cr = read_h5_index(f["obs"])
        post_cr = f["obs"]["posterior"][:].astype(np.float32)
    assert np.array_equal(run_names, names_cr), "NB and CRPS runs list different cells / order"
    n = len(run_names)
    pert_nc = [p for p in pert_cats if p != ctrl]
    log(f"run cells {n}; {len(ct_cats)} cell types; {len(pert_nc)} perturbation categories")

    # ------------------------------------------------------------ data rows
    F = h5py.File(a.data, "r")
    data_names = read_h5_index(F["obs"])
    pos = pd.Series(np.arange(len(data_names)), index=data_names)
    assert pos.index.is_unique, "data obs names not unique"
    miss = ~np.isin(run_names, data_names)
    assert not miss.any(), f"{miss.sum()} run cells missing from the data file"
    rows = pos.loc[run_names].values.astype(np.int64)
    order = np.argsort(rows, kind="stable")
    assert np.array_equal(ct_vals, read_obs_column(F["obs"], ct_col).astype(str)[rows])
    assert np.array_equal(pert_vals, read_obs_column(F["obs"], pert_col).astype(str)[rows])
    var_key = F["var"].attrs.get("_index", "_index")
    genes = decode(F["var"][var_key][:])
    G = len(genes)
    log(f"data {a.data}: {len(data_names)} cells x {G} genes")

    Xs = read_csr_rows(F["X"], rows[order], G, a.block)
    inv = np.empty_like(order)
    inv[order] = np.arange(n)
    X = Xs[inv] if not np.array_equal(order, np.arange(n)) else Xs
    del Xs
    X.sort_indices()
    log(f"X read: nnz {X.nnz:,}")

    # ------------------------------------------------------------ per-cell covariates
    cells = pd.DataFrame({"obs_name": run_names, "ct": ct_vals, "pert": pert_vals,
                          "is_ctrl": pert_vals == ctrl, "post_nb": post_nb, "post_crps": post_cr})
    cells["ngenes"] = np.diff(X.indptr)
    obs_cols = list(F["obs"].keys())
    lib = None
    if "counts" in F["layers"] and a.dataset != "shi":
        cg = F["layers"]["counts"]
        enc = cg.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        # Santinha: column-major -> row sums by bincount over the row indices
        if enc == "csc_matrix":
            data = cg["data"][:]
            idx = cg["indices"][:]
            lib_all = np.bincount(idx, weights=data, minlength=len(data_names))
            lib = lib_all[rows]
            del data, idx
        else:
            indptr = cg["indptr"][:].astype(np.int64)
            lib_all = np.zeros(len(data_names))
            for r0 in range(0, len(data_names), 50000):
                r1 = min(r0 + 50000, len(data_names))
                d = cg["data"][indptr[r0]:indptr[r1]].astype(np.float64)
                seg = np.repeat(np.arange(r1 - r0), np.diff(indptr[r0:r1 + 1]))
                lib_all[r0:r1] = np.bincount(seg, weights=d, minlength=r1 - r0)
            lib = lib_all[rows]
        lib_src = "counts layer row sums"
    else:
        lib = read_obs_column(F["obs"], "num_rna_umi").astype(float)[rows]
        lib_src = "obs num_rna_umi"
    cells["lib"] = lib
    cells["loglib"] = np.log10(np.maximum(lib, 1))
    for c in ["pct_mt", "percent_mito", "mitopercent"]:
        if c in obs_cols:
            cells["pct_mt"] = read_obs_column(F["obs"], c).astype(float)[rows]
            break
    batch_col = BATCH_COLUMN[a.dataset]
    if batch_col and batch_col in obs_cols:
        cells["batch"] = read_obs_column(F["obs"], batch_col).astype(str)[rows]
    log(f"covariates: library from {lib_src}; batch column {batch_col}")

    # ------------------------------------------------------------ gene-set scores (cell lines)
    programmes = {}
    if a.dataset in ("replogle_essential", "frangieh"):
        import anndata as ad
        import scanpy as sc
        A = ad.AnnData(X=X, obs=pd.DataFrame(index=run_names), var=pd.DataFrame(index=genes))
        gs = set(genes)
        s_in, g_in = [g for g in S_GENES if g in gs], [g for g in G2M_GENES if g in gs]
        sc.tl.score_genes_cell_cycle(A, s_genes=s_in, g2m_genes=g_in, random_state=0)
        cells["S_score"] = A.obs["S_score"].values
        cells["G2M_score"] = A.obs["G2M_score"].values
        cells["phase"] = A.obs["phase"].astype(str).values
        programmes["cell_cycle"] = dict(S=s_in, G2M=g_in)
        log(f"cell cycle scored: S {len(s_in)} genes, G2M {len(g_in)} genes")
        if a.dataset == "frangieh":
            conds = {"untreated": None, "IFNg": None, "coculture": None}
            for cnd in conds:
                m = (ct_vals == cnd) & (pert_vals == ctrl)
                Xm = X[m]
                mu = np.asarray(Xm.mean(0)).ravel()
                var = np.asarray(Xm.multiply(Xm).mean(0)).ravel() - mu ** 2
                conds[cnd] = (mu, var * m.sum() / max(m.sum() - 1, 1), int(m.sum()))

            def up_genes(hi, lo, k=50, min_mean=0.1):
                (m1, v1, n1), (m0, v0, n0) = conds[hi], conds[lo]
                t = (m1 - m0) / np.sqrt(v1 / n1 + v0 / n0 + 1e-8)
                ok = (m1 - m0 > 0) & (np.maximum(m1, m0) >= min_mean)
                t = np.where(ok, t, -np.inf)
                top = np.argsort(-t)[:k]
                return [dict(gene=genes[i], t=float(t[i]), mean_hi=float(m1[i]),
                             mean_lo=float(m0[i]))
                        for i in top]

            emp = {"ifng_emp": up_genes("IFNg", "untreated"),
                   "cocult_emp": up_genes("coculture", "untreated"),
                   "cocult_spec_emp": up_genes("coculture", "IFNg")}
            canon_in = [g for g in IFNG_CANON if g in gs]
            for name, lst in list(emp.items()) + [("ifng_canon", [dict(gene=g) for g in canon_in])]:
                gl = [d["gene"] for d in lst]
                sc.tl.score_genes(A, gene_list=gl, score_name=f"prog_{name}", ctrl_size=50,
                                  n_bins=25,
                                  random_state=0, use_raw=False)
                cells[f"prog_{name}"] = A.obs[f"prog_{name}"].values
                programmes[name] = lst
            programmes["n_controls_per_condition"] = {k: v[2] for k, v in conds.items()}
            log("programmes scored: " + ", ".join(f"{k} {len(v)}" for k, v in programmes.items()
                                                  if isinstance(v, list)))
        del A

    # ------------------------------------------------------------ own-target counts
    tg_pos_count = np.full(n, np.nan)
    tg_pos_lib = np.full(n, np.nan)
    tg_src = None
    tg_target = {}
    if a.redraw_cells:
        tc = pd.read_csv(a.redraw_cells, sep="\t",
                         usecols=["obs_name", "perturbation", "target_gene", "orig_count",
                                  "L_cell"])
        tc = tc.drop_duplicates("obs_name").set_index("obs_name")
        hit = pd.Index(run_names).isin(tc.index)
        sub = tc.reindex(run_names[hit])
        tg_pos_count[hit] = sub["orig_count"].values
        tg_pos_lib[hit] = sub["L_cell"].values
        tg_src = (f"{os.path.basename(a.redraw_cells)} (orig_count, L_cell); {int(hit.sum())} of "
                  f"{int((~cells.is_ctrl).sum())} perturbed cells")
        tg_target = dict(zip(tc["perturbation"], tc["target_gene"]))
    log(f"own-target source: {tg_src}")

    # control (and, for Santinha, perturbed) own-target counts: counts layer of the same file
    gidx = {g: i for i, g in enumerate(genes)}
    ctrl_rows_run = np.where(cells.is_ctrl.values)[0]
    counts_ctrl = None
    if "counts" in F["layers"]:
        cg = F["layers"]["counts"]
        enc = cg.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        if enc == "csc_matrix":
            Cfull = sp.csc_matrix((cg["data"][:], cg["indices"][:], cg["indptr"][:]),
                                  shape=(len(data_names), G)).tocsr()
            Crun = Cfull[rows]
            del Cfull
            counts_ctrl = Crun[ctrl_rows_run]
            if not a.redraw_cells:   # Santinha (no redraw): the perturbed cells' own-target counts
                for p in pert_nc:
                    m = pert_vals == p
                    if p in gidx and m.any():
                        tg_pos_count[m] = Crun[np.where(m)[0]][:, gidx[p]].toarray().ravel()
                        tg_pos_lib[m] = cells.lib.values[m]
                tg_src = "counts layer (no own-target redraw)"
                tg_target = {p: p for p in pert_nc}
            del Crun
        else:
            crow = np.sort(rows[ctrl_rows_run])
            Cc = read_csr_rows(cg, crow, G, a.block, dtype=np.float32)
            back = pd.Series(np.arange(len(crow)), index=crow).loc[rows[ctrl_rows_run]].values
            counts_ctrl = Cc[back]
    F.close()
    cells["tg_count"] = tg_pos_count
    cells["tg_lib"] = tg_pos_lib

    # ------------------------------------------------------------ cross-fitted perturbation score
    tg_ctl_count, tg_ctl_lib = [], []

    def own_target(c, p, cidx):
        ctrl_pos_in_ctrlrows = pd.Series(np.arange(ctrl_rows_run.size),
                                         index=ctrl_rows_run).loc[cidx].values
        tgt = tg_target.get(p) if tg_src else None
        gi = gidx.get(tgt) if tgt is not None else None
        if counts_ctrl is not None and gi is not None:
            tg_ctl_count.append(np.asarray(counts_ctrl[ctrl_pos_in_ctrlrows][:,
                                                                             gi].todense()).ravel()
                                .astype(np.float32))
        else:
            tg_ctl_count.append(np.full(cidx.size, np.nan, np.float32))
        tg_ctl_lib.append(cells.lib.values[cidx].astype(np.float32))
        return dict(target=tgt, target_in_var=gi is not None)

    pairs, z_pos, z_ctl, pos_idx_all, top50, ctrl_idx_by_ct = cross_fitted_scores(
        lambda idx: X[idx].toarray(), ct_vals, pert_vals, ct_cats, pert_nc, ctrl, extra=own_target)

    pd.DataFrame(pairs).to_csv(os.path.join(a.out, "pairs.csv"), index=False)
    cells.to_csv(os.path.join(a.out, "cells.csv.gz"), index_label="idx", compression="gzip")
    np.savez_compressed(
        os.path.join(a.out, "arrays.npz"),
        pos_idx=np.concatenate(pos_idx_all).astype(np.int64),
        z50_pos=np.concatenate(z_pos[50]), z200_pos=np.concatenate(z_pos[200]),
        z50_ctrl=np.concatenate(z_ctl[50]), z200_ctrl=np.concatenate(z_ctl[200]),
        top50=np.stack(top50), genes=genes.astype(str),
        tg_ctrl_count=np.concatenate(tg_ctl_count), tg_ctrl_lib=np.concatenate(tg_ctl_lib),
        ctrl_idx_json=np.array(json.dumps(ctrl_idx_by_ct)),
    )
    with open(os.path.join(a.out, "programmes.json"), "w") as fh:
        json.dump(programmes, fh, indent=1)
    st = os.stat(a.data)
    prov = dict(dataset=a.dataset, run_nb=a.run_nb, run_nb_md5=md5(a.run_nb), run_crps=a.run_crps,
                run_crps_md5=md5(a.run_crps), config=a.config, config_md5=md5(a.config),
                data=a.data,
                data_md5=None if a.skip_md5 else md5(a.data), data_size=st.st_size,
                data_mtime=st.st_mtime,
                redraw_cells=a.redraw_cells,
                redraw_cells_md5=md5(a.redraw_cells) if a.redraw_cells else None,
                library=lib_src, own_target=tg_src, batch=batch_col, n_cells=n, n_pairs=len(pairs),
                tops=TOPS,
                wall_min=(time.time() - T0) / 60)
    with open(os.path.join(a.out, "provenance.json"), "w") as fh:
        json.dump(prov, fh, indent=1)
    log(f"done: {len(pairs)} pairs -> {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--run-nb", required=True, help="latent of the seed-42 gpAE-NB run (h5ad)")
    ap.add_argument("--run-crps", required=True, help="latent of the seed-42 gpAE-CRPS run (h5ad)")
    ap.add_argument("--config", required=True,
                    help="resolved config of the gpAE-NB run (column names)")
    ap.add_argument("--data", required=True, help="the expression object the runs trained on")
    ap.add_argument("--redraw-cells", default=None,
                    help="per-cell table of the own-target redraw (orig_count, L_cell per cell)")
    ap.add_argument("--out", required=True, help="new output folder")
    ap.add_argument("--block", type=int, default=20000)
    ap.add_argument("--skip-md5", action="store_true",
                    help="record size and mtime instead of the md5 of --data "
                         "(the 100 GB Shi object)")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; refusing to overwrite")
    os.makedirs(a.out)
    run(a)


if __name__ == "__main__":
    main()
