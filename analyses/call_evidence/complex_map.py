"""Protein-complex map of Shi's targets and the complex-partner measure of Fig. 2c.

Complexes come from fixed public releases (URLs in URLS; SOURCES.tsv records each file's md5):
Complex Portal release 2026-10-17 (complextab/10090.tsv and 9606.tsv, mouse and human, column
"Expanded participant list"; psi30/mouse.zip and human.zip, PSI-MI XML giving each protein's gene
name) and CORUM release 5.3 (2026-04-14; subunit gene names, organism).

Complex sets: "mouse + human" (Fig. 2c) holds the Complex Portal and CORUM complexes of both
species; mouse members are matched to Shi's targets by exact gene symbol, human members by symbol
ignoring case (ARID1A -> Arid1a), a name-based stand-in for orthology. "mouse" (sensitivity)
holds the mouse complexes only. Only members among Shi's targets count, and a complex needs at
least two of them.

Measure: a pair is (cell type, perturbation) among the pairs with at least 76 cells, true-negative
perturbations excluded. An anchor is a pair called by both tests. Among genes with at least one
complex partner tested in the same cell type, a gene has support if it shares a complex with a
different gene that is an anchor in that cell type. Groups come from the calls on all cells.
Permutation test (reported, not drawn): within each cell type, the pertscan-only label is shuffled
among pertscan-only and not-detected complex genes within strata of their number of partners (1, 2,
3-4, 5+); 20,000 permutations, one-sided, pooled over cell types; seed 20261106.

Outputs (--out-dir): complex_membership_scripted.tsv, complex_partner_pairs_scripted.tsv,
complex_partner_summary_scripted.tsv, SOURCES.tsv.

    python -m analyses.call_evidence.complex_map --downloads complexes_2026-11-06 \
        --master-shi master/master_shi.tsv --out-dir complex
"""
import argparse
import hashlib
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd

CT_SHORT = {"005 L4-5 IT CTX Glut": "L4-5 IT", "052 Pvalb Gaba": "Pvalb",
            "151 TH Prkcd Grin2c Glut": "TH"}
CP_REL, CORUM_REL = "2026-10-17", "5.3 (2026-04-14)"
CP_URL = "https://ftp.ebi.ac.uk/pub/databases/intact/complex/2026-10-17/"
URLS = {
    "complexportal_2026-10-17/10090.tsv": CP_URL + "complextab/10090.tsv",
    "complexportal_2026-10-17/9606.tsv": CP_URL + "complextab/9606.tsv",
    "complexportal_2026-10-17/mouse.zip": CP_URL + "psi30/mouse.zip",
    "complexportal_2026-10-17/human.zip": CP_URL + "psi30/human.zip",
    "corum_5.3/corum_allComplexes_5.3.txt": (
        "https://mips.helmholtz-muenchen.de/fastapi-corum/public/file/download_current_file"
        "?file_id=complete&file_format=txt"),
}
NPERM = 20000
NS = "{http://psi.hupo.org/mi/mif300}"


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def gene_names_from_psimi(zpath):
    """UniProt accession -> gene name, from the interactors of every complex XML in the zip"""
    out = {}
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if not name.endswith(".xml"):
                continue
            root = ET.fromstring(z.read(name))
            for it in root.iter(f"{NS}interactor"):
                ref = it.find(f"{NS}xref/{NS}primaryRef")
                if ref is None or ref.get("db") != "uniprotkb":
                    continue
                gn = [a.text for a in it.iter(f"{NS}alias") if a.get("type") == "gene name"
                      and a.text]
                if gn:
                    out[ref.get("id")] = gn[0]
    return out


def complex_portal(tsv, names, organism):
    t = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    rows, unmapped = [], set()
    for r in t.itertuples(index=False):
        ids = re.findall(r"([A-Z0-9_\-]+)\(\d+\)", r[18])            # "Expanded participant list"
        genes = set()
        for i in ids:
            if i.startswith(("CHEBI", "URS", "CPX", "EBI")):
                # small molecules, RNA, complexes
                continue
            base = i.split("-PRO_")[0]
            g = names.get(base) or names.get(base.split("-")[0])
            if g:
                genes.add(g)
            else:
                unmapped.add(i)
        rows.append(dict(source="Complex Portal " + CP_REL, complex_id=r[0], complex_name=r[1],
                         organism=organism,
                         members=sorted(genes)))
    return rows, unmapped


def corum(txt, organism):
    c = pd.read_csv(txt, sep="\t", dtype=str, keep_default_na=False)
    c = c[c.organism == organism]
    return [dict(source="CORUM " + CORUM_REL, complex_id=f"CORUM:{r.complex_id}",
                 complex_name=r.complex_name,
                 organism=organism.lower(), members=sorted({g.strip()
                                                            for g in r.subunits_gene_name.split(
                                                                    ";") if g.strip()}))
            for r in c.itertuples(index=False)]


def restrict(rows, targets, by_upper):
    up = {t.upper(): t for t in targets}
    out = []
    for r in rows:
        mem = sorted({(up.get(g.upper()) if by_upper else (g if g in targets else None))
                      for g in r["members"]} - {None})
        if len(mem) >= 2:
            out.append({**{k: v for k, v in r.items() if k != "members"},
                        "n_members_total": len(r["members"]),
                        "members_in_targets": ",".join(mem), "n_members_in_targets": len(mem)})
    return out


def analyse(cx, m, rng, label):
    P = {}
    for mem in cx.members_in_targets.str.split(","):
        for g in mem:
            P.setdefault(g, set()).update(x for x in mem if x != g)
    pairs, summ = [], []
    pooled_obs, pooled_null = 0, np.zeros(NPERM)
    for ct, g in m.groupby("ct"):
        g = g.set_index("arm")
        tested = set(g.index)
        anchors = set(g.index[g.grp == "both"])
        genes = [x for x in g.index if x in P and len(P[x] & tested) > 0]
        sub = g.loc[genes].copy()
        sub["n_partners"] = [len(P[x] & tested) for x in genes]
        sub["anchor_partners"] = [",".join(sorted((P[x] - {x}) & anchors)) for x in genes]
        sub["support"] = (sub.anchor_partners != "").astype(int)
        for x, r in sub.iterrows():
            pairs.append(dict(complex_set=label, cell_type=ct, gene=x, group=r.grp,
                              n_partners=r.n_partners,
                              anchor_partners=r.anchor_partners))
        pool = sub[sub.grp.isin(["PS_only", "neither"])].copy()
        pool["stratum"] = pd.cut(pool.n_partners, [0, 1, 2, 4, 1000], labels=False)
        obs = int(pool[pool.grp == "PS_only"].support.sum())
        null = np.zeros(NPERM)
        for _, q in pool.groupby("stratum"):
            k = int((q.grp == "PS_only").sum())
            if k:
                idx = np.argsort(rng.random((NPERM, len(q))), axis=1)[:, :k]
                null += q.support.to_numpy()[idx].sum(axis=1)
        pooled_obs += obs
        pooled_null += null
        row = dict(complex_set=label, cell_type=ct, p_perm=(1 + (null >= obs).sum()) / (NPERM + 1))
        for grp in ("both", "PS_only", "ET_only", "neither"):
            q = sub[sub.grp == grp]
            row[f"{grp}_n"], row[f"{grp}_with_partner"] = len(q), int(q.support.sum())
        summ.append(row)
    S = pd.DataFrame(summ)
    pooled = dict(complex_set=label, cell_type="all three (pooled)",
                  p_perm=(1 + (pooled_null >= pooled_obs).sum()) / (NPERM + 1))
    for c in [c for c in S.columns if c.endswith("_n") or c.endswith("_with_partner")]:
        pooled[c] = int(S[c].sum())
    S = pd.concat([S, pd.DataFrame([pooled])], ignore_index=True)
    for grp in ("both", "PS_only", "ET_only", "neither"):
        S[f"{grp}_share"] = S[f"{grp}_with_partner"] / S[f"{grp}_n"].replace(0, np.nan)
    return pd.DataFrame(pairs), S


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--downloads", required=True,
                    help="the downloaded releases (complexportal_2026-10-17/, corum_5.3/)")
    ap.add_argument("--master-shi", required=True, help="master table of Shi (pertscan_vs_etest)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    D, MAS, OUTD = os.path.abspath(a.downloads), a.master_shi, a.out_dir
    src = pd.DataFrame([dict(file=f, url=u, md5=md5(os.path.join(D, f)),
                             bytes=os.path.getsize(os.path.join(D, f)),
                             downloaded="2026-11-06") for f, u in URLS.items()])
    m = pd.read_csv(MAS, sep="\t", low_memory=False)
    m = m[m.retained_ge76.astype(bool) & ~m.nontargeting.astype(bool)].copy()
    ps, et = m.pertscan_call.astype(bool), m.etest_call_bh.astype(bool)
    m["grp"] = np.select([ps & et, ps & ~et, ~ps & et], ["both", "PS_only", "ET_only"], "neither")
    m["ct"] = m.partition_label.map(CT_SHORT)
    m["arm"] = m.arm.astype(str)
    targets = set(m.arm)

    mouse_names = gene_names_from_psimi(os.path.join(D, "complexportal_2026-10-17/mouse.zip"))
    human_names = gene_names_from_psimi(os.path.join(D, "complexportal_2026-10-17/human.zip"))
    cp_m, un_m = complex_portal(os.path.join(D, "complexportal_2026-10-17/10090.tsv"), mouse_names,
                                "mouse")
    cp_h, un_h = complex_portal(os.path.join(D, "complexportal_2026-10-17/9606.tsv"), human_names,
                                "human")
    co_m = corum(os.path.join(D, "corum_5.3/corum_allComplexes_5.3.txt"), "Mouse")
    co_h = corum(os.path.join(D, "corum_5.3/corum_allComplexes_5.3.txt"), "Human")
    print(
            f"[sources] Complex Portal mouse {len(cp_m)} (unmapped participants {len(un_m)}), "
            f"human {len(cp_h)} "
          f"(unmapped {len(un_h)}); CORUM mouse {len(co_m)}, human {len(co_h)}; Shi targets "
          f"{len(targets)}")

    sets = {"mouse": restrict(cp_m + co_m, targets, by_upper=False),
            "mouse + human": restrict(cp_m + co_m, targets, by_upper=False) + restrict(cp_h + co_h,
                    targets, by_upper=True)}
    rng = np.random.default_rng(20261106)
    mem, PAIRS, SUMM = [], [], []
    for label, rows in sets.items():
        cx = pd.DataFrame(rows)
        cx.insert(0, "complex_set", label)
        mem.append(cx)
        pr, sm = analyse(cx, m, rng, label)
        PAIRS.append(pr)
        SUMM.append(sm)
        genes = {g for s_ in cx.members_in_targets for g in s_.split(",")}
        print(
                f"[{label}] {len(cx)} complexes with >= 2 targets, {len(genes)} target genes in a "
                f"complex")
    os.makedirs(OUTD, exist_ok=True)
    pd.concat(mem).to_csv(os.path.join(OUTD, "complex_membership_scripted.tsv"), sep="\t",
                          index=False)
    pd.concat(PAIRS).to_csv(os.path.join(OUTD, "complex_partner_pairs_scripted.tsv"), sep="\t",
                            index=False)
    S = pd.concat(SUMM)
    S.to_csv(os.path.join(OUTD, "complex_partner_summary_scripted.tsv"), sep="\t", index=False,
             float_format="%.4g")
    src.to_csv(os.path.join(OUTD, "SOURCES.tsv"), sep="\t", index=False)
    cols = ["complex_set", "cell_type", "both_with_partner", "both_n", "PS_only_with_partner",
            "PS_only_n",
            "ET_only_n", "neither_with_partner", "neither_n", "p_perm"]
    print(S[cols].to_string(index=False))


if __name__ == "__main__":
    main()
