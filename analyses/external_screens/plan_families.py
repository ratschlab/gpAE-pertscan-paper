"""Plan the E-test of the eight further screens: one testing family per partition of pertscan's run.

The E-test of Supplementary Table 3 tests each screen per testing family (cell type, condition,
donor, GEM group or library), the partitions that the screen's pertscan run tested. Each family
gets its own PCA of its own cells, and BH runs within the family.

For every screen and family this checks, from the analysis object's obs only, that
  - the cells the E-test's prepare step keeps (baselines/etest/exact_pca.py: obs 'cell_type' equal
    to the family, perturbation labels neither invalid nor combinations, perturbations with at least
    40 cells, every control) are the cells pertscan kept in that family (pertscan's own cohort
    filter, with the run's settings);
  - the family's perturbations are those of the screen's pertscan table in that family.
It then writes the task lists of the E-test steps.

Input: --screens, a TSV with one row per screen and the columns name (datlinger, jost, norman,
papalexi, schmidt, shifrut, tian_CRISPRi, tian_CRISPRa), h5ad (the analysis object: obs
'cell_type' and 'perturbation', controls 'control'), run_report (report.json of the screen's
pertscan run: 'settings' and 'input_sha256') and arms_table (the study's pertscan table,
<study>_all_arms_shi_recipe.tsv: input, partition, perturbation).
Outputs (--out, a new folder): ext_inputs.tsv (one row per screen), ext_prep_tasks.tsv (one row
per family) and ext_test_tasks.tsv (one row per test chunk of at most --arms-per-chunk
perturbations).

Example:
    python -m analyses.external_screens.plan_families --screens screens.tsv --out etest/plan
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from pertscan.io import _compute_keep_mask

# perturbation labels the E-test's prepare step drops (as baselines/etest/exact_pca.py)
INVALID_ETEST = {'', 'nan', 'NaN', 'None', 'unassigned', 'Unassigned', 'multiple', 'Multiple',
                 'NA'}


def etest_cohort(obs, partition, min_cells=40):
    """The cells the E-test's prepare step keeps in one family."""
    ps = obs.perturbation.astype(str)
    keep = (obs.cell_type.astype(str) == partition) & ~ps.isin(INVALID_ETEST) & \
        ~ps.str.contains(r'\+', na=False)
    counts = ps[keep].value_counts()
    keep = keep & ps.isin(set(counts[counts >= min_cells].index) | {'control'})
    return keep.to_numpy()


def plan_screen(name, obs, settings, arms_table, arms_per_chunk):
    """Check one screen's families; return its family rows, its test chunks and the number of
    perturbations in its pertscan table."""
    s = settings
    assert s['partition_column'] == 'cell_type' and s['perturbation_column'] == 'perturbation', \
        name
    assert s['control_condition'] == 'control', name
    cts = [str(c) for c in s['cell_types']]
    tab = arms_table[arms_table.input.astype(str) == name]
    keep_ps = _compute_keep_mask(obs, 'cell_type', 'perturbation', 'control', cts, None,
                                 s['min_cells_per_perturbation'], s['min_cells_per_pert_per_ct'])
    ct = obs.cell_type.astype(str).to_numpy()
    lab = obs.perturbation.astype(str).to_numpy()
    prep, test = [], []
    for pidx, p in enumerate(sorted(cts)):
        k_et = etest_cohort(obs, p)
        k_ps = keep_ps & (ct == p)
        assert np.array_equal(k_et, k_ps), \
            f'{name} {p}: E-test cohort != pertscan cohort ({k_et.sum()} vs {k_ps.sum()})'
        arms = sorted(set(lab[k_et]) - {'control'})
        tarms = sorted(tab.loc[tab.partition.astype(str) == p, 'perturbation'].astype(str))
        assert arms == tarms, f'{name} {p}: perturbations differ ({len(arms)}, {len(tarms)})'
        n_ctrl = int(((lab == 'control') & k_et).sum())
        nchunks = max(1, math.ceil(len(arms) / arms_per_chunk))
        prep.append(dict(pidx=f'p{pidx:02d}', partition=p, n_cells=int(k_et.sum()),
                         n_arms=len(arms), n_control=n_ctrl, nchunks=nchunks))
        for c in range(nchunks):
            test.append(dict(name=name, pidx=f'p{pidx:02d}', chunk=c, nchunks=nchunks))
    return prep, test, len(tab)


def main(argv=None):
    import anndata as ad
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('--screens', required=True, help='TSV: name, h5ad, run_report, arms_table')
    ap.add_argument('--out', required=True, help='new folder for the task lists')
    ap.add_argument('--arms-per-chunk', type=int, default=40)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    screens = pd.read_csv(a.screens, sep='\t', dtype=str)
    inputs, prep, test = [], [], []
    for r in screens.itertuples(index=False):
        report = json.loads(Path(r.run_report).read_text())
        tab = pd.read_csv(r.arms_table, sep='\t', keep_default_na=False, na_values=[''],
                          dtype={'partition': str})
        d = ad.read_h5ad(r.h5ad, backed='r')
        obs = d.obs.copy()
        n_file, n_genes = d.shape
        hv = 'highly_variable' in d.var.columns
        d.file.close()
        p_rows, t_rows, n_table = plan_screen(r.name, obs, report['settings'], tab,
                                              a.arms_per_chunk)
        sha = report['input_sha256']
        inputs.append(dict(name=r.name, h5ad=r.h5ad, sha256=sha, n_cells_file=n_file,
                           n_genes=n_genes, highly_variable_present=hv, n_partitions=len(p_rows),
                           n_arms_table=n_table))
        for p in p_rows:
            prep.append(dict(name=r.name, pidx=p['pidx'], partition=p['partition'], h5ad=r.h5ad,
                             sha256=sha, n_cells=p['n_cells'], n_arms=p['n_arms'],
                             n_control=p['n_control'], nchunks=p['nchunks']))
            print(f"{r.name:13s} {p['pidx']} {p['partition']:16s} cells {p['n_cells']:6d} "
                  f"arms {p['n_arms']:4d} controls {p['n_control']:5d} chunks {p['nchunks']}",
                  flush=True)
        test += t_rows
    pd.DataFrame(inputs).to_csv(out / 'ext_inputs.tsv', sep='\t', index=False)
    pd.DataFrame(prep).to_csv(out / 'ext_prep_tasks.tsv', sep='\t', index=False)
    pd.DataFrame(test).to_csv(out / 'ext_test_tasks.tsv', sep='\t', index=False)
    print(f'{len(inputs)} screens, {len(prep)} families, {len(test)} test chunks, '
          f'{sum(r["n_arms"] for r in prep)} perturbations')


if __name__ == '__main__':
    main()
