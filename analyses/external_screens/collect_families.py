"""One E-test table per screen: its testing families' combined tables stacked, BH re-checked.

Reads, for every family of ext_prep_tasks.tsv (plan_families.py), the folder
<root>/<screen>/<pidx>/combined/ that baselines/etest/sufficient_stat_combine.py wrote
(etest_all_arms.tsv and summary.json). Checks each table against its summary (results sha256,
perturbations, controls, cells) and that its q_bh is Benjamini-Hochberg over the family's p-values,
then stacks the families with their names. The combined tables' column `null_arm` is written as
`nontargeting` (non-targeting elements tested as perturbations).

Outputs, per screen (refuses to overwrite):
  <root>/<screen>/etest_target_kept_by_arm.tsv  one row per (family, perturbation): partition, pidx,
                                                perturbation, nontargeting, edist, pvalue,
                                                exceedances, ..., n, n_control, q_bh, call_bh,
                                                q_holm, call_holm, q_holm_sidak, call_holm_sidak
  <root>/<screen>/summary.json                  calls per screen and per family

Example:
    python -m analyses.external_screens.collect_families --root etest \\
        --tasks etest/plan/ext_prep_tasks.tsv
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument('--root', required=True, help='folder of the <screen>/<pidx>/combined/ outputs')
    ap.add_argument('--tasks', required=True, help='ext_prep_tasks.tsv of plan_families.py')
    a = ap.parse_args(argv)
    root = Path(a.root)
    tasks = pd.read_csv(a.tasks, sep='\t', keep_default_na=False, na_values=[''],
                        dtype={'partition': str})
    for name, rows in tasks.groupby('name', sort=False):
        frames, fam = [], {}
        for r in rows.itertuples():
            comb = root / name / r.pidx / 'combined'
            s = json.loads((comb / 'summary.json').read_text())
            d = pd.read_csv(comb / 'etest_all_arms.tsv', sep='\t', keep_default_na=False,
                            na_values=[''])
            assert sha(comb / 'etest_all_arms.tsv') == s['results_sha256']
            assert len(d) == r.n_arms and s['n_control'] == r.n_control and \
                s['n_cells'] == r.n_cells, (name, r.pidx)
            q = multipletests(d.pvalue.to_numpy(), method='fdr_bh')[1]
            assert np.allclose(q, d.q_bh.to_numpy(), rtol=0, atol=1e-15)
            d.insert(0, 'partition', r.partition)
            d.insert(1, 'pidx', r.pidx)
            frames.append(d)
            fam[r.partition] = dict(arms=int(len(d)), cells=int(r.n_cells),
                                    controls=int(r.n_control), calls_bh=int(d.call_bh.sum()),
                                    calls_holm=int(d.call_holm.sum()),
                                    at_floor=int((d.exceedances <= 1).sum()),
                                    genes=int(s['n_genes']), pca_sha256=s['pca_sha256'],
                                    input_sha256=s['input_sha256'])
        d = pd.concat(frames, ignore_index=True).rename(columns={'null_arm': 'nontargeting'})
        out = root / name / 'etest_target_kept_by_arm.tsv'
        assert not out.exists() and not (root / name / 'summary.json').exists(), out
        d.to_csv(out, sep='\t', index=False)
        summary = dict(name=name, arms=int(len(d)), families=len(fam),
                       calls_bh=int(d.call_bh.sum()), calls_holm=int(d.call_holm.sum()),
                       runs=100000,
                       family='BH within each native family (partition), over every tested arm',
                       per_family=fam, table=str(out), table_sha256=sha(out),
                       finished=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
        (root / name / 'summary.json').write_text(json.dumps(summary, indent=2))
        print(f"{name:13s} arms {len(d):4d} families {len(fam):2d} "
              f"BH calls {summary['calls_bh']:4d} Holm {summary['calls_holm']:4d}", flush=True)


if __name__ == '__main__':
    main()
