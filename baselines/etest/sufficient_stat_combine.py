"""Combine the test chunks of one prepared folder and correct over all arms of the partition.

Reads the prepared folder (sufficient_stat_etest.py prepare or exact_pca.py) and the chunk
folders part*/ that `sufficient_stat_etest.py test` wrote into --chunks, checks them, joins them
into one table in the prepared (sorted) arm order and applies the multiple-testing corrections.

Checks: every chunk is complete, present once, not a pilot and run with --runs permutations on the
prepared pca and obs files, with an intact results file (all by hash); chunk i holds the prepared
arms[i::chunks], and together the chunks hold every prepared arm. Per arm, p equals
max(1, exceedances) / runs, the random seed equals the first four bytes (little-endian) of
sha256('IVP6:57:' + arm), and the cell counts equal the prepared ones.

Corrections (statsmodels multipletests, over every tested arm of the partition, non-targeting
arms included): Benjamini-Hochberg (used in the paper), Holm and Holm-Sidak; a call is q < 0.05.
Arms whose label starts with --null-prefix are flagged as non-targeting elements tested as
perturbations (column null_arm).

Outputs in --out: etest_all_arms.tsv (one row per arm: perturbation, null_arm, edist, pvalue,
exceedances, ..., q_bh, call_bh, q_holm, call_holm, q_holm_sidak, call_holm_sidak) and
summary.json (call counts).

Example (Replogle genome-wide, 128 chunks):
    python baselines/etest/sufficient_stat_combine.py \\
        --prepared etest/replogle_genome_wide_50pc/prepared \\
        --chunks etest/replogle_genome_wide_50pc/test \\
        --out etest/replogle_genome_wide_50pc/combined --runs 100000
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
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def run(a):
    root = Path(a.prepared)
    prepared = json.loads((root / 'COMPLETE.json').read_text())
    assert sha(root / 'pca.npy') == prepared['pca_sha256'] and \
        sha(root / 'obs.tsv') == prepared['obs_sha256']
    chunks = sorted(Path(a.chunks).glob('part*/COMPLETE.json'))
    assert chunks, 'no completed chunks'
    records, seen, nchunks = [], set(), None
    for path in chunks:
        m = json.loads(path.read_text())
        assert not m['pilot'] and m['runs'] == a.runs, path
        assert m['pca_sha256'] == prepared['pca_sha256'] and \
            m['obs_sha256'] == prepared['obs_sha256'], path
        nchunks = m['chunks'] if nchunks is None else nchunks
        assert m['chunks'] == nchunks and m['chunk'] not in seen, path
        seen.add(m['chunk'])
        f = path.parent / 'results.tsv'
        assert sha(f) == m['results_sha256'], f
        d = pd.read_csv(f, sep='\t')
        assert d.perturbation.astype(str).tolist() == m['arms'] == \
            prepared['arms'][m['chunk']::nchunks], path
        records.append(d)
    assert seen == set(range(nchunks)), (sorted(seen), nchunks)
    d = pd.concat(records, ignore_index=True)
    d['perturbation'] = d.perturbation.astype(str)
    assert not d.perturbation.duplicated().any() and set(d.perturbation) == set(prepared['arms'])
    d = d.set_index('perturbation').loc[prepared['arms']].reset_index()  # prepared (sorted) order
    assert np.isfinite(d.select_dtypes('number')).all().all()
    assert (d.runs == a.runs).all() and d.exceedances.between(0, a.runs).all()
    assert np.allclose(d.pvalue, np.maximum(1, d.exceedances) / a.runs, rtol=0, atol=1e-14)
    assert np.allclose(d.pvalue_plus_one, (d.exceedances + 1) / (a.runs + 1), rtol=0, atol=1e-14)
    seeds = d.perturbation.map(
        lambda arm: int.from_bytes(hashlib.sha256(('IVP6:57:' + arm).encode()).digest()[:4],
                                   'little'))
    assert (d.rng_seed == seeds).all()
    assert np.array_equal(d.n.to_numpy(), d.perturbation.map(prepared['counts']).to_numpy())
    assert (d.n_control == prepared['counts']['control']).all()

    d.insert(1, 'null_arm', d.perturbation.str.startswith(a.null_prefix))
    for col, method in (('bh', 'fdr_bh'), ('holm', 'holm'), ('holm_sidak', 'holm-sidak')):
        d[f'q_{col}'] = multipletests(d.pvalue.to_numpy(), method=method)[1]
        d[f'call_{col}'] = d[f'q_{col}'] < 0.05
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    d.to_csv(out / 'etest_all_arms.tsv', sep='\t', index=False)

    def calls(col):
        c = d[f'call_{col}']
        return dict(all=int(c.sum()), gene_arms=int((c & ~d.null_arm).sum()),
                    null_arms=int((c & d.null_arm).sum()))

    summary = dict(
        n_arms=len(d), n_gene_arms=int((~d.null_arm).sum()), n_null_arms=int(d.null_arm.sum()),
        n_control=int(prepared['counts']['control']), n_cells=prepared['n_cells'],
        n_genes=prepared['n_genes'],
        runs=a.runs, chunks=nchunks, family='all arms of the partition, null arms included',
        calls_bh=calls('bh'), calls_holm=calls('holm'), calls_holm_sidak=calls('holm_sidak'),
        n_at_floor=int((d.exceedances <= 1).sum()),
        max_p_called_bh=float(d.loc[d.call_bh, 'pvalue'].max()),
        null_arms_called_bh=d.loc[d.call_bh & d.null_arm, 'perturbation'].tolist(),
        prepared=str(root), prepared_complete_sha256=sha(root / 'COMPLETE.json'),
        pca_sha256=prepared['pca_sha256'],
        obs_sha256=prepared['obs_sha256'], input=prepared['input'],
        input_sha256=prepared['input_sha256'],
        results_sha256=sha(out / 'etest_all_arms.tsv'),
        source=str(Path(__file__).resolve()),
        finished=time.strftime('%Y-%m-%d %H:%M:%S %Z'))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--prepared', required=True)
    p.add_argument('--chunks', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--runs', type=int, default=100000)
    p.add_argument('--null-prefix', default='NTCelem_')
    run(p.parse_args(argv))


if __name__ == '__main__':
    main()
