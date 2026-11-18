# Replogle essential element-level calibration gate: pre-registration

Replogle et al. 2022 (Cell), the essential-scale CRISPRi Perturb-seq screen in K562 cells. One
partition, `cell_type = "K562"`. `perturbation` is the target gene. One library element
(`gene_transcript` = `guide_id` = sgID_AB, a dual-sgRNA vector) per gene for 1,453 of the 1,570
eligible genes, two elements for 117.

Written on 3 October 2026, **before any pertscan output on Replogle essential existed**. At the
time, the data preparation had not yet built the label input with one perturbation per
non-targeting element, and no pertscan job on Replogle essential had been written or run. The gate
is computed by `calibration_gate.py`. Amendments were allowed only before the production pertscan
run completed, each dated and with its reason. There were none.

Terms. The non-targeting library elements were split at random into a control pool and a set of
elements tested as perturbations, one perturbation per element (`NTCelem_*`). This document and
the code call the latter **null arms**. G1–G3 are the binding criteria; R1–R7 (and R1b, R5b) are
reported diagnostics that do not change the verdict.

## 1. What was known when this was written

- **Guide-level structure in another screen.** In an earlier analysis of a genome-scale CRISPRi
  screen in primary T cells (not in the paper), arms of random non-targeting cells, drawn across
  about 150 guides, were called 1 of 24 times. Arms built from one or two non-targeting guides
  were called 41–45 of 48 and 23 of 24 times. Arms that average across many guides hide
  guide-level (clonal) structure. This is why Replogle essential got one null arm per element and
  this gate.
- **Earlier calibration of per-guide or per-site negative controls:**
  - Shi TH Prkcd Grin2c Glut safe-targeting arms: 1 of 94 called at q < 0.05.
  - Frangieh intergenic arms: 4 of 91.
  - Shi complete-null realised FDR: 0.056.
- **Replogle essential by gem_group:** `pertscan diagnose` on the authors' obs gives 5.6% of the
  perturbations concentrated at p < 0.05 (5% expected), median z +0.03.
- **The authors' pseudobulk** (`K562_essential_raw_bulk_01.h5ad`, obs only, read while writing
  this):

  | Elements | n | Energy test p < 0.05 | AD > 10 DEGs | AD ≥ 50 |
  |---|---|---|---|---|
  | Core non-targeting | 97 | 15 | 1 | 0 |
  | Targeting | 2,176 | 1,696 (BH < 0.05: 1,667) | 1,378 | 1,134 |

  The core non-targeting energy-test p-values are far from uniform: KS test p = 2.5e-8, median p
  0.24. The authors' energy test therefore sees element-level structure among the core
  non-targeting elements. Their gene-level Anderson–Darling (AD) test does not (1 of 97). Among
  the 46 null-arm elements this gate tests (the split below), the authors' energy test has
  p < 0.05 for 6 (13%). Every one of the deposit's 2,273 elements has a row in the authors' table.
- **Core-control selection:** the authors kept only the 97 core non-targeting elements, those
  averaging fewer than 30 AD DE genes against the other controls. The 12 other non-targeting
  elements are not in the deposit. The null arms therefore come from a pre-filtered population
  (see R7).

## 2. Question

Would a library element with no biological effect be called ED (`qval_l2_sam < 0.05`) by the
production pertscan run at no more than the nominal rate? And do the two elements of one gene
agree more than elements of different genes?

## 3. Units

- **Null arms:** `NTCelem_*` in the label input. Each arm is all cells of ONE core non-targeting
  element from the null-arm half of the seeded element split of the data preparation. The 1,000
  controls are drawn from the other half, so arm elements and control elements are disjoint
  (`check_inputs.py` checks this).
- **Tested arms:** those pertscan tests in the production run, i.e. with ≥ 40 cells. `n` is their
  number. The data preparation set its split (seed 1) before any result of this gate. It gives
  48 null-arm elements, **46 of them with ≥ 40 cells, so n = 46**, and 35 with ≥ 76 cells, which
  enter the benchmark pairs. `check_inputs.py` checks these exact numbers. With n = 46:
  - G1 fails at **k ≥ 9**;
  - G2 fails at **k+ ≥ 32**;
  - R7's worst case is (k+6)/52.
- **Production run:** unstratified, 1,000 replicates, controls in the shuffle, top-100, gene s0
  = s0 = 5th percentile, `--exclude-target-gene` plus the CRISPRi neighbour list of the data
  preparation. A call is `qval_l2_sam < 0.05`.

## 4. Criteria (binding)

### G1. Call rate

`k` is the number of tested null arms called. Nominal alpha is 0.05. Under calibration the
expected call rate of a null arm is at most 0.05 × R/m, with R calls among m tests. This holds
because pertscan's SAM FDR is V/R with no pi0. Since R ≤ m, that rate is at most 0.05.

**FAIL** if `P(Binomial(n, 0.10) ≥ k) < 0.05`, i.e. the count is significantly above twice
nominal at one-sided 5%. Critical `k` (fail at or above):

| n | 30–34 | 35–41 | 42–48 | 49–56 | 57–60 |
|---|---|---|---|---|---|
| fail if k ≥ | 7 | 8 | 9 | 10 | 11 |

At n = 46, the chance of a false FAIL is 0.04% at a true rate of 5%. The power is about 0.6 at a
true rate of 20%, about 0.97 at 30%, and 1.0 at rates like those of the T-cell screen above.

### G2. Direction (sign test)

`k+` is the number of tested null arms with `z_l2 > 0`. Under calibration `P(z > 0) ≤ 1/2`, for
two reasons:
- The permutation null of an L2 over a top-100 selection is right-skewed, so its median is below
  its mean.
- With controls in the shuffle, the permuted groups mix cells of targets with real effects, so
  null arms sit below the null.

**FAIL** if `P(Binomial(n, 0.5) ≥ k+) < 0.01`. At n = 46 that means k+ ≥ 32. G2 catches a
systematic upward shift of the null arms that has not yet crossed q < 0.05 at many arms. It also
catches a common mode of the shared 1,000-cell control.

### G3. Element replication

**Genes:** ≥ 76 cells and ≥ 2 elements, with the two largest elements both ≥ 40 cells. About 96 of
117 are expected.

**Concordance:** split-half concordance (`element_replication.py`). The 1,000 controls are split
into random halves H1/H2, three times (seed 20261003). For an element and a half, the top-100
genes are chosen by pertscan's own statistic (`_moderated_score`, gene s0 = 5th percentile, |d|),
with the gene's own target and listed neighbours blocked. The score is the Pearson r between
logFC(e vs H1) and logFC(f vs H2) on e's top-100 genes, averaged over both directions and the
three splits. This gives `R[A_i, B_j]`, where A is the larger and B the second element.

**Test statistic:** T = mean_i R[i, i] (matched pairs).

**Null:** T_pi = mean_i R[i, pi(i)] for 10,000 uniformly random derangements pi (seed 20261003).
The p-value is p = (1 + #{T_pi ≥ T}) / 10,001.

**FAIL** if p ≥ 0.01. **NOT EVALUABLE** if fewer than 20 genes qualify. In that case G3 neither
passes nor fails, and the verdict says so.

**Why every qualifying gene, not just the ED genes:** a gene-level ED call pools both elements,
so it preferentially selects element pairs whose offsets happen to align. Restricting to ED genes
would bias G3 towards PASS under pure element artefacts (a collider bias).

### Verdict

**PASS** if G1 and G2 pass, and G3 passes or is not evaluable. **FAIL** otherwise; the verdict
names the failing criteria. The script computes the verdict; it is not decided by hand.

### Why G2 and G3 were added to G1

- G1 alone, at n ≈ 46, tolerates up to 8 calls (17%).
- G2 adds sensitivity to a shift.
- G3 tests what non-targeting elements cannot: artefacts that only targeting elements carry, e.g.
  guide-specific off-target binding. It does this by requiring two independent elements of one
  gene to agree beyond unrelated genes.

Under calibration each extra test has size at most 1%. G2 or G3 could be dropped by amendment
before the production run completed; neither was.

## 5. Reported, not gating

None of these change the verdict.

- **R1. Null-arm z versus targets.** Quantiles of z; z against arm size (Spearman z vs log n;
  calls by size tercile). Also the SAM-implied expected null call rate 0.05 × R/m.
- **R2. gem_group-stratified run.** G1 and G2 recomputed on it, plus which target calls are kept,
  lost or gained, and the Spearman correlation of z.
- **R3. Empirical permutation p-values of the null arms** from the per-replicate table: fraction
  below 0.05 and a KS test against uniform. Descriptive only, because the shift described under
  G2 makes this conservative.
- **R4. Element-level pertscan run.** Every element of the 117 genes gets its own label;
  everything else is as in production. Reported:
  - per-element z and calls;
  - for each gene, whether both, one or neither element is ED;
  - Spearman rho(z_A, z_B) across genes;
  - the null arms' calls in the same run;
  - P(both called) for pairs of null arms.
- **R5. Concordance detail.** For matched pairs: median r, and the fraction above the 95th
  percentile of pairs of null arms. Also the mismatched median, and everything split by the
  authors' strength class.
- **R6. Authors' per-element tests** (bulk obs).
  - Element calls: AD > 10 (the authors' "> 10 DEGs"), AD ≥ 50 ("strong"), and energy BH < 0.05
    (BH over all 2,285 deposit elements).
  - Gene-level call: ANY element called (two-element genes are also reported as ALL).
  - How many targets the authors call, and the 2×2 against pertscan production ED over:
    1. the 1,570 benchmark targets;
    2. every target pertscan tested.
  - For the null arms: the authors' energy p for the same element against pertscan's z (Spearman).
- **R7. Worst case for the core-control selection.** G1 recomputed as if half of the 12 non-core
  non-targeting elements (6) had been null arms and all were called, i.e. with k+6 and n+6.
- **R1b and R5b** were added after writing, before any result, as reported-only diagnostics
  (below).

## 6. Expectations stated before results

- **If calibrated:** k is about 0–3, since 0.05 × R/m with R/m of about 0.6–0.9 is 3–4.5%, and
  the shift lowers it further. The median z of the null arms is below 0.
- **The energy-test signal:** the authors' energy test already flags 15 of 97 core non-targeting
  elements. Element structure therefore exists in this screen; whether pertscan's top-100 L2
  picks it up is exactly what this gate measures. **A FAIL is a real possibility.**
- **G3:** essential-gene knockdowns are strong (AD ≥ 50 for 1,134 of 2,176 elements). G3 should
  pass by a wide margin unless one element of a pair is often ineffective, e.g. an inactive
  alternative transcription start site.

## 7. After the verdict

- **PASS:** DEG counts and tiers follow.
- **FAIL:** the labels stop before the DEG counts. The verdict and its diagnostics go to the
  authors, whose options include:
  - an empirical recalibration of target z against the null arms;
  - an element-block permutation in pertscan;
  - dropping the dataset.

The labels' rule for null arms is independent of the gate: a null arm called ED counts as a
positive in the labels the paper uses, and a label set with every null arm forced negative is the
sensitivity analysis (`labels/tiers/null_element_labels.py`).

## Amendments

None. The gate rule of section 4 is unchanged.

## Decisions and notes added after writing, before any result

**Decisions.**
- **D1.** G1, G2 and G3 are the gate. A FAIL of any of them stops the labels before the DEG counts
  and before any training, with the R1–R7 diagnostics. There is no automatic continuation and no
  pre-chosen remedy; the response to a FAIL (the options of section 7) is the authors' decision.
- **D2–D4.** G2's shared-control alternative, the possibility of a FAIL and the core-control
  selection are noted. The R1 signatures (shared-control drift against element structure) and the
  R7 worst case lead the gate output, so a FAIL can be diagnosed without re-running.
- **D5–D6.** The DEG setup and the pinned exact counts are accepted.

**The exclusion list covers every tested target.**
- pertscan's exclusion list holds the neighbours of every target with ≥ 40 cells, because
  pertscan scores every such target, so the neighbours of the targets with 40–75 cells are listed
  too.
- `check_inputs.py` requires that this list, restricted to the benchmark labels (≥ 76 cells),
  equals the list of genes whose expression the training data redraws, as sets of (perturbation,
  gene). Both are read with `pertscan.exclusions.read_exclude_genes_tsv`.

**Own-target alias rows.**
- Both lists carry the alias rows HSPA14 -> HSPA14_ENSG00000187522 and TBCE ->
  TBCE_ENSG00000284770 (source `own_target_alias`).
- Only `perturbation` and `gene` are read; a list with only a header still works.

**Reported readouts added (not gating; they change no verdict).** The gate output starts with a
FAIL DIAGNOSTICS block: R1 / R1b / R6 / R5b / R7 / R2.
- **R1b, drift against element structure.** Computed on non-targeting cells only (the 1,000
  controls + every null arm):
  - per-gene pooled within-group variance V; noise = sum(V)(1/n1 + 1/n2);
    r = (||mean1 − mean2||² − noise) / noise;
  - per arm: r_ctrl (against the 1,000 controls) and r_loo (against the pooled cells of all other
    arms);
  - the same for 200 size-matched pseudo-arms drawn from the pooled arm cells (elements mixed);
  - drift = r(controls against all arm cells).

  Reading, pre-declared:
  - **Element structure:** many arms' r_loo above the pseudo-arms' 95th percentile (5% expected
    otherwise), and the arms' r_ctrl above the pseudo-arms'.
  - **Shared-control drift:** the pseudo-arms' r_ctrl shifted like the arms', r_loo at the pseudo
    level, and drift ≫ 0.

  Validated on synthetic data:
  - planted per-element offsets: 100% of arms above the pseudo q95; arms' median r_ctrl +1.57
    against the pseudo-arms' +0.11;
  - a drifted control: 0% of arms above it; arms' median r_ctrl +0.97 against the pseudo-arms'
    +0.93; drift +8.5;
  - clean: 3% of arms above it.
- **R5b, G3 on the genes whose BOTH elements knock their target down by ≥ 30%** (authors'
  `fold_expr` ≤ 0.7, the authors' knockdown criterion of a "strong perturbation"). It is a
  per-element selection, applied to matched and mismatched pairs alike, with the same derangement
  test. It also reports the median matched r by the number of effective elements.

**Facts learned after writing**, from the authors' per-element table and the data preparation,
not from any result of this gate.
- **Two-element gene counts:** 118 overall and 117 among the genes with ≥ 76 cells.
  `check_inputs.py` checks both on the label input. G3's set (the two largest elements both ≥ 40
  cells) is 96 and is not set in advance.
- **Effective elements among the 96 G3 genes** (authors' `fold_expr`):

  | Elements with ≥ 30% knockdown | Genes |
  |---|---|
  | both | 27 (11 with ≥ 50%) |
  | one | 65 |
  | none | 1 |
  | unknown (target unmeasured) | 3 |

  By the authors' AD > 10 DEG call: both elements 7, one 65, none 24. The two promoters P1 and P2
  lie more than 5 kb apart in 68 of the 118 two-element genes (alternative promoters).
- **Consequence for G3.** One element is usually ineffective. Section 6's expectation that G3
  "should pass by a wide margin unless one element of a pair is often ineffective" is therefore
  weakened: G3 pools all 96 genes and may lose power, or FAIL for a biological reason (inert
  alternative-promoter elements) rather than an artefact. Per D1, the G3 rule stays unchanged.
  R5b shows whether the effective pairs replicate. An amendment of G3 (for example to the 27 genes
  with both elements effective) was possible only before the production run completed; none was
  made.
