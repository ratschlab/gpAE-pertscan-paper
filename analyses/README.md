# Analyses

One folder per analysis. Each folder has a short README and ends in a `summarise.py` that writes
the numbers of its figure panels and tables from the data deposit (see the top-level README).

## From a figure or table to its folder

| paper item | folder |
|---|---|
| Fig. 1a, Fig. 3a | schematics, no data |
| Fig. 1b, 1c | [`semisynthetic_benchmark`](semisynthetic_benchmark/) |
| Fig. 1d | [`pertscan_vs_etest`](pertscan_vs_etest/) |
| Fig. 2a, 2b, 2d | [`pertscan_vs_etest`](pertscan_vs_etest/) |
| Fig. 2c | [`call_evidence`](call_evidence/) |
| Fig. 2e | [`heldout_pilot`](heldout_pilot/) |
| Fig. 3b, 3c | [`sim_ladders`](sim_ladders/) |
| Fig. 3d, 3e, 3f | [`santinha_example`](santinha_example/) |
| Fig. 4a, 4b, 4c | [`latent_benchmark`](latent_benchmark/); the dagger of 4a: [`heldout_ablation_budget`](heldout_ablation_budget/) |
| Fig. 5a | [`rank_ratio`](rank_ratio/); its x axis: [`penetrance`](penetrance/) |
| Fig. 5b | [`arrayed_recovery`](arrayed_recovery/) |
| Fig. 5c | [`planting`](planting/) |
| Fig. 5d | [`composition_shift`](composition_shift/) |
| Fig. 6a, 6b, 6d, 6e | [`santinha_gene_recon`](santinha_gene_recon/) |
| Fig. 6c | [`reconstruction_metrics`](reconstruction_metrics/) |
| Extended Data Fig. 1a–d | [`semisynthetic_benchmark`](semisynthetic_benchmark/) |
| Extended Data Fig. 1e | [`pertscan_vs_etest`](pertscan_vs_etest/) |
| Extended Data Fig. 2a | [`etest_ablations`](etest_ablations/) |
| Extended Data Fig. 2b | [`pertscan_vs_etest`](pertscan_vs_etest/); the shared-space rows: [`etest_ablations`](etest_ablations/) |
| Extended Data Fig. 2c | [`pc_capture`](pc_capture/) |
| Extended Data Fig. 2d | [`pertscan_vs_etest`](pertscan_vs_etest/) |
| Extended Data Fig. 2e | [`heldout_pilot`](heldout_pilot/) |
| Extended Data Fig. 3a | [`santinha_example`](santinha_example/) (Santinha), [`posterior_response`](posterior_response/) (Replogle essential) |
| Extended Data Fig. 3b, 3c | [`posterior_response`](posterior_response/) |
| Extended Data Fig. 4a, 4b | [`latent_benchmark`](latent_benchmark/); the dagger of 4b: [`heldout_ablation_budget`](heldout_ablation_budget/) |
| Extended Data Fig. 4c | [`responding_half`](responding_half/) |
| Extended Data Fig. 5a | [`rank_ratio`](rank_ratio/) |
| Extended Data Fig. 5b | [`mixscape_tests`](mixscape_tests/) |
| Extended Data Fig. 5c | [`mixscape_tests`](mixscape_tests/); the gpAE–Welch rows: [`composition_shift`](composition_shift/) |
| Extended Data Fig. 6a–d | [`zero_fraction_mechanism`](zero_fraction_mechanism/) |
| Supplementary Fig. 1a–f | [`semisynthetic_benchmark`](semisynthetic_benchmark/) |
| Supplementary Fig. 2a, 2b | [`guide_umi_response`](guide_umi_response/) |
| Supplementary Fig. 3a–c | [`refinement`](refinement/) |
| Supplementary Fig. 4a, 4b, 6 | [`latent_benchmark`](latent_benchmark/) |
| Supplementary Fig. 5a, 5b | [`arrayed_recovery`](arrayed_recovery/) |
| Supplementary Table 1 | [`etest_ablations`](etest_ablations/) |
| Supplementary Table 2a, 2b | [`labels/`](../labels/) (tiers and positives) |
| Supplementary Table 3 | [`external_screens`](external_screens/) |
| Supplementary Tables 4, 5a–c | [`latent_benchmark`](latent_benchmark/); the daggers: [`heldout_ablation_budget`](heldout_ablation_budget/) |
| Supplementary Tables 6, 7 | [`heldout_ablation_budget`](heldout_ablation_budget/) |
| Supplementary Table 8 | [`label_coupling`](label_coupling/) |
| Supplementary Table 9 | [`heldout_control_null`](heldout_control_null/) |
| Supplementary Table 10 | [`wilcoxon_labels`](wilcoxon_labels/) |
| Supplementary Tables 11a, 11b | [`heldout_ablation_budget`](heldout_ablation_budget/) |
| Supplementary Tables 12a–c, 13 | [`reconstruction_metrics`](reconstruction_metrics/); the zero-fraction row of 13: [`zero_fraction_mechanism`](zero_fraction_mechanism/) |
| Supplementary Table 14a–c | [`confounding`](confounding/) |
| Supplementary Table 15a–d | [`heldout_pilot`](heldout_pilot/) |
| Supplementary Note 1 | [`pertscan_vs_etest`](pertscan_vs_etest/) (real screens), [`semisynthetic_benchmark`](semisynthetic_benchmark/) (simulations) |

## The folders

| folder | what it computes |
|---|---|
| `semisynthetic_benchmark` | pertscan and the E-test on simulated screens with known truth: power, realized FDR and false calls |
| `pertscan_vs_etest` | the calls of pertscan and the E-test on the real screens, their overlap, DEG counts and true-negative calls |
| `call_evidence` | independent support for each detection group: replication on a held-out guide or cell half, complex partners, growth defects |
| `etest_ablations` | the E-test and pertscan one component at a time, and the shared-space ablation |
| `pc_capture` | the share of each perturbation's expression shift that lies in the E-test's 50-PC space |
| `heldout_pilot` | how many of a pilot screen's top-ranked perturbations replicate in held-out mice |
| `sim_ladders` | gpAE and its backbones on simulated screens with planted effects of graded size and cell number |
| `santinha_example` | the Santinha example: UMAPs, energy z-scores and pseudo-posteriors |
| `posterior_response` | how closely the pseudo-posteriors track each cell's response |
| `guide_umi_response` | the cross-fitted perturbation score against guide UMI counts |
| `latent_benchmark` | AUPRC of every method's permutation-calibrated latent statistics against the labels and tiers |
| `responding_half` | the benchmark on each pair's top half by perturbation score |
| `heldout_control_null` | the benchmark calibrated against held-out control cells |
| `wilcoxon_labels` | the benchmark against labels that do not use pertscan |
| `heldout_ablation_budget` | training versus held-out cells, the weight ablation and the training budgets |
| `label_coupling` | whether labeling and scoring on the same cells inflates AUPRC |
| `refinement` | the optional refinement loop |
| `rank_ratio` | the DE evidence ratio of gpAE–Welch, Welch and Wilcoxon |
| `penetrance` | the penetrance of strong perturbations, measured without gpAE |
| `mixscape_tests` | gpAE–Welch against Mixscape-based tests |
| `arrayed_recovery` | recovery of the arrayed reference genes at a matched empirical FDR |
| `planting` | gains of gpAE–Welch after planting non-responders into the arms |
| `composition_shift` | pseudo-perturbations of control cells with a shifted cell composition |
| `reconstruction_metrics` | reconstruction fidelity of every method |
| `zero_fraction_mechanism` | why CRPS reconstructs zero fractions better |
| `santinha_gene_recon` | per-gene reconstructions on Santinha |
| `confounding` | whether perturbations are confounded with animals, libraries or batches |
| `external_screens` | pertscan and the E-test in eight further published screens |
