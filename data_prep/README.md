# Data preparation

This folder builds two data objects for each of the paper's five datasets from public data, so
every figure and table on these datasets starts here. pertscan labels the label input
`<key>_label_input.h5ad` ([`labels/`](../labels/)). Every model is trained and scored on the model
input `<key>_model_input.h5ad` ([`training/`](../training/)), which keeps the pairs with at least
76 cells. In Shi, Frangieh and both Replogle screens, the model input has each perturbed cell's
own-target expression, and for CRISPRi its flagged neighbor genes, redrawn from state-matched
controls (`common/impute_target_genes.py`). The labels are made before the redraw.

Run each step from the repository root, with `<raw>` and `<out>` folders you choose.
`bash data_prep/<key>/00_download.sh <raw>` downloads a dataset and checks it against `inputs.tsv`
(Shi needs `huggingface_hub`, which checks the files itself). The redraw commands set the thread
count of the published builds, because another count can swap a near-tied donor.
`common/compare_objects.py` compares a rebuilt object with a published one.

## Shi

Source: Shi et al., PerturbAI Brain-Wide Functional Genomics Atlas v1.0, 14 shards of about 76 GB
on [Hugging Face](https://huggingface.co/datasets/perturbai/wholebrain_crispr_atlas). License
CC-BY-4.0. The objects keep the QC-passing neurons with one detected guide in three cell types.
The code of this selection is not available, so step 01 reads lists of the cells and genes. They
are not shipped, and `extract_lists.py` writes them from existing objects.

```bash
python -m data_prep.shi.01_select_cells --shards-dir <raw>/h5ads \
    --model-cells <model cells> --label-cells <label cells> --genes <genes> --out-dir <out>
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    python -m data_prep.shi.02_redraw_own_target --input <out>/shi_model_input_before_redraw.h5ad
```

TRADE in the held-out pilot screens ([`analyses/heldout_pilot`](../analyses/heldout_pilot/)) needs the
label input's raw counts. Add `--label-counts` to step 01, and the label input also holds them
(`layers['counts']`, about 50 GB more).

## Santinha

Source: Santinha et al., Nature 622, 367-375 (2023), GEO GSE236519, as scPerturb's copy
([Zenodo 13350497](https://zenodo.org/records/13350497)). License CC-BY-4.0. Step 01 filters cells
and genes and normalizes with scanpy (it needs scikit-misc). Step 02 keeps three cell types, the
controls and the pairs with at least 76 cells. There is no redraw.

```bash
python data_prep/santinha/01_make_strict.py <raw>/SantinhaPlatt2023.h5ad \
    <out>/santinha_label_input.h5ad
python data_prep/santinha/02_select_pairs.py --input <out>/santinha_label_input.h5ad \
    --out <out>/santinha_model_input.h5ad
```

## Frangieh

Source: Frangieh et al., Nat Genet 53, 332-341 (2021), Broad Single Cell Portal SCP1064, as
scPerturb's copy ([Zenodo 13350497](https://zenodo.org/records/13350497)). License CC-BY-4.0. The
three culture conditions of its melanoma line take the place of cell types. Step 01 keeps the cells
with one guide, pools the non-targeting guides as `control` and keeps each intergenic guide as its
own perturbation. Step 02 also writes one label input per condition for the E-test
([`baselines/etest/`](../baselines/etest/)), and step 04 checks the redraw.

```bash
python data_prep/frangieh/01_build_h5ad.py --rna <raw>/FrangiehIzar2021_RNA.h5ad \
    --protein <raw>/FrangiehIzar2021_protein.h5ad --out <out>/frangieh_all_cells.h5ad
python data_prep/frangieh/02_cap_controls_select_pairs.py --dir <out>
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    python -m data_prep.frangieh.03_redraw_own_target --dir <out>
python data_prep/frangieh/04_check_redraw.py --dir <out>
```

## Replogle essential and Replogle genome-wide

Source: Replogle et al., Cell 185, 2559-2575 (2022), the K562 essential-scale (day 6) and
genome-scale (day 8) CRISPRi screens, figshare plus
[20029387](https://doi.org/10.25452/figshare.plus.20029387). License CC BY 4.0. In both screens
half of the core non-targeting elements form the control pool, and each of the others is tested
as its own perturbation, which should show no effect. For Replogle essential, `fixed_inputs/`
holds this split and the other inputs fixed before any score existed (`01_fetch_obs.py` and the
other subcommands of steps 03 and 04 remake them). Step 04 flags each target's CRISPRi neighbor
gene. Step 05 writes the labels' excluded-gene list with `--resolve-only` and redraws without it,
and step 06 checks the redraw.

```bash
S=replogle_essential P=data_prep/replogle_essential/fixed_inputs M=data_prep.replogle_essential
python data_prep/replogle_essential/02_build_h5ad.py \
    --src <raw>/K562_essential_raw_singlecell_01.h5ad --out <out>/${S}_all_cells.h5ad
python -m $M.03_null_arms_cap_controls build --base <out>/${S}_all_cells.h5ad \
    --split-tsv $P/${S}_element_split.tsv
python -m $M.04_neighbour_genes de --h5ad <out>/${S}_label_input.h5ad \
    --candidates $P/${S}_neighbour_candidates.tsv --out-dir <out>
W=(--neighbours <out>/${S}_neighbours.tsv --self-aliases $P/${S}_self_aliases.tsv)
python -m $M.05_redraw_own_target --input <out>/${S}_label_input.h5ad "${W[@]}" \
    --extra-out <out>/${S}_excluded_genes.tsv --resolve-only
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    python -m $M.05_redraw_own_target --input <out>/${S}_model_input_before_redraw.h5ad "${W[@]}"
```

The code that selected the Replogle genome-wide label input is not available, so step 01 reads
lists of its cells and genes and reports whether the rules give the same. Step 02 recovers the
counts from X, and `02b_finish_partial_build.py` finishes a step 02 that stopped after writing its
`.partial.h5ad`. Step 03 resolves the shipped neighbor list, and step 05 checks the redraw.

```bash
S=replogle_genome_wide G=data_prep/replogle_genome_wide M=data_prep.replogle_genome_wide
md5_of() { awk -F'\t' -v p="$1" '$1 == p {print $3}' data_prep/inputs.tsv; }
python -m $M.01_select_cohort --raw <raw>/K562_gwps_raw_singlecell_01.h5ad \
    --cells <cells> --genes <genes> --out <out>/${S}_label_input.h5ad
python -m $M.02_select_pairs_recover_counts --src <out>/${S}_label_input.h5ad \
    --expect-src-md5 $(cut -c1-32 <out>/${S}_label_input.h5ad.md5) \
    --out <out>/${S}_model_input_before_redraw.h5ad
python -m $M.03_extra_genes --input <out>/${S}_model_input_before_redraw.h5ad \
    --list $G/${S}_excluded_genes.tsv --expect-list-md5 $(md5_of $G/${S}_excluded_genes.tsv) \
    --out <out>/${S}_redraw_extra_genes.tsv
OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 \
    python -m $M.04_redraw_own_target --input <out>/${S}_model_input_before_redraw.h5ad \
    --extra-genes-tsv <out>/${S}_redraw_extra_genes.tsv
```
