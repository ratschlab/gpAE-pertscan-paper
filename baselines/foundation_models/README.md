# Foundation models

These scripts embed every cell with three pretrained foundation models, UCE (4-layer),
TranscriptFormer (TF-Exemplar) and STATE (SE-600M), used without further training. The embedding
of each dataset, `latent_embeddings.h5ad`, is scored by [`scoring/`](../../scoring/) for Fig. 4a
and 4c (STATE), Extended Data Fig. 4a, Supplementary Fig. 4 and Supplementary Tables 4 and 5. Each
model runs in its own environment ([`environments/`](../../environments/)), whose Python is
`$UCE_PY`, `$TF_PY` or `$STATE_PY` below.

- **UCE** runs from github.com/snap-stanford/UCE at commit `9c416007`, with the model files of
  figshare article 24320806 (version 5) and a `DOWNLOAD_RECORDS.tsv` (see `uce_run_human.py`).
- **TranscriptFormer** uses the TF-Exemplar checkpoint of `transcriptformer download tf-exemplar`.
  `tf_chunks.py` cuts the Shi and Replogle genome-wide inputs into chunks and joins their outputs.
- **STATE** uses SE-600M (`arcinstitute/SE-600M` on Hugging Face) at the revision recorded in
  `se600m_download_manifest.json`, which goes into the model folder as `DOWNLOAD_MANIFEST.json`.

```bash
# Frangieh, with absolute paths (the UCE runner changes into the UCE folder)
REPO=$(pwd); FM=$REPO/baselines/foundation_models; MODELS=<models>; export PYTHONHASHSEED=42
KEY=frangieh; IN=<dir>/${KEY}_model_input.h5ad; MD5=b36e1254b3db87c31ced671d8d94f20f
O=<out>/uce_$KEY; $UCE_PY $FM/uce_prepare_human.py --input $IN --expect-md5 $MD5 \
    --model-files $MODELS/UCE/model_files --out $O/prep
$UCE_PY $FM/uce_run_human.py --uce-repo $MODELS/UCE --input $O/prep/uce_input.h5ad \
    --dir $O/uce_out --seed 42
$UCE_PY $FM/uce_check.py --uce-output $O/uce_out/uce_input_uce_adata.h5ad --reference $IN \
    --expected-dim 1280 --seed 42 --out-dir $O
O=<out>/tf_$KEY; CK=$MODELS/tf_exemplar; $TF_PY -I $FM/tf_prepare_human.py --input $IN \
    --expect-md5 $MD5 --gene-id-col ensembl_id --checkpoint $CK --out $O/prep
cd $O && transcriptformer inference --checkpoint-path $CK \
    --output-filename tf_exemplar_embeddings.h5ad --batch-size 4 --gene-col-name ensembl_id \
    --precision 16-mixed --emb-type cell --clip-counts 30 --use-raw false --device cuda \
    --n-data-workers 0 --data-file $O/prep/tf_input.h5ad --output-path $O/tf_out; cd $REPO
$TF_PY -I $FM/tf_check.py --tf-output $O/tf_out/tf_exemplar_embeddings.h5ad --reference $IN \
    --expected-dim 2048 --out-dir $O
O=<out>/state_$KEY; MF=$MODELS/SE-600M; $STATE_PY $FM/state_prepare.py --input $IN \
    --dataset $KEY --protein-embeddings $MF/protein_embeddings.pt --out $O/state_prep \
    --expect-md5 $MD5 --min-exact-gene-frac 0.5
$STATE_PY $FM/state_transform.py --seed 42 --download-manifest $MF/DOWNLOAD_MANIFEST.json \
    --model-folder $MF --checkpoint $MF/se600m_epoch16.ckpt --input $O/state_prep/state_input.h5ad \
    --output $O/state_prep/state_output.h5ad --embed-key X_state_se --batch-size 64
$STATE_PY $FM/state_check_human.py --state-input $O/state_prep/state_input.h5ad \
    --state-output $O/state_prep/state_output.h5ad --embed-key X_state_se --expected-dim 2058 \
    --out-dir $O
```

The Replogle screens take `--gene-id-col gene_ids`. Shi and Santinha use `prepare_mouse.py`
(`--model uce`, or `--model tf` with the 10x mm10-3.0.0 features table, `features.tsv.gz` of
library S3_B2 in GEO GSE216909, as `--symbol-map`) and `uce_run_mouse.py`. STATE, which is human
only, runs there on the strict one-to-one human orthologs of `state_orthologs.py`, made from the
MGI report <https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt>, and
is checked by `state_check_orthologs.py`. `probed_run.py` (with `batch_probe.py`) optionally checks
every batch of a run.
