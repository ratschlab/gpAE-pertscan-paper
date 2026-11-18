# ContrastiveVI+

`train_contrastivevi_plus.py` trains contrastiveVI+ (insitro/contrastive_vi_plus, commit
`cf6805e0`) on a model input, with the control cells as the background set and the library's
default settings, and writes its salient latent space. It ran five seeds per dataset for the
supplementary tables of the latent and reconstruction benchmarks
([`analyses/latent_benchmark`](../../analyses/latent_benchmark/),
[`analyses/reconstruction_metrics`](../../analyses/reconstruction_metrics/)). It is not in Fig. 4.
It needs its own environment
([`environments/contrastivevi_plus.txt`](../../environments/contrastivevi_plus.txt)) and a clone
of the model code, which it imports with `--repo`.

```bash
git clone https://github.com/insitro/contrastive_vi_plus.git
git -C contrastive_vi_plus checkout cf6805e0617072e4c515be7b3fe02bb88a320c76
python baselines/contrastivevi_plus/train_contrastivevi_plus.py --repo contrastive_vi_plus \
    --input <dir>/frangieh_model_input.h5ad --expect-md5 b36e1254b3db87c31ced671d8d94f20f \
    --seed 42 --max-epochs 72 --out <out>/frangieh_seed42 \
    --perturbation-key perturbation --control-label control \
    --preset library --epoch-rule heuristic --expect-cells 111805
```

`--expect-md5` takes the md5 of the input ([`training/inputs.tsv`](../../training/inputs.tsv)) and
`--max-epochs` scVI's default number of epochs for the dataset. Shi uses
`--perturbation-key gene_target --control-label Non_target`. `latent_embeddings.h5ad` is written
only if every check passes.
