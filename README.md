# gpAE-pertscan-paper

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.12.09.772780-b31b1b.svg)](https://doi.org/10.64898/2026.12.09.772780)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25022426-1682d4.svg)](https://doi.org/10.5281/zenodo.25022426)

**Authors**: Florian Hugi, Julius von Kügelgen, Yannik Collenberg, Antoine Argante,
Randall J. Platt, Gunnar Rätsch and Tanmay Tanna

The code behind the paper *Perturbation-specific gene prioritization improves effect detection
and representation learning for heterogeneous CRISPR screens* ([Hugi et al., bioRxiv 2026](https://doi.org/10.64898/2026.12.09.772780)).

The paper's two methods are separate packages.
- **[gpAE](https://github.com/ratschlab/gpAE)** is the gene-prioritized autoencoder.
- **[pertscan](https://github.com/ratschlab/pertscan)** labels each perturbation as having a
  detectable effect or not.

## Layout

| folder | what it holds |
|---|---|
| [`data_prep/`](data_prep/) | building the analyzed datasets from public data |
| [`labels/`](labels/) | the pertscan labels, the effect-size tiers and the DEG counts |
| [`training/`](training/) | the configurations of the gpAE, NB-VAE, CRPS and MSE-AE models |
| [`baselines/`](baselines/) | scVI, contrastiveVI, contrastiveVI+, PCA, the foundation models, Mixscape and the E-test |
| [`scoring/`](scoring/) | the scoring of latent spaces and reconstructions |
| [`analyses/`](analyses/) | one folder per analysis, each with a `summarise.py` that writes the numbers of its figures and tables |
| [`environments/`](environments/) | the software environments |
| [`scripts/`](scripts/) | `fetch_data.py`, which downloads the data deposit |

Each folder has a short README. [`analyses/README.md`](analyses/README.md) lists every figure
panel and table of the paper with the folder that computes it. The Methods of the paper give the
settings.

## Installation

```bash
git clone https://github.com/ratschlab/gpAE-pertscan-paper.git
cd gpAE-pertscan-paper
conda env create -f environments/main.yml
conda activate gpae-pertscan-paper
```

contrastiveVI+ and the foundation models need their own environments, which
[`environments/`](environments/README.md) describes.

## Data

The five datasets are public, and [`data_prep/`](data_prep/) says where each comes from. The data
deposit on Zenodo ([10.5281/zenodo.25022426](https://doi.org/10.5281/zenodo.25022426)) holds what the analyses read: the
per-pair scores, the intermediate tables and the larger label files. It also holds the simulated
screens, the v0.1.0 releases of gpAE and pertscan and the v0.4.0 release of this repository.

```bash
python scripts/fetch_data.py --out data/                          # all analyses, about 1 GB
python scripts/fetch_data.py --out data/ --only latent_benchmark  # one analysis
python scripts/fetch_data.py --out data/ --only screens           # the simulated screens, 5.7 GB
```

## Running an analysis

Each analysis runs on a laptop from the deposit, for example the latent-space benchmark of Fig. 4:

```bash
python -m analyses.latent_benchmark.summarise --inputs data/ --out-dir results/latent_benchmark
```

## The pipeline

1. [`data_prep/`](data_prep/) builds the object pertscan labels and the object the models train on.
2. [`labels/`](labels/) runs pertscan and assigns the effect-size tiers.
3. [`training/`](training/) and [`baselines/`](baselines/) train gpAE and the other methods.
4. [`scoring/`](scoring/) scores every latent space against the labels and every reconstruction.
5. [`analyses/`](analyses/) computes the numbers behind each figure and table.

Steps 1 to 4 need a GPU and, for the largest datasets, a computing cluster.

## Citation

If you use this code, please cite:

> Hugi, F. et al. *Perturbation-specific gene prioritization improves effect detection and
> representation learning for heterogeneous CRISPR screens.* bioRxiv (2026).
> https://doi.org/10.64898/2026.12.09.772780

## License

MIT, see [LICENSE](LICENSE).
