#!/bin/bash
# Download the Replogle genome-wide deposit (Replogle et al. 2022, figshare plus 20029387, file
# 35775507, K562_gwps_raw_singlecell_01.h5ad, 66 GB) and check its size and md5 against
# data_prep/inputs.tsv. The md5 takes a few minutes.
# Usage: bash data_prep/replogle_genome_wide/00_download.sh <data_dir>
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <data_dir>" >&2; exit 2; }
exec bash "$(dirname "$0")/../common/download.sh" replogle_genome_wide "$1"
