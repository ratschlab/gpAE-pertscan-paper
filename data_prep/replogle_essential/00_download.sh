#!/bin/bash
# Download the Replogle essential deposit (Replogle et al. 2022, figshare plus 20029387, file
# 35773219, K562_essential_raw_singlecell_01.h5ad, 10.7 GB) and check its size and md5 against
# data_prep/inputs.tsv.
# Usage: bash data_prep/replogle_essential/00_download.sh <data_dir>
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <data_dir>" >&2; exit 2; }
exec bash "$(dirname "$0")/../common/download.sh" replogle_essential "$1"
