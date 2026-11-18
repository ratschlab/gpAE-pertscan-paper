#!/bin/bash
# Download scPerturb's copy of Santinha et al. 2023 (Nature 622, 367-375; GEO GSE236519), Zenodo
# record 13350497, and check its size and md5 against data_prep/inputs.tsv. The copy the paper used
# has the same md5.
# Usage: bash data_prep/santinha/00_download.sh <data_dir>
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <data_dir>" >&2; exit 2; }
exec bash "$(dirname "$0")/../common/download.sh" santinha "$1"
