#!/bin/bash
# Download scPerturb's copy of Frangieh et al. 2021 (Broad Single Cell Portal SCP1064), Zenodo
# record 13350497, and check the size and md5 of its two files against data_prep/inputs.tsv. The
# two files are byte-identical in every scPerturb Zenodo version (1.0 to 1.4).
# Usage: bash data_prep/frangieh/00_download.sh <data_dir>
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <data_dir>" >&2; exit 2; }
exec bash "$(dirname "$0")/../common/download.sh" frangieh "$1"
