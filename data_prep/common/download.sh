#!/bin/bash
# Download the public input files of one dataset as listed in data_prep/inputs.tsv, and check the
# size and md5 of each against that table. A file that is already there is checked, not fetched.
# Usage: bash data_prep/common/download.sh <dataset> <data_dir> [<inputs.tsv>]
#   <dataset>     santinha, frangieh, replogle_essential or replogle_genome_wide (the dataset
#                 column of the table; Shi has its own download script)
#   <inputs.tsv>  another table with the same columns (default: data_prep/inputs.tsv)
set -euo pipefail
if [ $# -ne 2 ] && [ $# -ne 3 ]; then
  echo "usage: $0 <dataset> <data_dir> [<inputs.tsv>]" >&2
  exit 2
fi
key=$1
D=$2
T=${3:-$(dirname "$0")/../inputs.tsv}
mkdir -p "$D"
n=0
while IFS=$'\t' read -r path bytes md5 dataset source; do
  [ "$dataset" = "$key" ] || continue
  case "$source" in http*) ;; *) continue ;; esac
  f=$D/$path
  if [ ! -s "$f" ]; then
    curl -sfL -o "$f.partial" "$source"
    mv "$f.partial" "$f"
  fi
  read -r size got < <(python3 - "$f" <<'PY'
import hashlib, os, sys
h = hashlib.md5()
with open(sys.argv[1], "rb") as fh:
    for b in iter(lambda: fh.read(1 << 24), b""):
        h.update(b)
print(os.path.getsize(sys.argv[1]), h.hexdigest())
PY
)
  [ "$size" = "$bytes" ] || { echo "$path: $size bytes, expected $bytes" >&2; exit 1; }
  [ "$got" = "$md5" ] || { echo "$path: md5 $got, expected $md5" >&2; exit 1; }
  echo "$path: $size bytes, md5 $got, as listed"
  n=$((n + 1))
done < <(tail -n +2 "$T")
[ "$n" -gt 0 ] || { echo "no file to download for '$key' in $T" >&2; exit 1; }
