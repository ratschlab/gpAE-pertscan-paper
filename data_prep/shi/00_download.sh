#!/bin/bash
# Download the 14 AnnData shards of the Shi atlas: Hugging Face dataset
# perturbai/wholebrain_crispr_atlas ("PerturbAI Brain-Wide Functional Genomics Atlas (v1.0)",
# CC-BY-4.0), files h5ads/WB8588_*.h5ad, about 76 GB.
# huggingface_hub checks each file against the sha256 the dataset repository records.
# Usage: bash data_prep/shi/00_download.sh <data_dir>      (needs: pip install huggingface_hub)
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <data_dir>" >&2; exit 2; }
D=$1
mkdir -p "$D"
python3 - "$D" <<'PY'
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

out = Path(sys.argv[1])
snapshot_download(repo_id="perturbai/wholebrain_crispr_atlas", repo_type="dataset",
                  allow_patterns=["h5ads/WB8588_*.h5ad"], local_dir=str(out))
files = sorted((out / "h5ads").glob("WB8588_*.h5ad"))
for f in files:
    print(f"{f.name}\t{f.stat().st_size:,} bytes")
print(f"{len(files)} shards in {out / 'h5ads'}")
if len(files) != 14:
    sys.exit(f"expected 14 shards, found {len(files)}")
PY
