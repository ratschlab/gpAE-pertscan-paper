"""Download the data deposit, unpack it and check every file.

The deposit holds what is too large for this repository. These are the per-pair scores, the
intermediate tables each analysis reads, the larger label files and the simulated screens.

- The first three are split into archives, one per analysis folder with files of its own, plus
  `scores` and `labels`. `scripts/deposit_archives.tsv` lists them with their md5. A file whose row
  in inputs.tsv names an archive (column `archive`) is in that archive, added in a later version of
  the deposit (`analyses-heldout_pilot_trade.tar.gz`, the TRADE tables of the held-out pilots).
- Each simulated screen is an archive of its own (`scripts/screen_archives.tsv`, with its files in
  `scripts/screen_files.tsv`). Only a rebuild of their scores needs them, so they are fetched only
  with `--only screens`.

This script

1. downloads the archives that hold the files to fetch (or takes them from --from-dir),
2. checks each archive's md5 and unpacks it into --out (the screens into --out/simulated_screens),
3. checks every file that `analyses/*/inputs.tsv`, `labels/inputs.tsv` and, for the screens,
   `scripts/screen_files.tsv` list (size and md5),
4. copies the label tables that ship with this repository into --out, where the analyses read them.

    python scripts/fetch_data.py --out data/                      # all analyses, about 1 GB
    python scripts/fetch_data.py --out data/ --only latent_benchmark rank_ratio   # what they read
    python scripts/fetch_data.py --out data/ --only screens       # the simulated screens, 5.7 GB
    python scripts/fetch_data.py --out data/ --from-dir <folder with the archives>

Then run an analysis with `python -m analyses.<name>.summarise --inputs data/ --out-dir <dir>`.
"""
import argparse
import csv
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARCHIVES = REPO / "scripts" / "deposit_archives.tsv"
SCREEN_ARCHIVES = REPO / "scripts" / "screen_archives.tsv"
SCREEN_FILES = REPO / "scripts" / "screen_files.tsv"
# The Zenodo record of the deposit (https://doi.org/10.5281/zenodo.25381579).
ZENODO_RECORD = 25381579
URL = "https://zenodo.org/records/{record}/files/{name}?download=1"


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_tsv(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def read_inputs():
    """{folder: rows} of every analysis folder's inputs.tsv, plus `labels` for labels/inputs.tsv."""
    inputs = {p.parent.name: read_tsv(p)
              for p in sorted((REPO / "analyses").glob("*/inputs.tsv"))}
    inputs["labels"] = read_tsv(REPO / "labels" / "inputs.tsv")
    return inputs


def selected_files(inputs, only):
    """{deposit path: row} of the files to check. Without --only, every listed file. With it, the
    files the named folders read, and every listed file under scores/ or labels/ if named."""
    files = {}
    for folder, rows in inputs.items():
        for r in rows:
            if not only or folder in only or r["path"].split("/", 1)[0] in only:
                files[r["path"]] = r
    return files


def archive_of(path, row=None):
    """The deposit archive that holds a deposit path: the one its inputs.tsv row names, if any, else
    the archive of its analysis folder (or of scores, labels)."""
    if row is not None and row.get("archive"):
        return row["archive"]
    parts = path.split("/")
    return f"analyses-{parts[1]}.tar.gz" if parts[0] == "analyses" else f"{parts[0]}.tar.gz"


def fetch(row, from_dir, tmp):
    name = row["archive"]
    if from_dir:
        src = Path(from_dir) / name
        if not src.is_file():
            sys.exit(f"{src} not found")
        return src
    if ZENODO_RECORD is None:
        sys.exit("The deposit is not published yet. Use --from-dir with a local copy of the "
                 "archives.")
    dst = tmp / name
    print(f"downloading {name} ({int(row['bytes']) / 1e6:.1f} MB)")
    urllib.request.urlretrieve(URL.format(record=ZENODO_RECORD, name=name), dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="deposit root to fill")
    ap.add_argument("--only", nargs="*",
                    help="analysis folders, scores, labels or screens (the simulated screens)")
    ap.add_argument("--from-dir", help="folder holding the archives, instead of downloading")
    a = ap.parse_args()
    inputs = read_inputs()
    only = set(a.only or [])
    unknown = sorted(only - set(inputs) - {"scores", "screens"})
    if unknown:
        sys.exit(f"not an analysis folder, scores, labels or screens: {', '.join(unknown)}")
    jobs, files = [], {}   # jobs: (archive row, folder under --out to unpack it into)
    if not only or only - {"screens"}:
        files = selected_files(inputs, only - {"screens"})
        # the label tables that ship with this repository are copied, not downloaded
        needed = {archive_of(path, r) for path, r in files.items() if not (REPO / path).is_file()}
        rows = [r for r in read_tsv(ARCHIVES) if r["archive"] in needed]
        missing = sorted(needed - {r["archive"] for r in rows})
        if missing:
            sys.exit(f"not in scripts/deposit_archives.tsv: {', '.join(missing)}")
        jobs += [(r, ".") for r in rows]
    if "screens" in only:
        jobs += [(r, "simulated_screens") for r in read_tsv(SCREEN_ARCHIVES)]
        files.update({r["path"]: r for r in read_tsv(SCREEN_FILES)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".download"
    tmp.mkdir(exist_ok=True)
    for row, into in jobs:
        src = fetch(row, a.from_dir, tmp)
        if md5sum(src) != row["md5"]:
            sys.exit(f"{row['archive']}: md5 differs from the archive list in scripts/")
        with tarfile.open(src) as tar:
            tar.extractall(out / into, filter="data")
        if not a.from_dir:
            src.unlink()   # keep only the unpacked files
        print(f"unpacked {row['archive']}")
    shutil.rmtree(tmp, ignore_errors=True)
    copied = bad = 0
    for path, r in sorted(files.items()):
        dst = out / path
        if not dst.exists() and (REPO / path).is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / path, dst)   # a label table that ships with this repository
            copied += 1
        if not dst.is_file() or dst.stat().st_size != int(r["bytes"]) or md5sum(dst) != r["md5"]:
            print(f"  differs or missing: {path}")
            bad += 1
    print(f"{len(files) - bad} of {len(files)} listed files check out "
          f"({copied} label tables copied from the repository)")
    if not only:
        print("The 13 simulated screens (5.7 GB) are fetched with --only screens.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
