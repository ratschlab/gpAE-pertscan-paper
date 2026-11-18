"""An analysis folder's inputs: the files its summarise.py reads from the data deposit.

Each analysis folder lists these files in `inputs.tsv`, one row per file: its path in the deposit
(relative to the deposit root), its size in bytes and its md5. summarise.py opens its inputs
through `Inputs`, which refuses a path that inputs.tsv does not list.

    # compare every listed file's size and md5 with inputs.tsv
    python -m analyses.common.deposit check --inputs-tsv analyses/pertscan_vs_etest/inputs.tsv \
        --root <deposit root>
"""
import argparse
import csv
import fnmatch
import hashlib
from pathlib import Path

COLUMNS = ["path", "bytes", "md5"]


def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(inputs_tsv):
    """The rows of an inputs.tsv as dicts (bytes as int)."""
    with open(inputs_tsv, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    for r in rows:
        missing = [c for c in COLUMNS if c not in r]
        if missing:
            raise ValueError(f"{inputs_tsv}: columns {missing} missing")
        r["bytes"] = int(r["bytes"])
    paths = [r["path"] for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError(f"{inputs_tsv}: a deposit path is listed twice")
    return rows


class Inputs:
    """The listed inputs of one analysis folder inside a deposit root.

    folder  the analysis folder (holds inputs.tsv)
    root    the deposit root
    check   compare every listed file's size and md5 with inputs.tsv first
    """

    def __init__(self, folder, root, check=False):
        self.folder = Path(folder)
        self.root = Path(root)
        self.rows = read_manifest(self.folder / "inputs.tsv")
        self.listed = {r["path"]: r for r in self.rows}
        if check:
            self.check()

    def path(self, rel):
        """Absolute path of a listed input; KeyError if inputs.tsv does not list it."""
        if rel not in self.listed:
            raise KeyError(f"{rel} is not listed in {self.folder / 'inputs.tsv'}")
        p = self.root / rel
        if not p.exists():
            raise FileNotFoundError(f"{p} (listed in {self.folder / 'inputs.tsv'}) is not in the "
                                    "deposit root")
        return p

    def glob(self, pattern):
        """Absolute paths of the listed inputs whose deposit path matches a shell pattern, sorted by
        deposit path."""
        hits = sorted(p for p in self.listed if fnmatch.fnmatchcase(p, pattern))
        return [self.path(p) for p in hits]

    def check(self):
        """Raise if a listed file is missing or differs in size or md5 from inputs.tsv."""
        bad = []
        for r in self.rows:
            p = self.root / r["path"]
            if not p.exists():
                bad.append(f"missing: {r['path']}")
            elif p.stat().st_size != r["bytes"] or md5sum(p) != r["md5"]:
                bad.append(f"differs: {r['path']}")
        if bad:
            raise ValueError("deposit check failed:\n  " + "\n  ".join(bad))
        return len(self.rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="compare sizes and md5s of a deposit root with inputs.tsv")
    c.add_argument("--inputs-tsv", required=True)
    c.add_argument("--root", required=True)
    args = ap.parse_args()
    folder = Path(args.inputs_tsv).parent
    print(f"{Inputs(folder, args.root).check()} files match {args.inputs_tsv}")


if __name__ == "__main__":
    main()
