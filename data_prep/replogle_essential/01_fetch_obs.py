"""Read obs/var (no matrix, no barcode index) of four essential-scale CRISPRi screens over HTTP.

  K562 essential, day 6   figshare plus 20029387, file 35773219  (Replogle et al. 2022, Cell)
  RPE1 essential, day 7   figshare plus 20029387, file 35775606  (Replogle et al. 2022, Cell)
  HepG2 essential, day 7  GEO GSE264667                          (Nadig et al. 2025, Nat Genet)
  Jurkat essential, day 7 GEO GSE264667                          (Nadig et al. 2025, Nat Genet)

The paper uses the first (Replogle essential). Its obs and var pickles are the inputs of the
steps that fix inputs in advance (03_null_arms_cap_controls.py split / expect-controls and
04_neighbour_genes.py self-aliases / candidates); the other three screens were read for design
checks only. Their outputs ship in fixed_inputs/, so a rebuild does not need this step.

figshare download links redirect to signed S3 URLs that expire after 10 s, so figshare files are
read through RangeFile, which re-requests the figshare link (and follows its fresh redirect) for
every block. GEO serves range requests directly. Writes <out_dir>/<screen>.obs.pkl,
<screen>.var.pkl, <screen>.meta.json.

Usage: python data_prep/replogle_essential/01_fetch_obs.py --out-dir <dir>
"""
import argparse
import json
import os
import time

import fsspec
import h5py
import pandas as pd
import requests

SCREENS = {
    "K562_essential": "https://ndownloader.figshare.com/files/35773219",
    "RPE1_essential": "https://ndownloader.figshare.com/files/35775606",
    "HepG2_essential": ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/"
                        "GSE264667_hepg2_raw_singlecell_01.h5ad"),
    "Jurkat_essential": ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE264nnn/GSE264667/suppl/"
                         "GSE264667_jurkat_raw_singlecell_01.h5ad"),
}


class RangeFile:
    """Minimal read-only file object over HTTP range requests, with a small block cache."""

    def __init__(self, url, block=8 * 2**20, max_blocks=64):
        self.url, self.block, self.max_blocks = url, block, max_blocks
        self.pos, self.cache, self.order = 0, {}, []
        r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=120)
        self.size = int(r.headers["Content-Range"].split("/")[1])

    def _block(self, i):
        if i not in self.cache:
            lo, hi = i * self.block, min((i + 1) * self.block, self.size) - 1
            for attempt in range(5):
                r = requests.get(self.url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=300)
                if r.status_code == 206:
                    break
                time.sleep(2 ** attempt)
            r.raise_for_status()
            self.cache[i] = r.content
            self.order.append(i)
            if len(self.order) > self.max_blocks:
                self.cache.pop(self.order.pop(0), None)
        return self.cache[i]

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        out, end = [], min(self.pos + n, self.size)
        while self.pos < end:
            b = self._block(self.pos // self.block)
            off = self.pos % self.block
            take = min(len(b) - off, end - self.pos)
            out.append(b[off:off + take])
            self.pos += take
        return b"".join(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def readable(self):
        return True

    def close(self):
        self.cache.clear()


def open_remote(url):
    if "figshare" in url:
        return RangeFile(url)
    return fsspec.filesystem("http", block_size=8 * 2**20).open(url, "rb", cache_type="readahead")


def read_col(g):
    if isinstance(g, h5py.Group):
        if "categories" in g:
            return pd.Categorical.from_codes(g["codes"][:],
                                             categories=g["categories"][:].astype(str))
    v = g[:]
    return v.astype(str) if v.dtype == object else v


def read_frame(grp, with_index):
    order = list(grp.attrs.get("column-order", []))
    cats = grp["__categories"] if "__categories" in grp else None  # anndata < 0.8 layout
    cols = {}
    for c in order:
        if cats is not None and c in cats and not isinstance(grp[c], h5py.Group):
            cols[c] = pd.Categorical.from_codes(grp[c][:], categories=cats[c][:].astype(str))
        else:
            cols[c] = read_col(grp[c])
    df = pd.DataFrame(cols)
    if with_index:
        df.index = grp[grp.attrs["_index"]][:].astype(str)
    return df


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, url in SCREENS.items():
        if os.path.exists(os.path.join(out_dir, f"{name}.obs.pkl")):
            print(name, "exists"); continue
        t0 = time.time()
        f = open_remote(url)
        with h5py.File(f, "r") as h:
            X = h["X"]
            meta = {"X_kind": "group:" + dict(X.attrs).get("encoding-type", "?")
                    if isinstance(X, h5py.Group) else "dense",
                    "X_shape": list(X.attrs["shape"]) if isinstance(X, h5py.Group)
                    else list(X.shape),
                    "X_dtype": str(X["data"].dtype if isinstance(X, h5py.Group) else X.dtype),
                    "top_keys": list(h.keys()),
                    "layers": list(h["layers"].keys()) if "layers" in h else [],
                    "uns": list(h["uns"].keys()) if "uns" in h else []}
            # barcodes: slow over HTTP, not needed here
            obs = read_frame(h["obs"], with_index=False)
            var = read_frame(h["var"], with_index=True)
        f.close()
        obs.index = pd.RangeIndex(len(obs), name="row")
        obs.to_pickle(os.path.join(out_dir, f"{name}.obs.pkl"))
        var.to_pickle(os.path.join(out_dir, f"{name}.var.pkl"))
        json.dump(meta, open(os.path.join(out_dir, f"{name}.meta.json"), "w"), indent=1)
        print(f"{name}: obs {obs.shape}, var {var.shape}, X {meta['X_kind']} {meta['X_shape']} "
              f"{meta['X_dtype']}, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True, help="where the obs / var pickles go")
    main(ap.parse_args().out_dir)
