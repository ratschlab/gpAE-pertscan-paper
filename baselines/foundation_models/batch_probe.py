"""Read-only per-batch check of a foundation model's embeddings during inference.

`probed_run.py` installs it before it starts a model run. Each install_* function wraps one
per-batch return point of the model code at class level, passes the return value through
unchanged and checks the batch's native embedding:

  * UCE (commit 9c416007): model.TransformerModel.forward(src, mask) returns (gene_output,
    embedding); the probe reads the embedding (batch x 1,280). UCE's evaluation loop calls
    model.forward directly, so torch forward hooks would not fire.
  * STATE (arc-state 0.10.2): state.emb.inference.Inference.encode yields (embedding batch x
    2,048, dataset embedding batch x 10); the probe reads their concatenation (2,058 dimensions).
  * TranscriptFormer (0.6.1): transcriptformer.model.model.Transcriptformer.predict_step returns
    a dict per batch; the probe reads out["embeddings"] (batch x 2,048, padding rows removed).

The wrappers never modify the returned objects, draw no random numbers and keep the batching and
the call order. The model module is not imported early: a post-import hook (sys.meta_path)
patches the class when the module is first imported, because importing it advances Python's
`random` state, which must happen after the runner has set its seed, as in an unprobed run.

JSONL rows: start; batch rows at batches 1, 2, 10 and every multiple of 100 (shape, all_finite,
nonzero_rows, rows, cum_rows, utc_unix); end (batches, rows, zero_rows, expected_rows,
rows_match). A non-finite value or a wrong shape in any batch writes a FAIL row and raises
RuntimeError, so the run stops.

This module has no command line; see probed_run.py for the example command.
"""
import functools, importlib.abc, json, os, sys, time
import numpy as np

LOG_AT = (1, 2, 10)


class BatchProbe:
    def __init__(self, path, expected_dim, label):
        path = os.path.abspath(path)   # runners may change directory (UCE runs from its repository)
        if os.path.exists(path):
            raise SystemExit(f"FATAL: probe file {path} exists (never overwrite)")
        self.path, self.dim, self.label = path, int(expected_dim), label
        self.k = 0
        self.rows = 0
        self.zero_rows = 0
        self.t0 = time.time()
        self._write({"event": "start", "label": label, "expected_dim": self.dim,
                     "pid": os.getpid(), "utc_unix": self.t0})

    def _write(self, row):
        with open(self.path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def observe(self, emb):
        """Read-only look at one batch's native embedding (torch tensor or numpy array)."""
        self.k += 1
        if hasattr(emb, "detach"):
            import torch
            t = emb.detach()
            shape = list(t.shape)
            finite = bool(torch.isfinite(t).all().item())
            nz = int((t != 0).any(dim=-1).sum().item()) if t.ndim == 2 else None
            dtype = str(t.dtype)
        else:
            a = np.asarray(emb)
            shape = list(a.shape)
            finite = bool(np.isfinite(a).all())
            nz = int((a != 0).any(axis=-1).sum()) if a.ndim == 2 else None
            dtype = str(a.dtype)
        rows = shape[0] if shape else 0
        self.rows += rows
        self.zero_rows += (rows - nz) if nz is not None else 0
        row = {"event": "batch", "batch": self.k, "shape": shape, "dtype": dtype,
               "all_finite": finite, "nonzero_rows": nz, "rows": rows, "cum_rows": self.rows,
               "utc_unix": time.time()}
        if not finite or len(shape) != 2 or shape[1] != self.dim:
            row["event"] = "FAIL"
            self._write(row)
            raise RuntimeError(f"batch probe FAIL at batch {self.k}: shape {shape} "
                               f"(expected dim {self.dim}), all_finite={finite}")
        if self.k in LOG_AT or self.k % 100 == 0:
            self._write(row)

    def finish(self, expected_rows=None):
        ok = expected_rows is None or self.rows == int(expected_rows)
        self._write({"event": "end", "batches": self.k, "rows": self.rows,
                     "zero_rows": self.zero_rows, "expected_rows": expected_rows,
                     "rows_match": ok, "seconds": round(time.time() - self.t0, 1),
                     "utc_unix": time.time()})
        if not ok:
            raise RuntimeError(f"batch probe rows {self.rows} != expected {expected_rows}")
        if self.k == 0:
            raise RuntimeError("batch probe observed no batches")


def _mark(fn):
    if getattr(fn, "_batch_probe_installed", False):
        raise RuntimeError("batch probe already installed")


class _PostImportHook(importlib.abc.MetaPathFinder):
    """Patch a module right after its own first execution; module code and import order stay
    unchanged."""
    def __init__(self, fullname, on_loaded):
        self.fullname, self.on_loaded, self.fired = fullname, on_loaded, False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.fullname or self.fired:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return spec
        orig_exec, hook = spec.loader.exec_module, self

        def exec_module(module):
            orig_exec(module)
            hook.fired = True
            hook.on_loaded(module)
        spec.loader.exec_module = exec_module   # per-spec loader instance
        return spec


def on_import(fullname, patch):
    if fullname in sys.modules:
        patch(sys.modules[fullname])
        return "patched (module already imported)"
    sys.meta_path.insert(0, _PostImportHook(fullname, patch))
    return "deferred until first natural import"


def install_uce(probe):
    def patch(uce_model):              # model.py of the UCE repository, imported by evaluate.py
        orig = uce_model.TransformerModel.forward
        _mark(orig)

        @functools.wraps(orig)
        def forward(self, src, mask):
            out = orig(self, src, mask)
            probe.observe(out[1])
            return out
        forward._batch_probe_installed = True
        uce_model.TransformerModel.forward = forward
    return "model.TransformerModel.forward: " + on_import("model", patch)


def install_state(probe):
    def patch(mod):
        orig = mod.Inference.encode
        _mark(orig)

        @functools.wraps(orig)
        def encode(self, dataloader, rda=None):
            for emb, ds_emb in orig(self, dataloader, rda):
                probe.observe(np.concatenate([emb, ds_emb], axis=-1)
                              if ds_emb is not None else emb)
                yield emb, ds_emb
        encode._batch_probe_installed = True
        mod.Inference.encode = encode
    return "state.emb.inference.Inference.encode: " + on_import("state.emb.inference", patch)


def install_tf(probe):
    def patch(mod):
        orig = mod.Transcriptformer.predict_step
        _mark(orig)

        @functools.wraps(orig)
        def predict_step(self, batch, batch_idx):
            out = orig(self, batch, batch_idx)
            probe.observe(out["embeddings"])
            return out
        predict_step._batch_probe_installed = True
        mod.Transcriptformer.predict_step = predict_step
    return ("transcriptformer.model.model.Transcriptformer.predict_step: "
            + on_import("transcriptformer.model.model", patch))


def h5ad_n_obs(path):
    import h5py
    with h5py.File(path, "r") as f:
        g = f["obs"]
        idx = g.attrs.get("_index", "_index")
        if isinstance(idx, bytes):
            idx = idx.decode()
        return int(g[idx].shape[0])
