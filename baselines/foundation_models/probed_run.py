"""Run one foundation-model inference with the read-only batch probe (batch_probe.py) installed.

  uce, state: the runner file (uce_run_human.py, uce_run_mouse.py or state_transform.py) is loaded
      unchanged and its own main() runs with sys.argv = [runner] + the arguments after `--`, so its
      checksum checks, its seeding (after all imports, exactly as without the probe) and its call
      of the model code are the same as in a direct run.
  tf: calls transcriptformer.cli.main() in the same process with sys.argv = ["transcriptformer"]
      + the arguments after `--`, which is what the `transcriptformer` console script does.

The probe is installed first, at class level. It reads each batch's native embedding without
changing it and stops the run on a non-finite value or a wrong dimension. Expected dimensions:
UCE 1,280, STATE 2,058 (2,048 + 10 dataset dimensions), TranscriptFormer 2,048. The expected
number of rows is n_obs of the runner's --input (uce, state) or of the CLI's --data-file (tf); the
probe's final row count must match it. A direct run without the probe gives the same embedding.

Output: the probe's JSONL file (--probe-out); the model run writes its own outputs.

Run with the repository root on PYTHONPATH, for example (UCE, Shi):
    PYTHONPATH=. python baselines/foundation_models/probed_run.py --method uce \\
        --probe-out runs/uce_shi/batch_probe.jsonl \\
        --runner baselines/foundation_models/uce_run_mouse.py -- \\
        --uce-repo UCE --input runs/uce_shi/prep/uce_input.h5ad --dir runs/uce_shi/uce_out \\
        --seed 42
"""
import argparse, importlib.util, json, os, sys

from baselines.foundation_models import batch_probe as bp

DIMS = {"uce": 1280, "state": 2058, "tf": 2048}


def arg_value(argv, flag):
    for i, x in enumerate(argv):
        if x == flag and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    raise SystemExit(f"FATAL: {flag} not found in passthrough args")


def main():
    if "--" not in sys.argv:
        raise SystemExit("usage: ... -- <passthrough args>")
    cut = sys.argv.index("--")
    own, rest = sys.argv[1:cut], sys.argv[cut + 1:]
    a = argparse.ArgumentParser()
    a.add_argument("--method", required=True, choices=sorted(DIMS))
    a.add_argument("--probe-out", required=True)
    a.add_argument("--runner", default=None)
    a = a.parse_args(own)
    probe = bp.BatchProbe(a.probe_out, DIMS[a.method], a.method)
    meta = {"event": "meta", "method": a.method, "passthrough": rest}
    # Nothing the model code imports later is imported here (no early import of the hooked module
    # or of h5py): the hooks are deferred post-import patches, and the expected row count is read
    # only after the run.
    rows_src = os.path.abspath(arg_value(rest, "--data-file" if a.method == "tf" else "--input"))
    meta["hook"] = {"uce": bp.install_uce, "state": bp.install_state,
                    "tf": bp.install_tf}[a.method](probe)
    if a.method in ("uce", "state"):
        if not a.runner:
            raise SystemExit("FATAL: --runner required for uce / state")
        meta["runner"] = os.path.abspath(a.runner)
    probe._write(meta)
    try:
        if a.method == "tf":
            from transcriptformer.cli import main as tf_main
            sys.argv = ["transcriptformer"] + rest
            rc = tf_main()
            if rc not in (0, None):
                raise SystemExit(rc)
        else:
            spec = importlib.util.spec_from_file_location("runner_module",
                                                          os.path.abspath(a.runner))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            sys.argv = [os.path.abspath(a.runner)] + rest
            mod.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    expected = bp.h5ad_n_obs(rows_src)
    probe.finish(expected)
    print(f"BATCH_PROBE_PASS method={a.method} batches={probe.k} rows={probe.rows} "
          f"zero_rows={probe.zero_rows}", flush=True)


if __name__ == "__main__":
    main()
