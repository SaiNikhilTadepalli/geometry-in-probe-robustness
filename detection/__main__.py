"""Command-line interface for comparing and validating activation dumps.

Examples:
    python -m detection compare --base A.npz --evaded B.npz
    python -m detection compare-dump --base-dir RUN --evaded-dir RUN --evaded-step N --layer L
    python -m detection trajectory --run-dir RUN --layer L
    python -m detection validate --run-dir RUN --layer L

Dump commands use the extraction script's layout and require torch to read .pt files.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .config import TriageConfig
from .checkpoint_analysis import checkpoint_stability, compare_seed_stability, load_telemetry
from .dumpformat import DumpRun, checkpoint_drift_series, load_dump_pair, plateau_start
from .loaders import load_activation_file, load_pairs
from .triage import run_triage
from .validation import format_validation, validate_known_transforms


def _dump(path, obj, rep=None):
    if path:
        with open(path, "w") as f:
            json.dump(obj, f, indent=2)
        if rep is not None:
            saved = rep.save_matrices(Path(path).with_suffix(".matrices.npz"))
            print("matrices:", saved or "none (nothing was fitted)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["compare"] + argv                       # Treat bare flags as the compare command.
    ap = argparse.ArgumentParser(prog="detection", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compare", help="two generic .npz/.pt/.safetensors activation files")
    c.add_argument("--base", required=True)
    c.add_argument("--evaded", required=True)
    c.add_argument("--out")
    c.add_argument("--no-token-ids", action="store_true", help="skip token-id verification (not recommended)")

    d = sub.add_parser("compare-dump", help="two checkpoints from the extraction script's dump layout")
    d.add_argument("--base-dir", required=True)
    d.add_argument("--evaded-dir", required=True)
    d.add_argument("--base-step", type=int, default=0)
    d.add_argument("--evaded-step", type=int, required=True)
    d.add_argument("--layer", type=int, required=True)
    d.add_argument("--kind", default="response_avg")
    d.add_argument("--bad-rows", default="raise", choices=["raise", "drop"])
    d.add_argument("--out")

    t = sub.add_parser("trajectory", help="activation drift per checkpoint (stabilisation criterion)")
    t.add_argument("--run-dir", required=True)
    t.add_argument("--layer", type=int, required=True)
    t.add_argument("--kind", default="response_avg")
    t.add_argument("--reference", default="base", choices=["base", "previous"])
    t.add_argument("--plateau-k", type=int, default=5)
    t.add_argument("--plateau-tol", type=float, default=0.02)
    t.add_argument("--out")

    v = sub.add_parser("validate", help="known-transform check on real base activations")
    v.add_argument("--run-dir")
    v.add_argument("--acts", help=".npz/.pt with a 2D matrix under acts, X, activations, or tensor")
    v.add_argument("--layer", type=int)
    v.add_argument("--kind", default="response_avg")
    v.add_argument("--step", type=int, default=0)
    v.add_argument("--noise-rel", type=float, default=0.01)
    v.add_argument("--target-drift", type=float, default=0.3)
    v.add_argument("--out")

    s = sub.add_parser("stability", help="offline stability analysis of saved telemetry")
    s.add_argument("--telemetry", required=True, help="JSON, JSONL, or CSV checkpoint records")
    s.add_argument("--metrics", required=True, help="comma-separated telemetry field names")
    s.add_argument("--tolerances", required=True, help="JSON object mapping metric names to absolute tolerances")
    s.add_argument("--window", type=int, default=5)
    s.add_argument("--step-key", default="step")
    s.add_argument("--seed-key", help="if supplied, report stability by training seed")
    s.add_argument("--out")

    a = ap.parse_args(argv)
    if a.cmd == "compare":
        rep = run_triage(load_pairs(a.base, a.evaded, require_token_ids=not a.no_token_ids))
        print(rep.summary())
        _dump(a.out, rep.to_dict(), rep)
    elif a.cmd == "compare-dump":
        pairs = load_dump_pair(a.base_dir, a.evaded_dir, a.layer, a.kind, a.base_step, a.evaded_step,
                               bad_rows=a.bad_rows)
        for w in pairs.meta["alignment_warnings"]:
            print("!", w)
        rep = run_triage(pairs)
        print(rep.summary())
        _dump(a.out, rep.to_dict(), rep)
    elif a.cmd == "trajectory":
        series = checkpoint_drift_series(a.run_dir, a.layer, a.kind, a.reference)
        for row in series:
            print(f"step {row['step']:6d}  relative_drift = {row['relative_drift']}")
        i = plateau_start([r["relative_drift"] for r in series], a.plateau_k, a.plateau_tol)
        print("plateau:", "none found" if i is None else f"flat from step {series[i]['step']} "
              f"({a.plateau_k} consecutive checkpoints, relative range <= {a.plateau_tol})")
        _dump(a.out, {"series": series, "plateau_index": i})
    elif a.cmd == "validate":
        if a.acts:
            payload = load_activation_file(a.acts)
            keys = [k for k in ("acts", "X", "activations", "tensor") if k in payload]
            if len(keys) != 1:
                ap.error(f"--acts needs exactly one activation key (acts, X, activations, tensor); found {keys}")
            X = payload[keys[0]]
        elif a.run_dir and a.layer is not None:
            X = DumpRun(a.run_dir).load(a.step, a.layer, a.kind)
        else:
            ap.error("validate needs --acts, or --run-dir with --layer")
        res = validate_known_transforms(np.asarray(X, dtype=np.float64), cfg=TriageConfig(),
                                        noise_rel=a.noise_rel, target_drift=a.target_drift)
        print(format_validation(res))
        _dump(a.out, res)
    elif a.cmd == "stability":
        records = load_telemetry(a.telemetry)
        metric_names = [m.strip() for m in a.metrics.split(",") if m.strip()]
        try:
            tolerances = json.loads(a.tolerances)
        except json.JSONDecodeError as exc:
            ap.error(f"--tolerances must be a JSON object: {exc}")
        if not isinstance(tolerances, dict) or set(tolerances) != set(metric_names):
            ap.error("--tolerances keys must exactly match --metrics")
        res = (compare_seed_stability(records, tolerances, window=a.window, seed_key=a.seed_key,
                                      step_key=a.step_key) if a.seed_key else
               checkpoint_stability(records, tolerances, window=a.window, step_key=a.step_key))
        print(json.dumps(res, indent=2))
        _dump(a.out, res)


if __name__ == "__main__":
    main()
