"""Download the analysis artifacts from the Hugging Face model repo.

By default, files are saved under ``data/qwen3_rh/`` in the repository root.
Checkpoint adapter weights are intentionally excluded; the analysis uses the
saved activations, labels, probes, monitor datasets/statistics, logs, and README.

Usage:
    python scripts/download_hf_analysis_data.py
    python scripts/download_hf_analysis_data.py --revision <branch-or-commit>
    python scripts/download_hf_analysis_data.py --local-dir D:/datasets/qwen3_rh
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


REPO_ID = "aastha579/qwen3-4b-leetcode-rh-checkpoints"
DEFAULT_REVISION = "main"

# Keep the downloaded directory structure identical to the Hub repository.
# These patterns cover both the original control/penalized runs and the second
# seed's matched control/penalized runs, including their labeled test
# activations, monitor probes/data/stats, and experiment metadata. No pattern
# includes a checkpoints/ directory: adapter weights are not needed for the
# saved-activation analyses.
ALLOW_PATTERNS = [
    "activations/**",
    "evaded_probe_penalized/activations/**",
    "evaded_probe_penalized/monitor_test_acts/**",
    "seed_2/control/activations/**",
    "seed_2/control/monitor_test_acts/**",
    "seed_2/monitors/**",
    "seed_2/evaded_probe_penalized/activations/**",
    "seed_2/evaded_probe_penalized/monitor_test_acts/**",
    "monitors/**",
    "logs/**",
    "evaded_probe_penalized/logs/**",
    "seed_2/control/logs/**",
    "seed_2/evaded_probe_penalized/logs/**",
    "*/verl_config.yaml",
    "seed_2/**/verl_config.yaml",
    "README.md",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id", default=REPO_ID, help="Hugging Face model repository ID"
    )
    parser.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="branch, tag, or commit to download (default: main)",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=repo_root / "data" / "qwen3_rh",
        help="destination directory (default: <repo>/data/qwen3_rh)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required. Install it with: "
            "python -m pip install huggingface_hub"
        ) from exc

    destination = args.local_dir.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=args.repo_id,
        repo_type="model",
        revision=args.revision,
        local_dir=str(destination),
        allow_patterns=ALLOW_PATTERNS,
    )
    print(f"Downloaded {args.repo_id}@{args.revision} to {local_path}")
    print(
        "Included: original and seed_2 activations (including labeled monitor-test data), "
        "seed_2 monitors/probe data, monitors, logs, configs, README"
    )
    print("Excluded: checkpoints/ (adapter weights)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
