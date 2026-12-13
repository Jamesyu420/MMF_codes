#!/usr/bin/env python3
"""Run MacSGP's published synchronized K-selection protocol on matched mouse-brain inputs.

Supports both the primary published ceiling (--k-max 8, Table 1 / Tables S2-S3)
and the common-cap sensitivity check (--k-max 3, Supplement Appendix C.2).
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO / "outputs" / "mouse_brain" / "macsgp"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("Visium_1", "Visium_2"), required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing prepared Visium_1.npz and Visium_2.npz",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--k-max",
        type=int,
        default=8,
        help="Per-type rank ceiling (8 for primary head-to-head; 3 for Appendix C.2 sensitivity)",
    )
    parser.add_argument(
        "--macsgp-python",
        type=Path,
        default=Path(os.environ.get("MACSGP_PYTHON", sys.executable)),
        help="Python executable for the MacSGP environment (default: $MACSGP_PYTHON or current python)",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Check input and print the command without running")
    args = parser.parse_args()

    inp = args.data_dir / f"{args.section}.npz"
    if not inp.is_file():
        parser.error(f"Missing input {inp}")

    destination = args.output_dir / args.section
    command = [
        str(args.macsgp_python),
        str(REPO / "utils" / "baselines" / "run_macsgp.py"),
        "--input", str(inp),
        "--output", str(destination),
        "--mode", "auto_k_sync",
        "--k-max", str(args.k_max),
        "--deconv-steps", "10000",
        "--sgp-steps", "3000",
        "--n-repeats", "5",
        "--holdout-ratio", "0.10",
        "--alpha", "0.05",
        "--stab-thresh", "0.8",
        "--rel-gain-thresh", "0.001",
        "--exclude-types", "UnknownLowQ",
        "--exclude-policy", "forbidden_from_start",
        "--seed", str(args.seed),
        "--concurrency", str(args.concurrency),
        "--device", args.device,
    ]
    if args.verbose:
        command.append("--verbose")

    if args.dry_run:
        print(" ".join(shlex.quote(word) for word in command))
        return

    if (destination / "final.npz").exists() or (destination / "run_manifest.json").exists():
        parser.error(f"{destination} already contains fit outputs; specify an empty --output-dir to rerun")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
