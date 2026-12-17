"""Unified Single-Harness Entry Point Across Benchmarks (LIBERO Single-Arm & RoboTwin Dual-Arm).

Demonstrates that the EXACT SAME `VisualChoiceHarness` (`icml_harness/harness_policy.py`)
drives heterogeneous single-arm and bimanual robot platforms purely through `RobotAdapter` /
`BimanualRobotAdapter` without a single benchmark-specific policy branch.
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", required=True, choices=("libero", "robotwin"))
    args, remaining = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    if args.benchmark == "libero":
        from eval_libero import main as libero_main
        libero_main()
    else:
        from eval_robotwin import main as robotwin_main
        robotwin_main()


if __name__ == "__main__":
    main()
