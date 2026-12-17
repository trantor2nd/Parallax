"""Generate domain-agnostic synthetic Visual ICL demonstrations (zero LIBERO overlap)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from icml_harness.icl_examples import generate_domain_agnostic_icl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "assets" / "icl_synthetic"))
    ap.add_argument("--tile-size", type=int, default=200)
    args = ap.parse_args()
    out = generate_domain_agnostic_icl(args.out, tile_size=args.tile_size)
    print(f"Generated domain-agnostic Visual ICL examples in {out}")


if __name__ == "__main__":
    main()
