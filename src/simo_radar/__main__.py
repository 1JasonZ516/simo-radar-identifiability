"""Run the data-independent CPU demonstration."""

import argparse
import json
from pathlib import Path

from .synthetic import quick_start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4127, help="Nonnegative NumPy RNG seed.")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON summary.")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    report = json.dumps(quick_start(args.seed), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
