"""Print a /predict request body built from one engine of an official C-MAPSS test file.

Example:
    uv run python scripts/request_from_test_set.py --unit 1 \
        | curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d @-
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vns.data import load_subset
from vns.inference import INPUT_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--unit", type=int, default=1)
    args = parser.parse_args()
    subset = load_subset(args.data_dir, args.subset)
    rows = subset.test[subset.test["unit"] == args.unit]
    if rows.empty:
        raise SystemExit(f"unit {args.unit} not found in test_{args.subset}.txt")
    cycles = [{c: float(r[c]) for c in INPUT_COLUMNS} for _, r in rows.iterrows()]
    print(json.dumps({"cycles": cycles}))


if __name__ == "__main__":
    main()
