"""Merge statistics and operating-point cell tables into `results/swap/swap_cells.csv`.

Usage:
  python scripts/operating_merge.py \
      --stats results/swap/stats_cells.csv \
      --operating results/operating/operating_cells.csv \
      --out results/swap/swap_cells.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.operating import SWAP_CELL_COLUMNS, merge_swap_tables  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(
    *,
    stats_path: Path,
    operating_path: Path,
    out_path: Path,
    report_path: Path | None = None,
) -> dict:
    stats_df = pd.read_csv(stats_path)
    operating_df = pd.read_csv(operating_path)
    merged = merge_swap_tables(stats_df, operating_df)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)

    summary = {
        "rows": int(len(merged)),
        "columns": list(SWAP_CELL_COLUMNS),
        "heads": sorted(merged["head"].unique().tolist()),
        "factors": sorted(merged["factor"].unique().tolist()),
        "cells": sorted(merged["cell"].unique().tolist()),
        "real_sources": sorted(merged["real_source"].unique().tolist()),
        "fold_groups": sorted(int(g) for g in merged["fold_group"].unique().tolist()),
        "inputs": {
            "stats": {"path": str(stats_path), "sha256": _sha256(stats_path)},
            "operating": {"path": str(operating_path), "sha256": _sha256(operating_path)},
        },
        "output": {"path": str(out_path), "sha256": _sha256(out_path)},
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Linh's stats table and Nguyen's operating table.")
    parser.add_argument("--stats", type=Path, required=True, help="Path to stats cell CSV")
    parser.add_argument("--operating", type=Path, required=True, help="Path to operating cell CSV")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/swap/swap_cells.csv")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON merge report path")
    args = parser.parse_args()
    summary = run(
        stats_path=args.stats,
        operating_path=args.operating,
        out_path=args.out,
        report_path=args.report,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
