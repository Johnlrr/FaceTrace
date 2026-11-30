"""Run the four metadata-only baselines on a manifest and report per-generator results.

Either a fixed split column (e.g. the v1 pilot split) or every generator-group fold:

    python scripts/data_metadata_baselines.py --manifest manifests/aiface_pilot_v1.csv \
        --split-column v1_split --out results/audit/metadata_baselines_pilot_v1.csv
    python scripts/data_metadata_baselines.py --manifest manifests/aiface_main.csv \
        --folds --out results/audit/metadata_baselines_main.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.baselines import run_baselines  # noqa: E402
from src.audit.manifest import split_for_fold  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--split-column")
    selection.add_argument("--folds", action="store_true", help="Run every generator-group fold")
    parser.add_argument("--design", help="Only rows of this design (manifest column `design`)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype={"identity": "string"})
    if args.design:
        manifest = manifest[manifest["design"] == args.design]
    runs = []
    if args.split_column:
        data = manifest.assign(split=manifest[args.split_column])
        results, descriptions = run_baselines(data)
        results.insert(0, "fold", "fixed")
        runs.append(results)
        for name, text in descriptions.items():
            print(f"{name:14s} {text}")
    else:
        n_groups = int(manifest["fold_group"].max())  # 6 for the main designs, fewer for jpeg_only
        for fold in range(1, n_groups + 1):
            data = manifest.assign(split=split_for_fold(manifest, fold, n_groups))
            results, _ = run_baselines(data)
            results.insert(0, "fold", fold)
            runs.append(results)
    table = pd.concat(runs, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out, index=False)

    pooled = table[table["generator"] == "ALL"].pivot_table(
        index="baseline", columns="split", values=["auroc", "bacc"], aggfunc="mean"
    )
    print("\nPooled (mean over folds):")
    print(pooled.round(3).to_string())
    test = table[(table["split"] == "test") & (table["generator"] != "ALL")]
    print("\nTest, per generator (AUROC / BAcc):")
    print(test.pivot_table(index="generator", columns="baseline", values=["auroc", "bacc"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
