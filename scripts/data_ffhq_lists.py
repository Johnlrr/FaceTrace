"""Draw the two fixed FFHQ lists used by FaceTrace v2 (never for training).

- preregistered: 1,000 images, seed 0, drawn from all 70,000 file names in sorted order;
- development: 300 images, seed 2, drawn from the remaining 69,000.

The lists hold file names only (paths inside `rahulbhalley/ffhq-1024x1024`, which match
the AI-Face FFHQ folder). The script checks that the lists are disjoint and that no image
of one list is a near-duplicate (pHash within 2 bits) of an image of the other.

Run:
    .venv/bin/python scripts/data_ffhq_lists.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.dedup import near_duplicates  # noqa: E402

LISTS = (("ffhq_prereg", 1000, 0), ("ffhq_dev", 300, 2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ffhq-metadata", type=Path, default=REPO_ROOT / "outputs/audit/ffhq_file_metadata.csv.gz")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "manifests")
    args = parser.parse_args()

    table = pd.read_csv(args.ffhq_metadata, dtype={"phash": "string"}, low_memory=False)
    table = table[["image_id", "path", "width", "height", "true_format", "phash"]].sort_values("image_id")
    if len(table) != 70000 or table["image_id"].duplicated().any():
        raise SystemExit(f"expected 70,000 unique FFHQ files, found {len(table):,}")

    remaining = table.reset_index(drop=True)
    drawn = {}
    for name, size, seed in LISTS:
        pick = np.random.default_rng(seed).choice(len(remaining), size=size, replace=False)
        drawn[name] = remaining.iloc[np.sort(pick)].reset_index(drop=True)
        remaining = remaining.drop(index=pick).reset_index(drop=True)

    prereg, dev = drawn["ffhq_prereg"], drawn["ffhq_dev"]
    if set(prereg["image_id"]) & set(dev["image_id"]):
        raise SystemExit("lists overlap")
    cross = near_duplicates(prereg[["image_id", "phash"]], dev[["image_id", "phash"]])
    if len(cross):
        raise SystemExit(f"near-duplicate pairs across the two lists: {len(cross)}")

    for name, frame in drawn.items():
        path = args.out_dir / f"{name}.csv"
        frame.drop(columns=["phash"]).to_csv(path, index=False)
        print(f"{name}: {len(frame):,} images -> {path}")
    print("lists are disjoint; no near-duplicate pair across them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
