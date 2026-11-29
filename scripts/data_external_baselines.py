"""Metadata-only baselines on an external dataset audited by a Kaggle job.

Each AI source is one "generator" and gets its own group; real images are spread over the
same number of groups by identity hash (or image id when there is no identity). Fold k
tests group k, validates on group k+1, trains on the rest, as for AI-Face.

    python scripts/data_external_baselines.py \
        --files outputs/audit/deepfakeface_files.csv.gz \
        --out results/audit/deepfakeface/metadata_baselines.csv

DeepFakeFace builds every AI image from a wiki photo, and the three AI sources share the
same people, so identities cannot be kept apart across sources. Metadata baselines do not
see faces, so this does not affect them; detectors on pixels need a different split.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.baselines import run_baselines  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=Path, required=True, help="Audit table with source, label and metadata")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    table = pd.read_csv(args.files, dtype={"identity": "string", "phash": "string"}, low_memory=False)
    if "error" in table:
        table = table[table["error"].isna()]
    fake_sources = sorted(table.loc[table["label"] == 1, "source"].unique())
    n_groups = len(fake_sources)
    group_of_source = {source: index + 1 for index, source in enumerate(fake_sources)}
    keys = table["identity"].fillna(table["image_id"]) if "identity" in table else table["image_id"]
    hashed = keys.map(lambda key: int(hashlib.sha256(str(key).encode()).hexdigest(), 16) % n_groups + 1)
    table["group"] = table["source"].map(group_of_source).where(table["label"] == 1, hashed)
    table["generator"] = table["source"]

    results = []
    for fold in range(1, n_groups + 1):
        roles = {fold: "test", fold % n_groups + 1: "val"}
        split = table["group"].map(lambda group, roles=roles: roles.get(group, "train"))
        frame, descriptions = run_baselines(table.assign(split=split))
        frame.insert(0, "fold", fold)
        results.append(frame)
        print(f"fold {fold}: test={fake_sources[fold - 1]}")
        for name, text in descriptions.items():
            print(f"  {name:13s}  {text}")
    results = pd.concat(results, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(args.out, index=False)
    test = results[(results["split"] == "test") & (results["generator"] != "ALL")]
    print("\nTest, per AI source (AUROC / BAcc):")
    print(test.pivot_table(index="generator", columns="baseline", values=["auroc", "bacc"]).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
