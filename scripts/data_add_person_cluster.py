"""Add the `person_cluster` column to an existing main manifest.

`data_build_manifest.py` joins real people that share a near-identical photo (pHash
within 2 bits) into one key, assigns fold groups from that key, and (before this fix)
dropped it. Bootstrap must resample by that key, not by `identity`, or it splits images
that were merged. This script rebuilds the key from the cached pHashes of all IMDB-WIKI
real images, checks that it reproduces every real image's `fold_group`, and writes it.

Key per row:
- real IMDB-WIKI image: the merged person key;
- AI image with an `identity` (StableDiffusion1.5, StableDiffusion_Inpainting): `identity`;
- any other AI image: its `image_id` (one image, one cluster).

Run:
    .venv/bin/python scripts/data_add_person_cluster.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.aiface import identity_key  # noqa: E402
from src.audit.dedup import merge_linked_keys, near_duplicates  # noqa: E402


def _identity_group():
    spec = importlib.util.spec_from_file_location("build", REPO_ROOT / "scripts/data_build_manifest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.identity_group


def merged_real_keys(phash_cache: Path) -> pd.Series:
    cache = pd.read_csv(phash_cache, dtype={"phash": "string"})
    reals = cache[cache["image_id"].str.startswith("Real__imdb_wiki/")].drop_duplicates("image_id")
    identity = pd.Series([identity_key("imdb_wiki", i) for i in reals["image_id"]], index=reals["image_id"])
    keys = identity.fillna(pd.Series(reals["image_id"].to_numpy(), index=reals["image_id"]))
    pairs = near_duplicates(reals[["image_id", "phash"]], reals[["image_id", "phash"]])
    pairs = pairs[pairs["image_id_left"] < pairs["image_id_right"]]
    return merge_linked_keys(keys, pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "manifests/aiface_main.csv")
    parser.add_argument("--phash-cache", type=Path, default=REPO_ROOT / "outputs/audit/aiface_real_phash.csv.gz")
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype={"identity": "string"}, keep_default_na=True)
    manifest = manifest.drop(columns=["person_cluster"], errors="ignore")
    merged = merged_real_keys(args.phash_cache)
    identity_group = _identity_group()

    real = manifest["label"] == 0
    cluster = pd.Series(pd.NA, index=manifest.index, dtype="string")
    cluster[real] = manifest.loc[real, "image_id"].map(merged)
    cluster[~real] = manifest.loc[~real, "identity"].fillna(manifest.loc[~real, "image_id"])
    if cluster.isna().any():
        raise SystemExit(f"rows without a cluster key: {int(cluster.isna().sum())}")

    regrouped = cluster[real].map(identity_group)
    mismatched = int((regrouped != manifest.loc[real, "fold_group"]).sum())
    if mismatched:
        raise SystemExit(f"cluster key does not reproduce fold_group for {mismatched} real images")
    spanning = int(manifest.assign(c=cluster).groupby("c")["fold_group"].nunique().gt(1).sum())
    if spanning:
        raise SystemExit(f"clusters spanning more than one fold group: {spanning}")

    position = manifest.columns.get_loc("identity") + 1
    manifest.insert(position, "person_cluster", cluster)
    manifest.to_csv(args.manifest, index=False)

    reals = manifest[real]
    multi = reals.groupby("person_cluster")["identity"].nunique().gt(1).sum()
    print(f"real images: {len(reals):,}; identities: {reals['identity'].nunique():,}; "
          f"person clusters: {reals['person_cluster'].nunique():,}; clusters joining >1 identity: {multi}")
    print(f"fold_group reproduced for all real images; wrote {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
