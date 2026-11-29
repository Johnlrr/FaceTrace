"""Perceptual-hash near duplicates inside a manifest, and between it and other datasets.

    python scripts/data_dedup.py --manifest manifests/aiface_main.csv \
        --raw .work/kaggle/aiface_raw --pilot data/aiface_pilot \
        [--other deepfakeface=outputs/audit/deepfakeface_files.csv.gz ...] --out results/audit

Writes <out>/dedup_summary.csv (committed) and the full pair list to
outputs/audit/<out folder name>/dedup_pairs.csv (can be large, not committed). The summary
counts pairs by source pair and says whether a pair crosses fold groups or datasets.
Hashes of the manifest are cached in outputs/audit/<manifest stem>_phash.csv.gz.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.dedup import near_duplicates, phash  # noqa: E402
from src.audit.packages import PackageReader  # noqa: E402

ROOTS: dict[str, str] = {}


def _hash_chunk(items: list[tuple[str, str]]) -> list[str]:
    reader = PackageReader(ROOTS, cache_dir=ROOTS.get("cache"))
    try:
        return [format(phash(reader.read(package, path)), "016x") for package, path in items]
    finally:
        reader.close()


def _init(roots: dict[str, str]) -> None:
    ROOTS.update(roots)


def manifest_hashes(manifest: pd.DataFrame, roots: dict[str, str], cache: Path, workers: int) -> pd.DataFrame:
    if cache.exists():
        cached = pd.read_csv(cache, dtype={"phash": "string"})
        if set(cached["image_id"]) == set(manifest["image_id"]):
            return manifest.merge(cached[["image_id", "phash"]], on="image_id")
    items = list(zip(manifest["package"], manifest["path"], strict=True))
    chunks = [items[i : i + 1000] for i in range(0, len(items), 1000)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(roots,)) as pool:
        hashes = [value for chunk in pool.map(_hash_chunk, chunks) for value in chunk]
    table = manifest.assign(phash=hashes)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table[["image_id", "phash"]].to_csv(cache, index=False)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--pilot-cache", default=str(REPO_ROOT / "data/aiface_pilot/unpacked"))
    parser.add_argument("--other", action="append", default=[], metavar="NAME=FILES_CSV",
                        help="Audit table of another dataset with image_id, source, label, phash")
    parser.add_argument("--max-distance", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest, dtype={"identity": "string"})
    roots = {"raw": args.raw, "pilot": args.pilot, "cache": args.pilot_cache}
    cache = REPO_ROOT / "outputs/audit" / f"{args.manifest.stem}_phash.csv.gz"
    main_table = manifest_hashes(manifest, roots, cache, args.workers)
    main_table = main_table.assign(dataset="aiface", source=main_table["generator"])

    tables = [main_table[["image_id", "dataset", "source", "label", "fold_group", "phash"]]]
    for spec in args.other:
        name, path = spec.split("=", 1)
        other = pd.read_csv(path, dtype={"phash": "string"}, low_memory=False).dropna(subset=["phash"])
        tables.append(other.assign(dataset=name, fold_group=pd.NA)[
            ["image_id", "dataset", "source", "label", "fold_group", "phash"]])
    everything = pd.concat(tables, ignore_index=True)

    pairs = near_duplicates(everything, everything, max_distance=args.max_distance)
    pairs = pairs[pairs["image_id_left"] < pairs["image_id_right"]]
    info = everything.set_index("image_id")
    for side in ("left", "right"):
        for column in ("dataset", "source", "label", "fold_group"):
            pairs[f"{column}_{side}"] = pairs[f"image_id_{side}"].map(info[column])
    both_grouped = pairs["fold_group_left"].notna() & pairs["fold_group_right"].notna()
    pairs["crosses_fold_groups"] = both_grouped & (pairs["fold_group_left"] != pairs["fold_group_right"])
    pairs["crosses_datasets"] = pairs["dataset_left"] != pairs["dataset_right"]

    args.out.mkdir(parents=True, exist_ok=True)
    pairs_dir = REPO_ROOT / "outputs/audit" / args.out.name
    pairs_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(pairs_dir / "dedup_pairs.csv", index=False)
    summary = (
        pairs.groupby(["dataset_left", "source_left", "dataset_right", "source_right",
                       "crosses_fold_groups", "crosses_datasets"])
        .size().rename("pairs").reset_index().sort_values("pairs", ascending=False)
    )
    summary.to_csv(args.out / "dedup_summary.csv", index=False)
    print(f"images hashed: {len(everything):,}; pairs within {args.max_distance} bits: {len(pairs):,}")
    print(f"pairs crossing fold groups: {int(pairs['crosses_fold_groups'].sum())}; "
          f"pairs crossing datasets: {int(pairs['crosses_datasets'].sum())}")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
