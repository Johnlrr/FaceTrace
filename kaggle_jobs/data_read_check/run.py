"""Read and decode every image of the given manifests on Kaggle; compare stored metadata.

Parameter `manifests` (default: main manifest) lists manifest files under manifests/.
Images shared by several manifests are read once. Rows are read in archive order
(PackageReader.reading_order) by several processes: random access on Kaggle inputs is slow.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
ROOTS = {"raw": "/kaggle/input", "pilot": "/kaggle/input", "ffhq": "/kaggle/input"}
CHECKED = ("true_format", "width", "height", "file_bytes")


def one_match(pattern: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


REPO = one_match("src/audit/packages.py").parents[2]
sys.path.insert(0, str(REPO))


def check_chunk(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    import io

    from PIL import Image

    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader

    reader = PackageReader(ROOTS, cache_dir="/kaggle/tmp/pilot")
    errors, mismatches = [], []
    for row in rows:
        try:
            data = reader.read(row["package"], row["path"])
            measured = image_metadata(data, row["path"])
            with Image.open(io.BytesIO(data)) as image:
                image.convert("RGB").load()
            for column in CHECKED:
                if str(measured[column]) != str(row[column]):
                    mismatches.append({"image_id": row["image_id"], "column": column,
                                       "manifest": row[column], "measured": measured[column]})
        except Exception as exc:  # noqa: BLE001
            errors.append({"image_id": row["image_id"], "error": f"{type(exc).__name__}: {exc}"})
    reader.close()
    return errors, mismatches


def main() -> dict:
    import pandas as pd

    from src.audit.packages import PackageReader

    names = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}")).get("manifests", ["aiface_main.csv"])
    manifest = pd.concat(
        [pd.read_csv(REPO / "manifests" / name, dtype={"identity": "string"}) for name in names], ignore_index=True
    ).drop_duplicates("image_id")
    reader = PackageReader(ROOTS)
    ordered = reader.reading_order(manifest)
    reader.close()
    columns = ["image_id", "package", "path", *CHECKED]
    chunks = []
    for _, group in ordered.groupby("archive_file", sort=False):
        records = group[columns].to_dict("records")
        chunks.extend(records[i : i + 1000] for i in range(0, len(records), 1000))
    print(f"{len(manifest):,} images from {names}; {len(chunks)} chunks", flush=True)

    errors, mismatches, done, start = [], [], 0, time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for chunk_errors, chunk_mismatches in pool.map(check_chunk, chunks):
            errors += chunk_errors
            mismatches += chunk_mismatches
            done += 1
            if done % 5 == 0 or done == len(chunks):
                rate = done / (time.time() - start)
                print(f"{done}/{len(chunks)} chunks  ETA {(len(chunks) - done) / rate / 60:.1f} min", flush=True)
    pd.DataFrame(mismatches + errors).to_csv(OUT / "mismatches.csv", index=False)
    return {
        "manifests": names,
        "images": len(manifest),
        "read_errors": len(errors),
        "metadata_mismatches": len(mismatches),
        "by_package": manifest["package"].value_counts().to_dict(),
        "seconds": round(time.time() - start, 1),
        "cpus": os.cpu_count(),
    }


if __name__ == "__main__":
    try:
        result = main()
    except Exception:  # noqa: BLE001 - keep the kernel COMPLETE so outputs can be fetched
        result = {"error": traceback.format_exc()}
        print(result["error"], flush=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "error"}, indent=2, default=str))
