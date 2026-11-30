"""File metadata and pHash of the FFHQ real images, read from the Kaggle copy of FFHQ.

AI-Face's Real/FFHQ archive (89.2 GiB) is the original FFHQ 1024x1024 release; instead of
downloading it, this job reads `rahulbhalley/ffhq-1024x1024` (same 70,000 files, same
total size). Rows use AI-Face's naming (image_id `Real__FFHQ/<n>.png`, identity
`ffhq:<n>`) and the annotation's train/test split, so they join the AI-Face pool directly.

Output (/kaggle/working):
  ffhq_file_metadata.csv.gz   one row per image: AI-Face columns, package/path, metadata, pHash
  ffhq_by_source.csv          one-row summary (format, size, file size)
  result.json
Parameter `limit` (0 = all) reads only the first N images, for a timing run.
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
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))


def one_match(pattern: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


REPO = one_match("src/audit/packages.py").parents[2]
sys.path.insert(0, str(REPO))


def audit_chunk(paths: list[str]) -> list[dict]:
    from src.audit.dedup import phash
    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader

    reader = PackageReader({"ffhq": "/kaggle/input"})
    rows = []
    for path in paths:
        row = {"path": path}
        try:
            data = reader.read("ffhq", path)
            row.update(image_metadata(data, path))
            row["phash"] = format(phash(data), "016x")
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def main() -> dict:
    import pandas as pd

    from src.audit.packages import ffhq_path

    annotations = []
    for split, name in (("train", "train_data.csv"), ("test", "test_data.csv")):
        table = pd.read_csv(one_match(name), encoding="utf-8-sig", usecols=["Image Path", "Target"])
        annotations.append(table.assign(aiface_split=split))
    annotations = pd.concat(annotations, ignore_index=True)
    ffhq = annotations[annotations["Image Path"].str.contains("/Real/FFHQ/", regex=False)].copy()
    ffhq["inner_path"] = ffhq["Image Path"].str.rsplit("/", n=1).str[-1]
    ffhq = ffhq.assign(
        image_id="Real__FFHQ/" + ffhq["inner_path"], archive="Real__FFHQ", family="real", generator="ffhq",
        source_generator="ffhq", label=0, identity="ffhq:" + ffhq["inner_path"].str.removesuffix(".png"),
        package="ffhq", path=ffhq["inner_path"].map(ffhq_path), dataset="aiface",
    ).drop(columns=["Image Path", "Target"])
    print(f"FFHQ rows in AI-Face annotations: {len(ffhq):,}", flush=True)
    limit = int(PARAMETERS.get("limit", 0))
    if limit:
        ffhq = ffhq.sort_values("inner_path").head(limit)

    paths = ffhq["path"].tolist()
    chunks = [paths[i : i + 250] for i in range(0, len(paths), 250)]
    rows: list[dict] = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for chunk in pool.map(audit_chunk, chunks):
            rows.extend(chunk)
            rate = len(rows) / (time.time() - start)
            if len(rows) % 5000 < 250:
                print(f"{len(rows):,}/{len(paths):,}  {rate:,.1f}/s  ETA {(len(paths) - len(rows)) / rate / 60:.1f} min",
                      flush=True)
    table = ffhq.merge(pd.DataFrame(rows), on="path", how="left", validate="one_to_one")
    table.to_csv(OUT / "ffhq_file_metadata.csv.gz", index=False)
    errors = int(table["error"].notna().sum()) if "error" in table else 0
    size = (table["width"].astype("Int64").astype(str) + "x" + table["height"].astype("Int64").astype(str))
    summary = pd.DataFrame([{
        "family": "real", "generator": "ffhq", "label": 0, "images": len(table),
        "format": "; ".join(f"{k} {v:.1%}" for k, v in table["true_format"].value_counts(normalize=True).head(3).items()),
        "size": "; ".join(f"{k} {v:.1%}" for k, v in size.value_counts(normalize=True).head(3).items()),
        "median_kib": table["file_bytes"].median() / 1024,
        "median_bytes_per_pixel": table["bytes_per_pixel"].median(),
        "exif": table["has_exif"].mean(),
        "png_text": float((table["png_text_chunks"].fillna(0) > 0).mean()),
    }])
    summary.to_csv(OUT / "ffhq_by_source.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    return {"images": len(table), "read_errors": errors, "seconds": round(time.time() - start, 1),
            "images_per_second": round(len(table) / (time.time() - start), 1), "cpus": os.cpu_count()}


if __name__ == "__main__":
    try:
        outcome = main()
    except Exception:  # noqa: BLE001 - keep the kernel COMPLETE so outputs can be fetched
        outcome = {"error": traceback.format_exc()}
        print(outcome["error"], flush=True)
    (OUT / "result.json").write_text(json.dumps(outcome, indent=2, default=str) + "\n", encoding="utf-8")
