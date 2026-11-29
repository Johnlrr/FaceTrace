"""Audit ArtiFact file metadata and run the metadata-only baselines (negative control).

Layout discovered at run time: one folder per source, each with a metadata.csv
(image_path, target, ...). target 0 is real, anything else is AI-generated.
Sources are assigned to 3 groups; fold k tests group k, validates on group k+1.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path("/kaggle/working")
PER_SOURCE = 2000
FULL_SOURCES = ("palette", "taming")  # read every image: candidates for overlap with AI-Face
SEED = 42


def one_match(pattern: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


REPO = one_match("src/audit/packages.py").parents[2]
sys.path.insert(0, str(REPO))


def audit_chunk(job: tuple[str, str, list[tuple[str, int]]]) -> list[dict]:
    from src.audit.dedup import phash
    from src.audit.metadata import image_metadata

    root, source, items = job
    rows = []
    for relative, target in items:
        row = {"image_id": f"artifact/{source}/{relative}", "source": source, "target": target,
               "label": 0 if target == 0 else 1}
        try:
            path = Path(root) / source / relative
            data = (path if path.is_file() else Path(root) / relative).read_bytes()
            row.update(image_metadata(data, relative))
            row["phash"] = format(phash(data), "016x")
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def group_of(source: str, groups: int = 3) -> int:
    return int(hashlib.sha256(source.encode()).hexdigest(), 16) % groups + 1


def main() -> dict:
    import pandas as pd

    from src.audit.baselines import run_baselines

    metadata_files = sorted(glob.glob("/kaggle/input/**/metadata.csv", recursive=True))
    root = Path(metadata_files[0]).parents[1]
    print("root:", root, "metadata files:", len(metadata_files), flush=True)
    first = pd.read_csv(metadata_files[0], nrows=3)
    print("columns:", list(first.columns), "\n", first.to_string(), flush=True)

    jobs, counts = [], {}
    for path in metadata_files:
        source = Path(path).parent.name
        table = pd.read_csv(path)
        counts[source] = {"images": len(table), "targets": table["target"].value_counts().to_dict()}
        if not any(key in source.lower() for key in FULL_SOURCES):
            table = table.sample(n=min(PER_SOURCE, len(table)), random_state=SEED)
        items = list(zip(table["image_path"].astype(str), table["target"].astype(int), strict=True))
        jobs.extend((str(root), source, items[i : i + 500]) for i in range(0, len(items), 500))
    print(json.dumps(counts, indent=1), flush=True)

    rows: list[dict] = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for chunk in pool.map(audit_chunk, jobs):
            rows.extend(chunk)
    files = pd.DataFrame(rows)
    files.to_csv(OUT / "artifact_files.csv.gz", index=False)
    print(f"audited {len(files):,} images in {time.time() - start:.0f}s", flush=True)

    ok = files[files.get("error", pd.Series(index=files.index, dtype=object)).isna()].copy()
    ok["size_text"] = ok["width"].astype("Int64").astype(str) + "x" + ok["height"].astype("Int64").astype(str)

    def top(series):
        shares = series.dropna().astype(str).value_counts(normalize=True)
        return "; ".join(f"{k} {v:.1%}" for k, v in shares.head(3).items())

    summary = ok.groupby(["source", "label"]).agg(
        images=("image_id", "size"), format=("true_format", top), extension=("extension", top),
        size=("size_text", top), median_kib=("file_bytes", lambda s: s.median() / 1024),
        jpeg_quality=("jpeg_quality", top), exif=("has_exif", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "artifact_by_source.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    # Metadata baselines, source-held-out (each source is one "generator").
    data = ok.assign(generator=ok["source"], group=ok["source"].map(group_of))
    results = []
    for fold in (1, 2, 3):
        val_group = fold % 3 + 1
        split = data["group"].map(lambda g: "test" if g == fold else "val" if g == val_group else "train")
        table, _ = run_baselines(data.assign(split=split))
        table.insert(0, "fold", fold)
        results.append(table)
    baselines = pd.concat(results, ignore_index=True)
    baselines.round(4).to_csv(OUT / "artifact_baselines.csv", index=False)
    pooled = baselines[(baselines["generator"] == "ALL") & (baselines["split"] == "test")]
    print(pooled.groupby("baseline")[["auroc", "bacc"]].mean().round(3).to_string(), flush=True)
    return {
        "sources": len(counts),
        "images_audited": len(files),
        "read_errors": int(len(files) - len(ok)),
        "test_auroc_mean": pooled.groupby("baseline")["auroc"].mean().round(4).to_dict(),
        "test_bacc_mean": pooled.groupby("baseline")["bacc"].mean().round(4).to_dict(),
    }


if __name__ == "__main__":
    try:
        outcome = main()
    except Exception:  # noqa: BLE001 - keep the kernel COMPLETE so outputs can be fetched
        outcome = {"error": traceback.format_exc()}
        print(outcome["error"], flush=True)
    (OUT / "result.json").write_text(json.dumps(outcome, indent=2, default=str) + "\n", encoding="utf-8")
