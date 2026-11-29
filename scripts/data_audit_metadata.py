"""Read file metadata for every AI-Face image available in the local archives.

Writes one row per image (format from magic bytes, size, JPEG quality, ...) joined with
the normalized annotation columns, plus a per-source summary table for the paper.

    python scripts/data_audit_metadata.py --raw .work/kaggle/aiface_raw --out outputs/audit
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.aiface import ArchiveReader, load_annotations  # noqa: E402
from src.audit.metadata import image_metadata  # noqa: E402

KEY_COLUMNS = ["image_id", "archive", "inner_path", "family", "generator", "label", "identity"]


def _audit_chunk(job: tuple[str, list[tuple[str, str, str]]]) -> list[dict]:
    raw_dir, items = job
    reader = ArchiveReader(Path(raw_dir))
    rows = []
    for image_id, archive, inner_path in items:
        try:
            rows.append({"image_id": image_id, **image_metadata(reader.read(archive, inner_path), inner_path)})
        except Exception as exc:  # noqa: BLE001 - record unreadable files instead of failing the audit
            rows.append({"image_id": image_id, "error": f"{type(exc).__name__}: {exc}"})
    reader.close()
    return rows


def audit_archives(table: pd.DataFrame, raw_dir: Path, workers: int, chunk: int = 2000) -> pd.DataFrame:
    jobs = []
    for _, group in table.groupby("archive", sort=True):
        items = list(zip(group["image_id"], group["archive"], group["inner_path"], strict=False))
        jobs.extend((str(raw_dir), items[i : i + chunk]) for i in range(0, len(items), chunk))
    rows: list[dict] = []
    start, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(_audit_chunk, jobs):
            rows.extend(result)
            done += len(result)
            rate = done / max(time.time() - start, 1e-6)
            print(f"\r{done:,}/{len(table):,} images  {rate:,.0f}/s  ETA {(len(table) - done) / rate / 60:.1f} min",
                  end="", flush=True)
    print()
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per-source summary used for the audit table."""
    def mode_share(series: pd.Series) -> str:
        counts = series.dropna().astype(str).value_counts(normalize=True)
        return "; ".join(f"{value} {share:.1%}" for value, share in counts.head(3).items())

    grouped = table.groupby(["family", "generator", "label"], sort=True)
    summary = grouped.agg(
        images=("image_id", "size"),
        format=("true_format", mode_share),
        extension_mismatch=("extension_matches", lambda s: float((s == False).mean())),  # noqa: E712
        size=("size_text", mode_share),
        median_kib=("file_bytes", lambda s: s.median() / 1024),
        median_bytes_per_pixel=("bytes_per_pixel", "median"),
        jpeg_quality=("jpeg_quality", mode_share),
        subsampling=("jpeg_subsampling", mode_share),
        exif=("has_exif", "mean"),
        png_text=("png_text_chunks", lambda s: float((s.fillna(0) > 0).mean())),
    )
    return summary.reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="Folder with annotations CSVs and *.zip.bin archives")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/audit")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-per-generator", type=int, default=None, help="Quick run on a sample")
    args = parser.parse_args()

    annotations = load_annotations(args.raw)
    reader = ArchiveReader(args.raw)
    table = annotations[annotations["archive"].isin(reader.available)]
    if args.limit_per_generator:
        table = table.groupby("generator").head(args.limit_per_generator)
    print(f"{len(table):,} annotated images in {len(reader.available)} local archives")

    metadata = audit_archives(table[KEY_COLUMNS], args.raw, args.workers)
    files = table[KEY_COLUMNS].merge(metadata, on="image_id", how="left", validate="one_to_one")
    files["size_text"] = files["width"].astype("Int64").astype(str) + "x" + files["height"].astype("Int64").astype(str)
    errors = files["error"].notna().sum() if "error" in files else 0
    print(f"unreadable files: {errors}")

    args.out.mkdir(parents=True, exist_ok=True)
    files.to_csv(args.out / "aiface_file_metadata.csv.gz", index=False)
    summary = summarize(files)
    summary.to_csv(args.out / "aiface_metadata_by_source.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40):
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
