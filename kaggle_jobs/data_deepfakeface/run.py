"""Download DeepFakeFace, keep the zips as kernel output, audit every image.

Output (/kaggle/working):
  deepfakeface/<name>.zip.bin   original zips, renamed so Kaggle does not unpack them
  deepfakeface_files.csv.gz     one row per image: source, label, metadata, pHash
  deepfakeface_by_source.csv    per-source summary
  result.json
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path("/kaggle/working")
PACKAGE = OUT / "deepfakeface"
REPO_ID = "OpenRL/DeepFakeFace"
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def one_match(pattern: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


REPO = one_match("src/audit/packages.py").parents[2]
sys.path.insert(0, str(REPO))


def audit_chunk(job: tuple[str, list[str]]) -> list[dict]:
    from src.audit.aiface import identity_key
    from src.audit.dedup import phash
    from src.audit.metadata import image_metadata

    archive, members = job
    rows = []
    with zipfile.ZipFile(archive) as handle:
        source = Path(archive).name.split(".zip")[0]
        for member in members:
            row = {"image_id": f"deepfakeface/{source}/{member}", "archive": Path(archive).name,
                   "member": member, "source": source, "label": 0 if source == "wiki" else 1,
                   "identity": identity_key("", Path(member).name)}
            try:
                data = handle.read(member)
                row.update(image_metadata(data, member))
                row["phash"] = format(phash(data), "016x")
            except Exception as exc:  # noqa: BLE001
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def main() -> dict:
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    result: dict = {"repo": REPO_ID}
    files = [f for f in HfApi().list_repo_files(REPO_ID, repo_type="dataset") if f.endswith(".zip")]
    result["zips"] = files
    PACKAGE.mkdir(parents=True, exist_ok=True)
    archives = []
    for name in files:
        start = time.time()
        downloaded = Path(hf_hub_download(REPO_ID, name, repo_type="dataset", cache_dir="/kaggle/tmp/hf"))
        target = PACKAGE / f"{Path(name).stem}.zip.bin"
        shutil.move(downloaded.resolve(), target)
        archives.append(target)
        print(f"downloaded {name} {target.stat().st_size / 2**30:.2f} GiB in {time.time() - start:.0f}s", flush=True)

    jobs = []
    for archive in archives:
        with zipfile.ZipFile(archive) as handle:
            members = [n for n in handle.namelist() if n.lower().endswith(IMAGE_SUFFIXES)]
        print(f"{archive.name}: {len(members):,} images; first {members[:2]}", flush=True)
        jobs.extend((str(archive), members[i : i + 1000]) for i in range(0, len(members), 1000))
    rows: list[dict] = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for chunk in pool.map(audit_chunk, jobs):
            rows.extend(chunk)
            if len(rows) % 20000 < 1000:
                print(f"{len(rows):,} images audited, {len(rows) / (time.time() - start):,.0f}/s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "deepfakeface_files.csv.gz", index=False)
    table["size_text"] = table["width"].astype("Int64").astype(str) + "x" + table["height"].astype("Int64").astype(str)

    def top(series):
        counts = series.dropna().astype(str).value_counts(normalize=True)
        return "; ".join(f"{k} {v:.1%}" for k, v in counts.head(3).items())

    summary = table.groupby(["source", "label"]).agg(
        images=("image_id", "size"), format=("true_format", top), extension=("extension", top),
        size=("size_text", top), median_kib=("file_bytes", lambda s: s.median() / 1024),
        jpeg_quality=("jpeg_quality", top), exif=("has_exif", "mean"),
        with_identity=("identity", lambda s: s.notna().mean()),
    ).reset_index()
    summary.to_csv(OUT / "deepfakeface_by_source.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    result.update(images=len(table), read_errors=int(table.get("error", pd.Series(dtype=str)).notna().sum()),
                  by_source=summary.set_index("source")["images"].to_dict(),
                  seconds=round(time.time() - start, 1))
    return result


if __name__ == "__main__":
    try:
        outcome = main()
    except Exception:  # noqa: BLE001 - keep the kernel COMPLETE so outputs can be fetched
        outcome = {"error": traceback.format_exc()}
        print(outcome["error"], flush=True)
    (OUT / "result.json").write_text(json.dumps(outcome, indent=2, default=str) + "\n", encoding="utf-8")
