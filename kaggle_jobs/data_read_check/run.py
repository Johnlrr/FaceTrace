"""Read and decode every image of the main manifest on Kaggle; compare stored metadata."""

from __future__ import annotations

import glob
import json
import sys
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


def one_match(pattern: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


result: dict = {"stage": "setup"}
try:
    repo = one_match("src/audit/packages.py").parents[2]
    sys.path.insert(0, str(repo))
    import io

    import pandas as pd
    from PIL import Image

    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader

    manifest = pd.read_csv(repo / "manifests/aiface_main.csv", dtype={"identity": "string"})
    roots = {
        "raw": one_match("DMs__Palette.zip.bin").parent,
        "pilot": one_match("aiface_pilot_32k.bin").parent,
    }
    print("roots:", roots, flush=True)
    reader = PackageReader(roots, cache_dir="/kaggle/tmp/pilot")

    result["stage"] = "read"
    start = time.time()
    errors, mismatches = [], []
    checked = ("true_format", "width", "height", "file_bytes")
    for index, row in enumerate(manifest.itertuples(index=False), 1):
        try:
            data = reader.read(row.package, row.path)
            measured = image_metadata(data, row.path)
            with Image.open(io.BytesIO(data)) as image:
                image.convert("RGB").load()
            for column in checked:
                if str(measured[column]) != str(getattr(row, column)):
                    mismatches.append({"image_id": row.image_id, "column": column,
                                       "manifest": getattr(row, column), "measured": measured[column]})
        except Exception as exc:  # noqa: BLE001
            errors.append({"image_id": row.image_id, "error": f"{type(exc).__name__}: {exc}"})
        if index % 5000 == 0:
            rate = index / (time.time() - start)
            print(f"{index:,}/{len(manifest):,}  {rate:,.0f}/s  ETA {(len(manifest) - index) / rate / 60:.1f} min",
                  flush=True)
    reader.close()
    pd.DataFrame(mismatches + errors).to_csv(OUT / "mismatches.csv", index=False)
    result.update(
        stage="done",
        images=len(manifest),
        read_errors=len(errors),
        metadata_mismatches=len(mismatches),
        by_package=manifest["package"].value_counts().to_dict(),
        seconds=round(time.time() - start, 1),
    )
except Exception:  # noqa: BLE001 - keep the kernel COMPLETE so outputs can be fetched
    result["error"] = traceback.format_exc()
    print(result["error"], flush=True)
(OUT / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in result.items() if k != "error"}, indent=2, default=str))
