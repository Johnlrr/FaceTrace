"""Worker of kaggle_jobs/explore_extract: builds the variants of a chunk of images on CPU.

Lives in an importable module so that spawn-based process pools work both when the kernel
runs as a file (saved version) and inside an interactive session, where __main__ is not a file.
"""

from __future__ import annotations

from pathlib import Path


def build_chunk(jobs: list[dict], detector: str | None, roots: dict[str, str]):
    import numpy as np

    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader
    from src.swaptest.explore_variants import detector_input, make, model_input

    reader = PackageReader(roots)
    rows, arrays, metas, errors = [], [], [], []
    by_image: dict[str, list[dict]] = {}
    for job in jobs:
        by_image.setdefault(job["image_id"], []).append(job)
    for image_jobs in by_image.values():
        first = image_jobs[0]
        try:
            data = Path(first["path"]).read_bytes() if first["package"] == "file" else reader.read(first["package"], first["path"])
        except Exception as exc:  # noqa: BLE001
            errors += [{"row": j["row"], "error": f"read: {type(exc).__name__}: {exc}"} for j in image_jobs]
            continue
        for job in image_jobs:
            try:
                variant = make(data, job["variant"], job["source"])
                meta = image_metadata(variant.data, job["path"])
                pixels = detector_input(variant.image, detector) if detector else model_input(variant.image)
                arrays.append(np.asarray(pixels, dtype=np.uint8))
                rows.append(job["row"])
                metas.append({"row": job["row"], "file_format": meta["true_format"], "file_width": meta["width"],
                              "file_height": meta["height"], "file_bytes": meta["file_bytes"],
                              "jpeg_quality": meta["jpeg_quality"]})
            except Exception as exc:  # noqa: BLE001
                errors.append({"row": job["row"], "error": f"variant: {type(exc).__name__}: {exc}"})
    reader.close()
    stacked = np.stack(arrays) if arrays else np.zeros((0, 224, 224, 3), np.uint8)
    return rows, stacked, metas, errors
