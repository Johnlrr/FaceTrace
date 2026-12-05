"""Extract frozen DINOv3 CLS (last layer) and radial Fourier features for every image variant.

Offline RTX Pro 6000 job. For each (image, variant) of variants.extraction_jobs:
  read the original bytes (archive order) -> build the variant file (PNG / JPEG 95) ->
  decode -> resize 224 bicubic -> DINOv3 CLS (768, fp32 forward) and RadialFFT (192).
Writes float16 features, an index with each variant file's metadata, technical checks
and result.json. Produces no detector score.

Parameters (HARNESS_PARAMETERS): fraction (default 1.0; smoke uses a small seeded sample),
batch_size (default 256), workers (default: CPU count - 2), cls_check_images (default 64).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
ROOTS = {"raw": "/kaggle/input", "ffhq": "/kaggle/input"}
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
CHUNK_IMAGES = 200


def one_match(pattern: str) -> Path:
    # Depth-limited search: a recursive glob would walk the 70,000 FFHQ files in every worker.
    hits = sorted({h for depth in range(6) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern)})
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


REPO = one_match("src/swaptest/variants.py").parents[2]
sys.path.insert(0, str(REPO))


def build_chunk(jobs: list[dict]) -> tuple[list[int], "object", list[dict], list[dict]]:
    """Worker: read each image once, build its variants, return 224 px uint8 arrays."""
    import numpy as np

    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader
    from src.swaptest.variants import make_variant, model_input

    reader = PackageReader(ROOTS)
    rows, arrays, metas, errors = [], [], [], []
    by_image: dict[str, list[dict]] = {}
    for job in jobs:
        by_image.setdefault(job["image_id"], []).append(job)
    for image_jobs in by_image.values():
        first = image_jobs[0]
        try:
            data = reader.read(first["package"], first["path"])
        except Exception as exc:  # noqa: BLE001
            errors += [{"row": j["row"], "error": f"read: {type(exc).__name__}: {exc}"} for j in image_jobs]
            continue
        for job in image_jobs:
            try:
                variant = make_variant(data, job["variant"], job["source"])
                meta = image_metadata(variant.data, job["path"])
                arrays.append(np.asarray(model_input(variant.image), dtype=np.uint8))
                rows.append(job["row"])
                metas.append({"row": job["row"], "file_format": meta["true_format"], "file_width": meta["width"],
                              "file_height": meta["height"], "file_bytes": meta["file_bytes"],
                              "jpeg_quality": meta["jpeg_quality"], "jpeg_subsampling": meta["jpeg_subsampling"],
                              "jpeg_progressive": meta["jpeg_progressive"]})
            except Exception as exc:  # noqa: BLE001
                errors.append({"row": job["row"], "error": f"variant: {type(exc).__name__}: {exc}"})
    reader.close()
    stacked = np.stack(arrays) if arrays else np.zeros((0, 224, 224, 3), np.uint8)
    return rows, stacked, metas, errors


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment(model_dir: Path) -> dict:
    import PIL
    import torch
    import transformers
    from PIL import features

    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "driver_cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pillow": PIL.__version__,
        "libjpeg": features.version("jpg"),
        "zlib": features.version("zlib"),
        "model_revision": (model_dir / "REVISION").read_text().strip() if (model_dir / "REVISION").exists() else None,
        "model_safetensors_sha256": sha256(model_dir / "model.safetensors"),
        "cpu_count": os.cpu_count(),
    }


class Encoder:
    """DINOv3 CLS (src/models/dinov3.py, `global` = last_hidden_state[:, 0]) and RadialFFT."""

    def __init__(self, model_dir: Path) -> None:
        import torch

        from src.models.dinov3 import DINOv3FeatureExtractor
        from src.models.spectral import RadialFFT

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = torch.device("cuda")
        self.model = DINOv3FeatureExtractor(str(model_dir)).to(self.device).eval()
        processor = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.mean = torch.tensor(processor["image_mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor["image_std"], device=self.device).view(1, 3, 1, 1)
        self.fft = RadialFFT(224, 64).to(self.device)

    def __call__(self, batch_uint8):
        torch = self.torch
        pixels = torch.from_numpy(batch_uint8).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            cls = self.model((pixels - self.mean) / self.std)["global"]
            spectrum = self.fft(pixels)
        return cls.float().cpu().numpy(), spectrum.float().cpu().numpy()


POOLINGS = ("mean", "max", "topk8", "topk32", "cls_attention")
TOPK = {"topk8": 8, "topk32": 32}


class PatchEncoder:
    """Parameter-free poolings of the last-layer DINOv3 patch tokens (exploratory Local head).

    mean / max: over the 196 patch tokens per channel; topk8 / topk32: per-channel mean of
    the k largest values; cls_attention: patches weighted by last-layer CLS -> patch
    attention, averaged over heads and renormalized over patches. Register tokens excluded.
    Eager attention is used so attention weights are returned.
    """

    def __init__(self, model_dir: Path) -> None:
        import torch
        from transformers import AutoModel

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.device = torch.device("cuda")
        self.model = AutoModel.from_pretrained(str(model_dir), attn_implementation="eager").to(self.device).eval()
        self.patch_start = 1 + int(getattr(self.model.config, "num_register_tokens", 0))
        processor = json.loads((model_dir / "preprocessor_config.json").read_text())
        self.mean = torch.tensor(processor["image_mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor["image_std"], device=self.device).view(1, 3, 1, 1)

    def __call__(self, batch_uint8):
        torch = self.torch
        pixels = torch.from_numpy(batch_uint8).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            out = self.model(pixel_values=(pixels - self.mean) / self.std, output_attentions=True)
            patches = out.last_hidden_state[:, self.patch_start:]
            weights = out.attentions[-1][:, :, 0, self.patch_start:].mean(dim=1)
            weights = weights / weights.sum(dim=1, keepdim=True)
            pooled = [patches.mean(dim=1), patches.max(dim=1).values,
                      *(patches.topk(k, dim=1).values.mean(dim=1) for k in TOPK.values()),
                      (patches * weights.unsqueeze(-1)).sum(dim=1)]
        return torch.stack(pooled, dim=1).float().cpu().numpy(), patches.shape[1]


def patch_mean_check(model_dir: Path, encoder, images, stored_mean) -> float:
    """Independent forward through src/models/dinov3.py (default attention): mean of `patches`."""
    import numpy as np
    import torch

    from src.models.dinov3 import DINOv3FeatureExtractor

    model = DINOv3FeatureExtractor(str(model_dir)).to("cuda").eval()
    pixels = torch.from_numpy(images).to("cuda").permute(0, 3, 1, 2).float() / 255.0
    with torch.inference_mode():
        mean = model((pixels - encoder.mean) / encoder.std)["patches"].mean(dim=1)
    return float(np.abs(mean.float().cpu().numpy() - stored_mean.astype(np.float32)).max())


def cls_check(model_dir: Path, encoder: Encoder, images, stored) -> float:
    """Independent forward with AutoModel: CLS = last_hidden_state[:, 0]; max abs diff vs stored fp16."""
    import numpy as np
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(str(model_dir)).to("cuda").eval()
    pixels = torch.from_numpy(images).to("cuda").permute(0, 3, 1, 2).float() / 255.0
    with torch.inference_mode():
        hidden = model(pixel_values=(pixels - encoder.mean) / encoder.std).last_hidden_state[:, 0]
    return float(np.abs(hidden.float().cpu().numpy() - stored.astype(np.float32)).max())


def main() -> dict:
    import numpy as np
    import pandas as pd

    from src.audit.packages import PackageReader
    from src.swaptest.variants import dev_trial_jobs, extraction_jobs, extraction_plan

    result: dict = {"stage": "plan", "parameters": PARAMETERS}
    model_dir = one_match("dinov3-vitb16*/config.json").parent
    result.update(environment(model_dir))
    print(json.dumps(result, indent=1), flush=True)

    main_manifest = pd.read_csv(REPO / "manifests/aiface_main.csv")
    ffhq = {name: pd.read_csv(REPO / f"manifests/ffhq_{name}.csv") for name in ("prereg", "dev")}
    job_set = PARAMETERS.get("job_set", "main")
    if job_set == "main":
        jobs = extraction_jobs(extraction_plan(main_manifest, ffhq))
    elif job_set == "dev_trial":
        jobs = dev_trial_jobs(main_manifest)
    elif job_set == "main_and_dev_trial":
        jobs = pd.concat([extraction_jobs(extraction_plan(main_manifest, ffhq)), dev_trial_jobs(main_manifest)],
                         ignore_index=True)
    else:
        raise ValueError(f"unknown job_set {job_set!r}")
    fraction = float(PARAMETERS.get("fraction", 1.0))
    if fraction < 1.0:
        jobs = jobs.sample(frac=fraction, random_state=2026).sort_index()
    reader = PackageReader(ROOTS)
    jobs = reader.reading_order(jobs).reset_index(drop=True)
    reader.close()
    jobs["row"] = np.arange(len(jobs))
    result.update(jobs_total=len(jobs), jobs_by_variant=jobs.groupby("variant").size().to_dict())

    chunks = []
    for _, group in jobs.groupby("archive_file", sort=False):
        records = group[["row", "image_id", "package", "path", "source", "variant"]].to_dict("records")
        images = list(dict.fromkeys(r["image_id"] for r in records))
        for i in range(0, len(images), CHUNK_IMAGES):
            keep = set(images[i : i + CHUNK_IMAGES])
            chunks.append([r for r in records if r["image_id"] in keep])

    result["stage"] = "extract"
    patch_mode = PARAMETERS.get("features", "cls_fourier") == "patch"
    encoder = PatchEncoder(model_dir) if patch_mode else Encoder(model_dir)
    if patch_mode:
        result["poolings"] = list(POOLINGS)
        local = np.zeros((len(jobs), len(POOLINGS), 768), np.float16)
    cls = np.zeros((0 if patch_mode else len(jobs), 768), np.float16)
    spectral = np.zeros((0 if patch_mode else len(jobs), 192), np.float16)
    done_mask = np.zeros(len(jobs), bool)
    metas, errors = [], []
    batch_size = int(PARAMETERS.get("batch_size", 256))
    workers = int(PARAMETERS.get("workers", max(1, (os.cpu_count() or 4) - 2)))
    check_n = int(PARAMETERS.get("cls_check_images", 64))
    check_images, check_rows = [], []
    timing = {"gpu_seconds": 0.0}
    start = time.time()
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(build_chunk, chunk) for chunk in chunks]
        for future in as_completed(futures):
            rows, arrays, chunk_metas, chunk_errors = future.result()
            metas += chunk_metas
            errors += chunk_errors
            for i in range(0, len(rows), batch_size):
                part_rows, part = rows[i : i + batch_size], arrays[i : i + batch_size]
                t0 = time.time()
                if patch_mode:
                    part_local, n_patches = encoder(part)
                    local[part_rows] = part_local.astype(np.float16)
                    result["patch_tokens"] = int(n_patches)
                else:
                    part_cls, part_spec = encoder(part)
                    cls[part_rows] = part_cls.astype(np.float16)
                    spectral[part_rows] = part_spec.astype(np.float16)
                timing["gpu_seconds"] += time.time() - t0
                done_mask[part_rows] = True
                if len(check_rows) < check_n:
                    take = min(check_n - len(check_rows), len(part_rows))
                    check_images.append(part[:take])
                    check_rows += part_rows[:take]
            done = int(done_mask.sum())
            elapsed = time.time() - start
            eta = elapsed / max(done, 1) * (len(jobs) - done)
            print(f"{done:,}/{len(jobs):,} {done / elapsed:.1f}/s eta {eta / 60:.1f} min errors {len(errors)}",
                  flush=True)
    timing["total_seconds"] = time.time() - start
    result["timing"] = timing
    result["images_per_second"] = len(jobs) / timing["total_seconds"]

    result["stage"] = "checks"
    index = jobs.drop(columns=["archive_file", "offset"]).merge(pd.DataFrame(metas), on="row", how="left")
    if patch_mode:
        checks = technical_checks(index, done_mask, local.reshape(len(jobs), -1), np.zeros((1, 1), np.float16))
    else:
        checks = technical_checks(index, done_mask, cls, spectral)
    if job_set == "dev_trial":
        checks.update(png_of_jpeg_check(main_manifest, int(PARAMETERS.get("png_check_images", 300))))
    if check_rows and patch_mode:
        checks["patch_mean_matches_dinov3_py_max_abs_diff"] = patch_mean_check(
            model_dir, encoder, np.concatenate(check_images), local[check_rows, 0])
        checks["patch_mean_matches_dinov3_py"] = checks["patch_mean_matches_dinov3_py_max_abs_diff"] < 1e-2
    elif check_rows:
        checks["cls_matches_last_hidden_state_max_abs_diff"] = cls_check(
            model_dir, encoder, np.concatenate(check_images), cls[check_rows])
        checks["cls_matches_last_hidden_state"] = checks["cls_matches_last_hidden_state_max_abs_diff"] < 1e-2
    result["checks"] = checks
    result["errors"] = len(errors)

    result["stage"] = "write"
    names = ("local.npy", "index.csv.gz") if patch_mode else ("cls.npy", "fourier.npy", "index.csv.gz")
    if patch_mode:
        np.save(OUT / "local.npy", local)  # [rows, poolings, 768], poolings in result["poolings"]
    else:
        np.save(OUT / "cls.npy", cls)
        np.save(OUT / "fourier.npy", spectral)
    index.to_csv(OUT / "index.csv.gz", index=False)
    pd.DataFrame(errors, columns=["row", "error"]).to_csv(OUT / "errors.csv", index=False)
    result["files"] = {name: sha256(OUT / name) for name in names}
    result["stage"] = "done"
    return result


def png_of_jpeg_check(main_manifest, n: int) -> dict:
    """On real imdb_wiki files of group 6 (development validation): the PNG of a JPEG file
    holds exactly the decoded JPEG pixels, so png244 of a JPEG 244 image may reuse orig."""
    import numpy as np

    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader
    from src.swaptest.variants import decode, make_variant

    sample = main_manifest[(main_manifest["generator"] == "imdb_wiki") & (main_manifest["fold_group"] == 6)]
    sample = sample.sample(n=min(n, len(sample)), random_state=2026)
    reader = PackageReader(ROOTS)
    equal = 0
    for row in reader.reading_order(sample).to_dict("records"):
        data = reader.read(row["package"], row["path"])
        png = make_variant(data, "png244", "imdb_wiki")
        same = np.array_equal(np.asarray(png.image), np.asarray(decode(data)))
        equal += int(same and image_metadata(png.data)["true_format"] == "png")
    reader.close()
    return {"png_of_jpeg_images": len(sample), "png_of_jpeg_pixel_equal": equal,
            "png_of_jpeg_ok": equal == len(sample)}


def technical_checks(index, done_mask, cls, spectral) -> dict:
    """Design section 13 checks that need no score: variant files and finite features."""
    import numpy as np

    ok = index[done_mask[index["row"]]]
    expected_size = {"png244": 244, "jpeg244": 244, "png112": 112}
    sized = ok[ok["variant"].isin(expected_size)]
    jpeg = ok[ok["variant"] == "jpeg244"]
    png = ok[ok["variant"].isin(["png244", "png112"])]
    return {
        "all_extracted": bool(done_mask.all()),
        "variant_sizes_ok": bool(((sized["file_width"] == sized["variant"].map(expected_size))
                                  & (sized["file_height"] == sized["file_width"])).all()),
        "png_variants_are_png": bool((png["file_format"] == "png").all()),
        "jpeg244_quality_95": bool((jpeg["jpeg_quality"] == 95.0).all()),
        "jpeg244_subsampling_420": bool((jpeg["jpeg_subsampling"] == "4:2:0").all()),
        "jpeg244_baseline": bool((~jpeg["jpeg_progressive"].astype(bool)).all()),
        "features_finite": bool(np.isfinite(cls.astype(np.float32)).all() and np.isfinite(spectral.astype(np.float32)).all()),
    }


if __name__ == "__main__":
    try:
        RESULT = main()
    except Exception:  # noqa: BLE001
        (OUT / "traceback.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        RESULT = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
        try:
            import torch
            RESULT["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            pass
    (OUT / "result.json").write_text(json.dumps(RESULT, indent=1, default=str))
    print(json.dumps({k: v for k, v in RESULT.items() if k != "jobs_by_variant"}, indent=1, default=str))
