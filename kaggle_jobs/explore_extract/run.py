"""Exploratory feature / score extraction (docs/ADDENDUM_20261207.md). Offline RTX Pro 6000.

Parameters (RESEARCH_HARNESS_PARAMETERS):
  backbone   dinov3_vitb16 | clip_vitl14 | dinov2_vitl14 | dinov3_vitl16   -> feats.npy (CLS-type vector)
             univfd | npr                                                -> feats.npy (1 column: fake logit)
  job_sets   comma list of: main (official pairs), grid (15 new paths of the test images),
             defense (JPEG x size training variants and canonicalized inputs), sdxl (SDXL-Turbo)
  fraction   seeded subsample for smoke runs (default 1.0)
  batch_size (default 256), workers (default CPU count - 2)
Writes feats.npy (float32 for detectors, float16 otherwise), index.csv.gz, errors.csv, checks, result.json.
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
CHUNK_IMAGES = 100
DETECTORS = ("univfd", "npr")


def find(pattern: str, kind: str = "any") -> Path:
    hits = sorted({h for depth in range(7) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern)})
    if kind == "dir":
        hits = [h for h in hits if os.path.isdir(h)]
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


REPO = find("src/swaptest/variants.py").parents[2]
sys.path.insert(0, str(REPO))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ jobs

def build_jobs(job_sets: list[str]):
    import pandas as pd

    from src.swaptest.explore_variants import GRID
    from src.swaptest.variants import CLEAN_FAKE_SOURCES, extraction_jobs, extraction_plan

    main = pd.read_csv(REPO / "manifests/aiface_main.csv")
    ffhq = {n: pd.read_csv(REPO / f"manifests/ffhq_{n}.csv") for n in ("prereg", "dev")}
    plan = extraction_plan(main, ffhq)
    cols = ["image_id", "package", "path", "source", "variant"]
    test = plan[(plan.variant == "orig") & plan.image_id.isin(
        main.loc[main.fold_group.isin([1, 2, 3, 4]) & main.generator.isin([*CLEAN_FAKE_SOURCES, "imdb_wiki"]),
                 "image_id"])]
    ffhq_p = plan[(plan.ffhq_list == "prereg") & (plan.variant == "png244")]
    images = pd.concat([test, ffhq_p])[["image_id", "package", "path", "source"]]
    native = set(main.loc[(main.width == 244) & (main.height == 244), "image_id"])
    parts = []
    for job_set in job_sets:
        if job_set == "main":
            parts.append(extraction_jobs(plan)[cols])
        elif job_set == "grid":
            parts.append(images.merge(pd.DataFrame({"variant": GRID}), how="cross"))
        elif job_set == "defense":
            allimg = plan[plan.variant == "orig"][["image_id", "package", "path", "source"]]
            has_jpeg = set(plan.loc[plan.variant == "jpeg244", "image_id"])
            extra = [allimg[~allimg.image_id.isin(has_jpeg)].assign(variant="jpeg244"), allimg.assign(variant="jpeg112")]
            canon = [allimg.assign(variant=f"canon__{v}") for v in ("orig", "jpeg244", "png112", "jpeg112")]
            canon.append(allimg[~allimg.image_id.isin(native)].assign(variant="canon__png244"))
            canon.append(ffhq_p[["image_id", "package", "path", "source"]].merge(
                pd.DataFrame({"variant": [f"canon__{v}" for v in ("png244", "jpeg244", "png112")]}), how="cross"))
            canon.append(images.merge(pd.DataFrame({"variant": [f"canon__{v}" for v in GRID]}), how="cross"))
            parts += extra + canon
        elif job_set == "sdxl":
            root = find("sdxl_turbo", "dir")
            files = sorted(root.glob("*.png"))
            sd = pd.DataFrame({"image_id": [f"sdxl_turbo/{p.name}" for p in files], "package": "file",
                               "path": [str(p) for p in files], "source": "sdxl_turbo"})
            variants = ["orig", "jpeg244", "png112", *GRID]
            parts.append(sd.merge(pd.DataFrame({"variant": variants}), how="cross"))
        else:
            raise ValueError(f"unknown job set {job_set!r}")
    jobs = pd.concat(parts, ignore_index=True)[cols]
    if jobs.duplicated(["image_id", "variant"]).any():
        raise ValueError("duplicate (image, variant) pairs")
    return jobs


def build_chunk(jobs: list[dict], detector: str | None):
    import numpy as np

    from src.audit.metadata import image_metadata
    from src.audit.packages import PackageReader
    from src.swaptest.explore_variants import detector_input, make, model_input

    reader = PackageReader(ROOTS)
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


# ------------------------------------------------------------------ encoders

class Backbone:
    def __init__(self, name: str) -> None:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch, self.name, self.device = torch, name, torch.device("cuda")
        self.info: dict = {}
        if name == "dinov3_vitb16":
            from src.models.dinov3 import DINOv3FeatureExtractor
            model_dir = find("dinov3-vitb16*/config.json").parent
            self.model = DINOv3FeatureExtractor(str(model_dir)).to(self.device).eval()
            cfg = json.loads((model_dir / "preprocessor_config.json").read_text())
            mean, std = cfg["image_mean"], cfg["image_std"]
            self.forward = lambda x: self.model(x)["global"]
            self.info["weights_sha256"] = sha256(model_dir / "model.safetensors")
        elif name == "clip_vitl14":
            from transformers import CLIPVisionModelWithProjection
            model_dir = find("models/clip-vit-large-patch14", "dir")
            self.model = CLIPVisionModelWithProjection.from_pretrained(str(model_dir)).to(self.device).eval()
            cfg = json.loads((model_dir / "preprocessor_config.json").read_text())
            mean, std = cfg["image_mean"], cfg["image_std"]
            self.forward = lambda x: self.model(pixel_values=x).image_embeds
            self.info["weights_sha256"] = sha256(model_dir / "model.safetensors")
        elif name == "dinov2_vitl14":
            from transformers import Dinov2Model
            model_dir = find("models/dinov2-large", "dir")
            self.model = Dinov2Model.from_pretrained(str(model_dir)).to(self.device).eval()
            cfg = json.loads((model_dir / "preprocessor_config.json").read_text())
            mean, std = cfg["image_mean"], cfg["image_std"]
            self.forward = lambda x: self.model(pixel_values=x).pooler_output
            self.info["weights_sha256"] = sha256(model_dir / "model.safetensors")
        elif name == "dinov3_vitl16":
            import timm
            model_dir = find("models/dinov3-vitl16-timm", "dir")
            weights = next(model_dir.glob("*.safetensors"))
            self.model = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True, num_classes=0,
                                           pretrained_cfg_overlay={"file": str(weights)}).to(self.device).eval()
            cfg = self.model.pretrained_cfg
            mean, std = list(cfg["mean"]), list(cfg["std"])
            self.forward = lambda x: self.model.forward_features(x)[:, 0]
            self.info["weights_sha256"] = sha256(weights)
        elif name == "univfd":
            repo = find("repos/UniversalFakeDetect", "dir")
            cache = Path.home() / ".cache/clip"
            cache.mkdir(parents=True, exist_ok=True)
            os.symlink(find("models/openai-clip/ViT-L-14.pt"), cache / "ViT-L-14.pt")
            sys.path.insert(0, str(repo))
            from models import get_model
            self.model = get_model("CLIP:ViT-L/14")
            state = torch.load(repo / "pretrained_weights/fc_weights.pth", map_location="cpu")
            self.model.fc.load_state_dict(state)
            self.model = self.model.to(self.device).eval()
            mean, std = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
            self.forward = lambda x: self.model(x).reshape(-1, 1)
            self.info["fc_sha256"] = sha256(repo / "pretrained_weights/fc_weights.pth")
        elif name == "npr":
            repo = find("repos/NPR-DeepfakeDetection", "dir")
            sys.path.insert(0, str(repo))
            from networks.resnet import resnet50
            ckpt = Path(PARAMETERS.get("npr_checkpoint", "NPR.pth"))
            ckpt = ckpt if ckpt.is_absolute() else repo / ckpt
            self.model = resnet50(num_classes=1)
            state = torch.load(ckpt, map_location="cpu")
            state = state.get("model", state)
            self.model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
            self.model = self.model.to(self.device).eval()
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
            self.forward = lambda x: self.model(x).reshape(-1, 1)
            self.info["checkpoint_sha256"] = sha256(ckpt)
        else:
            raise ValueError(f"unknown backbone {name!r}")
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.info.update(mean=mean, std=std)

    def __call__(self, batch_uint8):
        torch = self.torch
        pixels = torch.from_numpy(batch_uint8).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            return self.forward((pixels - self.mean) / self.std).float().cpu().numpy()


def detector_reference_check(encoder: Backbone, images) -> float:
    """Official torchvision test transform on 244 px PIL images vs the adapter, same pixels in."""
    import numpy as np
    import torch
    from PIL import Image
    from torchvision import transforms

    from src.swaptest.explore_variants import detector_input

    first = transforms.Resize((256, 256)) if encoder.name == "npr" else transforms.CenterCrop(224)
    tf = transforms.Compose([first, transforms.ToTensor(),
                             transforms.Normalize(encoder.info["mean"], encoder.info["std"])])
    batch = torch.stack([tf(Image.fromarray(a)) for a in images]).to(encoder.device)
    with torch.inference_mode():
        ref = encoder.forward(batch).float().cpu().numpy()
    mine = encoder(np.stack([np.asarray(detector_input(Image.fromarray(a), encoder.name)) for a in images]))
    return float(np.max(np.abs(ref - mine)))


def main() -> dict:
    import numpy as np
    import pandas as pd
    import torch

    from src.audit.packages import PackageReader

    name = PARAMETERS["backbone"]
    job_sets = PARAMETERS.get("job_sets", "main").split(",")
    detector_mode = name in DETECTORS
    result: dict = {"stage": "plan", "parameters": PARAMETERS, "gpu": torch.cuda.get_device_name(0),
                    "torch": torch.__version__}
    jobs = build_jobs(job_sets)
    fraction = float(PARAMETERS.get("fraction", 1.0))
    if fraction < 1.0:
        jobs = jobs.sample(frac=fraction, random_state=2026).sort_index()
    reader = PackageReader(ROOTS)
    files = jobs[jobs.package == "file"].assign(archive_file="file", offset=0)
    ordered = reader.reading_order(jobs[jobs.package != "file"]) if (jobs.package != "file").any() else files.iloc[:0]
    reader.close()
    jobs = pd.concat([ordered, files], ignore_index=True)
    jobs["row"] = np.arange(len(jobs))
    result.update(jobs_total=len(jobs), jobs_by_variant=jobs.groupby("variant").size().to_dict())
    print(json.dumps({k: v for k, v in result.items() if k != "jobs_by_variant"}), flush=True)

    chunks = []
    for _, group in jobs.groupby("archive_file", sort=False):
        records = group[["row", "image_id", "package", "path", "source", "variant"]].to_dict("records")
        imgs = list(dict.fromkeys(r["image_id"] for r in records))
        for i in range(0, len(imgs), CHUNK_IMAGES):
            keep = set(imgs[i:i + CHUNK_IMAGES])
            chunks.append([r for r in records if r["image_id"] in keep])

    result["stage"] = "extract"
    encoder = Backbone(name)
    result["model"] = encoder.info
    feats = None
    done = np.zeros(len(jobs), bool)
    metas, errors, check = [], [], []
    batch_size = int(PARAMETERS.get("batch_size", 256))
    workers = int(PARAMETERS.get("workers", max(1, (os.cpu_count() or 4) - 2)))
    start = time.time()
    import multiprocessing as mp

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(build_chunk, c, name if detector_mode else None) for c in chunks]
        for n, future in enumerate(as_completed(futures)):
            rows, arrays, chunk_metas, chunk_errors = future.result()
            metas += chunk_metas
            errors += chunk_errors
            for i in range(0, len(rows), batch_size):
                part_rows, part = rows[i:i + batch_size], arrays[i:i + batch_size]
                out = encoder(part)
                if feats is None:
                    feats = np.zeros((len(jobs), out.shape[1]), np.float32 if detector_mode else np.float16)
                feats[part_rows] = out
                done[part_rows] = True
            if n % 20 == 0 or n == len(futures) - 1:
                k = int(done.sum())
                el = time.time() - start
                print(f"{k:,}/{len(jobs):,} {k / el:.0f}/s eta {el / max(k, 1) * (len(jobs) - k) / 60:.1f} min "
                      f"errors {len(errors)}", flush=True)
    result["seconds"] = round(time.time() - start, 1)

    result["stage"] = "checks"
    index = jobs.drop(columns=["archive_file", "offset"]).merge(pd.DataFrame(metas), on="row", how="left")
    checks = {"all_extracted": bool(done.all()), "features_finite": bool(np.isfinite(feats[done]).all())}
    if detector_mode:
        from src.swaptest.explore_variants import make
        sample = jobs[(jobs.variant == "orig") & (jobs.source == "StableDiffusion1.5")].head(32)
        reader = PackageReader(ROOTS)
        check = [np.asarray(make(reader.read(p, q), "orig", s).image) for p, q, s in
                 zip(sample.package, sample.path, sample.source)]
        reader.close()
        checks["adapter_vs_official_transform_max_abs_diff"] = detector_reference_check(encoder, check)
        checks["adapter_matches_official"] = checks["adapter_vs_official_transform_max_abs_diff"] < 1e-4
    result["checks"] = checks
    result["errors"] = len(errors)
    result["stage"] = "write"
    np.save(OUT / "feats.npy", feats)
    index.to_csv(OUT / "index.csv.gz", index=False)
    pd.DataFrame(errors, columns=["row", "error"]).to_csv(OUT / "errors.csv", index=False)
    result["files"] = {n: sha256(OUT / n) for n in ("feats.npy", "index.csv.gz")}
    result["stage"] = "done"
    return result


if __name__ == "__main__":
    try:
        RESULT = main()
    except BaseException:  # noqa: BLE001
        (OUT / "traceback.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        RESULT = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1], "parameters": PARAMETERS}
    (OUT / "result.json").write_text(json.dumps(RESULT, indent=1, default=str))
    print(json.dumps(RESULT, indent=1, default=str))
