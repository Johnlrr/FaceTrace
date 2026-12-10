"""Exploratory feature / score extraction (docs/ADDENDUM_20261207.md). Offline RTX Pro 6000.

Parameters (RESEARCH_HARNESS_PARAMETERS):
  backbone   dinov3_vitb16 | clip_vitl14 | dinov2_vitl14 | dinov3_vitl16   -> feats.npy (CLS-type vector)
             univfd | npr | sp_dinov3lin                                 -> feats.npy (1 column: fake logit)
  job_sets   comma list of: main (official pairs), grid (15 new paths of the test images),
             gridtrain (the same 15 paths of every other image, addendum 09/12),
             nullgrid (null set and unseen storage paths of the test images, addendum 09/12 section 6),
             nullext (null set and unseen paths of SDXL-Turbo and ext_dirs, addendum 09/12 section 7;
             null_fakes_only restricts nullgrid to fakes),
             sdxl / sdxl_defense (SDXL-Turbo test paths, plain / input-canonicalized),
             defense (JPEG x size training variants and canonicalized inputs), sdxl (SDXL-Turbo),
             defense224 (the canonicalized variants of defense at 224 px, addendum 08/12 section 5),
             ffhqdev (png244 of the 300 FFHQ development images, addendum 08/12 section 4),
             ext / ext_defense / ext_defense224 (external sources of ext_dirs on the test paths,
             plain / canonicalized at 112 / at 224 px, addendum 08/12 section 6)
  ext_dirs   {"source name": "directory of 244 px PNGs"} for the ext job sets
  eval_only  keep only the (image, variant) pairs the detector analysis scores: test images and FFHQ
             on the 18 paths (plus orig), group-6 real originals (threshold), SDXL-Turbo
  fraction   seeded subsample for smoke runs (default 1.0)
  out_subdir write outputs under /kaggle/working/<out_subdir> (default: directly)
  sdxl_dir   directory of SDXL-Turbo PNGs for the sdxl job set (default: the one under /kaggle/input)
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
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
OUT = Path("/kaggle/working") / PARAMETERS.get("out_subdir", "")
OUT.mkdir(parents=True, exist_ok=True)
ROOTS = {"raw": "/kaggle/input", "ffhq": "/kaggle/input"}
CHUNK_IMAGES = 100
DETECTORS = ("univfd", "npr", "sp_dinov3lin")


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
    ffhq_dev = plan[(plan.ffhq_list == "dev") & (plan.variant == "png244")][cols]
    parts, late = [], []  # late: job sets added after the eval_only filter
    val_ids = set(main.loc[(main.fold_group == 6) & (main.label == 0), "image_id"])
    val = plan[(plan.variant == "orig") & plan.image_id.isin(val_ids)][["image_id", "package", "path", "source"]]
    canon18 = ["canon__orig", "canon__jpeg244", "canon__png112", *[f"canon__{v}" for v in GRID]]
    for job_set in job_sets:
        if job_set == "val7b":  # addendum 10/12: validation reals (group 6) on all storage paths, for per-storage thresholds
            from src.swaptest.explore_variants import UNSEEN
            base = extraction_jobs(plan)[cols]
            late.append(base[base.image_id.isin(val_ids) & base.variant.isin(["png244", "jpeg244", "png112"])])
            late.append(val.merge(pd.DataFrame({"variant": [*GRID, *UNSEEN]}), how="cross"))
            continue
        if job_set == "valcanon7b":  # addendum 10/12: validation reals after input canonicalization of every path
            late.append(val.merge(pd.DataFrame({"variant": canon18}), how="cross"))
            continue
        if job_set == "defense7b":  # addendum 10/12: test grid after input canonicalization, IMDB-WIKI reals subsampled
            n_imdb = int(PARAMETERS.get("imdb_test_n", 4000))
            imdb = images[images.source == "imdb_wiki"]
            chosen = pd.concat([images[images.source != "imdb_wiki"],
                                imdb.sample(n=min(n_imdb, len(imdb)), random_state=2026)]).sort_values("image_id")
            k, n = PARAMETERS.get("canon_part", [0, 1])
            chosen = chosen.iloc[k::n]
            late.append(chosen.merge(pd.DataFrame({"variant": canon18}), how="cross"))
            continue
        if job_set == "intake7b":  # addendum 10/12 section 8: simulated intake (admit >= 200 px and quality >= 75,
            # then re-encode at 224 px, JPEG 90 = canon224__) on the admitted paths, for the 7B detector
            admitted = [f"canon224__{v}" for v in PARAMETERS.get("intake_paths", [])]
            n_imdb = int(PARAMETERS.get("imdb_test_n", 4000))
            imdb = images[images.source == "imdb_wiki"]
            chosen = pd.concat([images[images.source != "imdb_wiki"], imdb.sample(n=min(n_imdb, len(imdb)), random_state=2026),
                                val]).sort_values("image_id")
            k, n = PARAMETERS.get("intake_part", [0, 1])
            chosen = chosen.iloc[k::n]
            for source, directory in PARAMETERS.get("ext_dirs", {}).items():  # outside generators are not split
                root = Path(directory) if Path(directory).is_absolute() else find(directory, "dir")
                files = sorted(root.glob("*.png"))
                assert files, f"no PNGs for {source} under {root}"
                chosen = pd.concat([chosen, pd.DataFrame({"image_id": [f"{source}/{f.name}" for f in files], "package": "file",
                                                          "path": [str(f) for f in files], "source": source})])
            jobs_i = chosen.merge(pd.DataFrame({"variant": admitted}), how="cross")
            # FFHQ has no original file in the design: its unchanged image is png244
            jobs_i.loc[(jobs_i.source == "ffhq") & (jobs_i.variant == "canon224__orig"), "variant"] = "canon224__png244"
            late.append(jobs_i)
            continue
        if job_set == "main":
            parts.append(extraction_jobs(plan)[cols])
        elif job_set == "grid":
            parts.append(images.merge(pd.DataFrame({"variant": GRID}), how="cross"))
        elif job_set == "ffhqdev":
            parts.append(ffhq_dev)
        elif job_set == "gridtrain":  # addendum 09/12: the 15 grid paths of every image outside the test grid
            allimg = plan[plan.variant == "orig"][["image_id", "package", "path", "source"]]
            rest = allimg[~allimg.image_id.isin(set(images.image_id))]
            parts.append(rest.merge(pd.DataFrame({"variant": GRID}), how="cross"))
        elif job_set == "nullgrid":  # addendum 09/12 section 6: null set and unseen storage paths of the test grid
            from src.swaptest.explore_variants import NULL, UNSEEN
            chosen = images
            if PARAMETERS.get("null_fakes_only"):  # addendum 09/12 section 7: the 7B detector's fakes only
                chosen = images[images.image_id.isin(set(main.loc[main.label == 1, "image_id"]))]
            start, stop = PARAMETERS.get("null_variant_slice", [0, None])  # split one backbone across kernels
            parts.append(chosen.merge(pd.DataFrame({"variant": [*NULL, *UNSEEN][start:stop]}), how="cross"))
        elif job_set == "nullext":  # addendum 09/12 section 7: null set and unseen paths of the outside generators
            from src.swaptest.explore_variants import NULL, UNSEEN
            roots = {"sdxl_turbo": Path(PARAMETERS["sdxl_dir"]) if PARAMETERS.get("sdxl_dir") else find("sdxl_turbo", "dir")}
            for source, directory in PARAMETERS.get("ext_dirs", {}).items():
                roots[source] = Path(directory) if Path(directory).is_absolute() else find(directory, "dir")
            for source, root in roots.items():
                files = sorted(root.glob("*.png"))
                assert files, f"no PNGs for {source} under {root}"
                ext = pd.DataFrame({"image_id": [f"{source}/{f.name}" for f in files], "package": "file",
                                    "path": [str(f) for f in files], "source": source})
                parts.append(ext.merge(pd.DataFrame({"variant": [*NULL, *UNSEEN]}), how="cross"))
        elif job_set == "defense224":
            allimg = plan[plan.variant == "orig"][["image_id", "package", "path", "source"]]
            canon = [allimg.assign(variant=f"canon224__{v}") for v in ("orig", "jpeg244", "png112", "jpeg112")]
            canon.append(allimg[~allimg.image_id.isin(native)].assign(variant="canon224__png244"))
            canon.append(ffhq_p[["image_id", "package", "path", "source"]].merge(
                pd.DataFrame({"variant": [f"canon224__{v}" for v in ("png244", "jpeg244", "png112")]}), how="cross"))
            canon.append(images.merge(pd.DataFrame({"variant": [f"canon224__{v}" for v in GRID]}), how="cross"))
            parts += canon
        elif job_set in ("ext", "ext_defense", "ext_defense224"):
            prefix = {"ext": "", "ext_defense": "canon__", "ext_defense224": "canon224__"}[job_set]
            for source, directory in PARAMETERS["ext_dirs"].items():
                try:
                    root = Path(directory) if Path(directory).is_absolute() else find(directory, "dir")
                except AssertionError as exc:  # a source that failed upstream is reported, not fatal
                    print(f"skip external source {source}: {exc}", flush=True)
                    continue
                files = sorted(root.glob("*.png"))
                if not files:
                    print(f"skip external source {source}: no PNGs under {root}", flush=True)
                    continue
                ext = pd.DataFrame({"image_id": [f"{source}/{p.name}" for p in files], "package": "file",
                                    "path": [str(p) for p in files], "source": source})
                variants = [prefix + v for v in ("orig", "jpeg244", "png112", *GRID)]
                parts.append(ext.merge(pd.DataFrame({"variant": variants}), how="cross"))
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
        elif job_set in ("sdxl", "sdxl_defense"):
            root = Path(PARAMETERS["sdxl_dir"]) if PARAMETERS.get("sdxl_dir") else find("sdxl_turbo", "dir")
            files = sorted(root.glob("*.png"))
            sd = pd.DataFrame({"image_id": [f"sdxl_turbo/{p.name}" for p in files], "package": "file",
                               "path": [str(p) for p in files], "source": "sdxl_turbo"})
            variants = ["orig", "jpeg244", "png112", *GRID]
            if job_set == "sdxl_defense":  # input canonicalization of every test path (addendum sections 4 and 6)
                variants = [f"canon__{v}" for v in variants]
            parts.append(sd.merge(pd.DataFrame({"variant": variants}), how="cross"))
        else:
            raise ValueError(f"unknown job set {job_set!r}")
    jobs = pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame(columns=cols)
    if PARAMETERS.get("eval_only") and parts:
        from src.swaptest.explore_variants import EXTERNAL_SOURCES, NULL, PATHS, UNSEEN
        test_ids = set(images.image_id)
        val_reals = set(main.loc[(main.fold_group == 6) & (main.label == 0), "image_id"])
        keep = ((jobs.image_id.isin(test_ids) & jobs.variant.isin([*PATHS, "orig", *NULL, *UNSEEN]))
                | (jobs.image_id.isin(val_reals) & (jobs.variant == "orig")) | jobs.source.isin(EXTERNAL_SOURCES)
                | jobs.image_id.isin(set(ffhq_dev.image_id)))
        jobs = jobs[keep].reset_index(drop=True)
    if late:
        jobs = pd.concat([jobs, *late], ignore_index=True)[cols]
    if jobs.duplicated(["image_id", "variant"]).any():
        raise ValueError("duplicate (image, variant) pairs")
    return jobs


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
            if not (cache / "ViT-L-14.pt").exists():
                os.symlink(find("models/openai-clip/ViT-L-14.pt"), cache / "ViT-L-14.pt")
            sys.path.insert(0, str(repo))
            # The repo's CLIP code imports ftfy (text tokenizer) and pkg_resources.packaging (version
            # check); neither is on the image path. Shim them when the offline image lacks them.
            import importlib.util
            import types
            if importlib.util.find_spec("ftfy") is None:
                sys.modules["ftfy"] = types.SimpleNamespace(fix_text=lambda text: text)
                self.info["shim_ftfy"] = True
            try:
                import pkg_resources  # noqa: F401
            except ImportError:
                import packaging.version
                sys.modules["pkg_resources"] = types.SimpleNamespace(packaging=packaging)
                self.info["shim_pkg_resources"] = True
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
        elif name == "sp_dinov3lin":
            # Simplicity Prevails DINOv3-Linear: frozen DINOv3 ViT-7B/16, CLS of last_hidden_state, linear head
            # to 2 logits (models.py, _ClsTokenLinearModel), fp32 like test_vfm_baselines.py. Score = fake - real logit.
            from safetensors.torch import load_file
            from transformers import DINOv3ViTConfig, DINOv3ViTModel
            d0 = find("sp_dinov3lin/shard0.safetensors").parent
            d1 = find("sp_dinov3lin/shard1.safetensors").parent
            config = DINOv3ViTConfig.from_pretrained(str(d0))

            class SPLinear(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone = DINOv3ViTModel(config)
                    self.head = torch.nn.Linear(config.hidden_size, 2)

            with torch.device("cuda"):
                model = SPLinear()
            state = {**load_file(str(d0 / "shard0.safetensors"), device="cuda"),
                     **load_file(str(d1 / "shard1.safetensors"), device="cuda")}
            # The checkpoint keeps transformers' older layout, backbone.layer.N.*; transformers 5.x nests the
            # blocks as backbone.model.layer.N.* (pack meta check: 687 keys each side, only this prefix differs).
            expected = set(model.state_dict())
            renamed = {}
            for k, v in state.items():
                if k not in expected and k.startswith("backbone.layer."):
                    k = "backbone.model.layer." + k[len("backbone.layer."):]
                renamed[k] = v
            n_renamed = sum(a != b for a, b in zip(state, renamed))
            state = renamed
            missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
            mismatch = [k for k in expected & set(state) if tuple(state[k].shape) != tuple(model.state_dict()[k].shape)]
            self.info.update(missing_keys=missing, unexpected_keys=unexpected, shape_mismatch=mismatch,
                             n_state=len(state), n_renamed=n_renamed,
                             attn_implementation=getattr(config, "_attn_implementation", None))
            if missing or unexpected or mismatch:
                raise RuntimeError(f"checkpoint/model mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}, "
                                   f"shape {mismatch[:5]}")
            model.load_state_dict(state, strict=True)
            del state
            torch.cuda.empty_cache()
            self.model = model.eval()
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

            def forward(x):
                feats = self.model.backbone(pixel_values=x).last_hidden_state[:, 0].float()
                logits = self.model.head(feats)
                return (logits[:, 1] - logits[:, 0]).reshape(-1, 1)

            self.forward = forward
            # Config check: the conversion script's expected CLS values for the pretrained ViT-7B/16 on its
            # COCO test image (ToTensor, Resize((224, 224)), Normalize); holds if the frozen backbone is intact.
            from PIL import Image
            from torchvision import transforms
            tf = transforms.Compose([transforms.ToTensor(), transforms.Resize((224, 224), antialias=True),
                                     transforms.Normalize(mean, std)])
            img = tf(Image.open(d0 / "coco_000000039769.jpg").convert("RGB")).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                cls5 = self.model.backbone(pixel_values=img).last_hidden_state[0, 0, :5].float().cpu().tolist()
            expected = json.loads((d0 / "expected_cls5.json").read_text())
            self.info.update(coco_cls5=cls5, coco_cls5_max_abs_diff=max(abs(a - b) for a, b in zip(cls5, expected)))
            self.info["backbone_matches_pretrained"] = self.info["coco_cls5_max_abs_diff"] < 1e-3
            if not self.info["backbone_matches_pretrained"]:  # addendum 8.3: otherwise the detector is "not run"
                raise RuntimeError(f"COCO CLS check failed: {cls5} vs {expected}")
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

    first = {"npr": transforms.Resize((256, 256)),
             "sp_dinov3lin": transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                                                 transforms.CenterCrop(224)])}.get(encoder.name, transforms.CenterCrop(224))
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

    from src.swaptest.explore_worker import build_chunk

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(build_chunk, c, name if detector_mode else None, ROOTS) for c in chunks]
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
        if len(sample):  # job sets without AI-Face images (sdxl only) skip the check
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
