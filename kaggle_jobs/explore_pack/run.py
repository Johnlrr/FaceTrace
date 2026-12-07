"""Download the offline inputs of the exploratory addendum and write artifact_manifest.json.

models/clip-vit-large-patch14   openai/clip-vit-large-patch14 (transformers)
models/dinov2-large             facebook/dinov2-large (transformers)
models/dinov3-vitl16-timm       timm/vit_large_patch16_dinov3.lvd1689m (timm)
repos/UniversalFakeDetect       UnivFD code + pretrained_weights/fc_weights.pth
models/openai-clip/ViT-L-14.pt  OpenAI CLIP checkpoint used by UnivFD's clip.load
repos/NPR-DeepfakeDetection     NPR code + released checkpoint
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import traceback
import urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
RESULT: dict = {"stage": "start", "steps": {}}

HF = {
    "clip-vit-large-patch14": ("openai/clip-vit-large-patch14",
                               ["config.json", "preprocessor_config.json", "model.safetensors"]),
    "dinov2-large": ("facebook/dinov2-large", ["config.json", "preprocessor_config.json", "model.safetensors"]),
    "dinov3-vitl16-timm": ("timm/vit_large_patch16_dinov3.lvd1689m", None),
}
REPOS = {
    "UniversalFakeDetect": "https://github.com/WisconsinAIVision/UniversalFakeDetect.git",
    "NPR-DeepfakeDetection": "https://github.com/chuangchuangtan/NPR-DeepfakeDetection.git",
}
OPENAI_CLIP_L14 = ("https://openaipublic.azureedge.net/clip/models/"
                   "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def step(name, fn):
    try:
        RESULT["steps"][name] = {"ok": True, **(fn() or {})}
    except Exception:  # noqa: BLE001
        RESULT["steps"][name] = {"ok": False, "error": traceback.format_exc().splitlines()[-1]}
        (OUT / f"traceback_{name}.txt").write_text(traceback.format_exc())
    print(name, RESULT["steps"][name], flush=True)


def hf(name, repo, files):
    from huggingface_hub import HfApi, snapshot_download

    target = OUT / "models" / name
    revision = HfApi().model_info(repo).sha
    snapshot_download(repo, revision=revision, local_dir=target, allow_patterns=files)
    (target / "REVISION").write_text(revision + "\n")
    return {"repo": repo, "revision": revision}


def clone(name, url):
    target = OUT / "repos" / name
    subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)
    commit = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    subprocess.run(["rm", "-rf", str(target / ".git")], check=True)
    big = sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file() and p.stat().st_size > 1e6)
    return {"url": url, "commit": commit, "large_files": big}


def openai_clip():
    target = OUT / "models" / "openai-clip" / "ViT-L-14.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(OPENAI_CLIP_L14, target)
    expected = OPENAI_CLIP_L14.split("/")[-2]
    got = sha256(target)
    if got != expected:
        raise ValueError(f"ViT-L-14.pt sha256 {got} != {expected}")
    return {"sha256": got}


def main():
    for name, (repo, files) in HF.items():
        step(f"hf_{name}", lambda name=name, repo=repo, files=files: hf(name, repo, files))
    for name, url in REPOS.items():
        step(f"git_{name}", lambda name=name, url=url: clone(name, url))
    step("openai_clip_l14", openai_clip)
    manifest = {str(p.relative_to(OUT)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for root in ("models", "repos") for p in sorted((OUT / root).rglob("*")) if p.is_file()}
    (OUT / "artifact_manifest.json").write_text(json.dumps(manifest, indent=1))
    RESULT["files"] = len(manifest)
    RESULT["stage"] = "done" if all(s["ok"] for s in RESULT["steps"].values()) else "partial"


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        RESULT["stage"] = "failed"
        RESULT["error"] = traceback.format_exc().splitlines()[-1]
    (OUT / "result.json").write_text(json.dumps(RESULT, indent=1))
    print(json.dumps(RESULT, indent=1))
