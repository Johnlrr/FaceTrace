"""Offline pack for the RTX run of kaggle_jobs/explore_ext2 (addendum 08/12 section 6), on a CPU with internet.

Downloads the PixArt-Sigma XL 512 transformer and the pipeline parts that run on the GPU (VAE, scheduler,
model_index.json), encodes the 36 prompts once with the T5 text encoder on CPU (float32, stored as float16,
max_sequence_length 300, empty negative prompt), and downloads the YuNet face detector. T5 itself is not
packed. Output under /kaggle/working/pixart_pack: transformer/, pipeline/, embeds.pt, yunet.onnx,
artifact_manifest.json (sha256 of every file), result.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
PACK = OUT / "pixart_pack"
os.environ.setdefault("HF_HOME", "/tmp/hf")
T_REPO, T_REV = "PixArt-alpha/PixArt-Sigma-XL-2-512-MS", "76fb7eb5a9314bc1e4e479d2f13447517fca9be4"
P_REPO, P_REV = "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers", "2c17b4e85261cd549b4068d086b7c2ba9d468e9f"


AGES = ("young adult", "middle-aged", "elderly")  # same definitions as kaggle_jobs/explore_ext2/run.py
GENDERS = ("man", "woman")
GROUPS = ("Asian", "Black", "White", "Indian", "Middle Eastern", "Latino")
TEMPLATE = "a close-up portrait photograph of a {age} {group} {gender}, looking at the camera, plain background"
YUNET_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
)


def prompts() -> list[str]:
    return sorted({TEMPLATE.format(age=a, gender=g, group=r) for a in AGES for g in GENDERS for r in GROUPS})


def yunet(dst: Path) -> dict:
    for url in YUNET_URLS:
        try:
            urllib.request.urlretrieve(url, dst)
            if dst.stat().st_size > 100_000:
                return {"url": url, "sha256": sha256(dst), "bytes": dst.stat().st_size}
        except Exception as exc:  # noqa: BLE001
            print(f"yunet download failed from {url}: {exc!r}", flush=True)
    raise RuntimeError("could not download YuNet")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> dict:
    import torch
    from diffusers import PixArtSigmaPipeline
    from huggingface_hub import snapshot_download

    result: dict = {"stage": "download", "python": sys.version, "torch": torch.__version__}
    t0 = time.time()
    snapshot_download(T_REPO, revision=T_REV, allow_patterns=["transformer/*"], local_dir=PACK / "transformer_repo")
    snapshot_download(P_REPO, revision=P_REV, allow_patterns=["model_index.json", "scheduler/*", "vae/*", "tokenizer/*"],
                      local_dir=PACK / "pipeline")
    print(f"downloaded transformer and pipeline in {time.time() - t0:.0f}s", flush=True)
    result["stage"] = "encode"
    pipe = PixArtSigmaPipeline.from_pretrained(P_REPO, revision=P_REV, transformer=None, torch_dtype=torch.float32)
    unique = prompts()
    embeds = {}
    t1 = time.time()
    with torch.inference_mode():
        for i, text in enumerate(unique):
            pe, pm, ne, nm = pipe.encode_prompt(text, do_classifier_free_guidance=True, negative_prompt="",
                                                device="cpu", max_sequence_length=300)
            if not (torch.isfinite(pe).all() and torch.isfinite(ne).all()):
                raise RuntimeError(f"non-finite T5 embedding for {text!r}")
            embeds[text] = (pe.half(), pm, ne.half(), nm)
            el = time.time() - t1
            print(f"encoded {i + 1}/{len(unique)} {el:.0f}s eta {el / (i + 1) * (len(unique) - i - 1) / 60:.1f} min", flush=True)
    torch.save(embeds, PACK / "embeds.pt")
    del pipe
    result["stage"] = "yunet"
    yres = yunet(PACK / "yunet.onnx")
    files = sorted(p for p in PACK.rglob("*") if p.is_file() and ".cache" not in p.parts)
    manifest = {str(p.relative_to(OUT)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    (OUT / "artifact_manifest.json").write_text(json.dumps(manifest, indent=1))
    result.update(stage="done", transformer=dict(repo=T_REPO, revision=T_REV), pipeline=dict(repo=P_REPO, revision=P_REV),
                  prompts=len(unique), encoder_dtype="float32 on CPU, stored float16", yunet=yres,
                  pack_bytes=sum(v["bytes"] for v in manifest.values()), seconds=round(time.time() - t0, 1))
    return result


if __name__ == "__main__":
    try:
        RESULT = main()
    except BaseException:  # noqa: BLE001
        (OUT / "traceback.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        RESULT = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
    (OUT / "result.json").write_text(json.dumps(RESULT, indent=1, default=str))
    print(json.dumps(RESULT, indent=1, default=str))
