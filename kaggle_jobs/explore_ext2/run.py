"""External sources of docs/ADDENDUM_20261208.md section 6, on a T4 with internet.

1. PixArt-Sigma XL 512 (PixArt-alpha/PixArt-Sigma-XL-2-512-MS): the 36 SDXL-Turbo prompt templates,
   seeds 0..n-1, 512 x 512, 20 steps, guidance 4.5, fp16. Prompts are encoded once (T5), then the
   text encoder is freed.
2. Face alignment of the PixArt images and of the 1,000 SDXL-Turbo images (kernel source
   facetrace-explore-batch1, sdxl_gen/sdxl_turbo): OpenCV YuNet 5-point landmarks, FFHQ crop recipe
   (centre, orientation and size from the eyes and the mouth midpoint), 244 px PNG. Images without
   a detected face (score >= 0.6) are dropped and counted.

Outputs under /kaggle/working: pixart_sigma/*.png (512 px), ext/sdxl_turbo_aligned/*.png,
ext/pixart_sigma_aligned/*.png, prompts.csv, align_report.csv, result.json.
"""

from __future__ import annotations

import glob
import hashlib
import itertools
import json
import os
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np

PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
OUT = Path("/kaggle/working")
os.environ.setdefault("HF_HOME", "/tmp/hf")
AGES = ("young adult", "middle-aged", "elderly")
GENDERS = ("man", "woman")
GROUPS = ("Asian", "Black", "White", "Indian", "Middle Eastern", "Latino")
TEMPLATE = "a close-up portrait photograph of a {age} {group} {gender}, looking at the camera, plain background"
YUNET_URLS = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
)
OUT_SIZE, SCORE = 244, 0.6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompts_table(n: int):
    import pandas as pd
    combos = list(itertools.product(AGES, GENDERS, GROUPS))
    rows = []
    for seed in range(n):
        age, gender, group = combos[seed % len(combos)]
        rows.append(dict(seed=seed, file=f"{seed:04d}.png", prompt=TEMPLATE.format(age=age, gender=gender, group=group)))
    return pd.DataFrame(rows)


def find_pack() -> Path | None:
    """pixart_pack of kaggle_jobs/explore_ext2_pack, when attached (offline RTX run)."""
    hits = sorted({h for d in range(6) for h in glob.glob("/kaggle/input/" + "*/" * d + "pixart_pack/embeds.pt")})
    assert len(hits) <= 1, f"several PixArt packs: {hits}"
    return Path(hits[0]).parent if hits else None


def generate_pixart_offline(pack: Path, n: int, result: dict) -> Path:
    """Same images as generate_pixart, from packed weights and T5 embeddings (encoded on CPU in float32)."""
    import torch
    from diffusers import PixArtSigmaPipeline, Transformer2DModel

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    meta = json.loads((pack.parent / "result.json").read_text()) if (pack.parent / "result.json").exists() else {}
    result["pixart"] = {"pack": str(pack), "transformer": meta.get("transformer"), "pipeline": meta.get("pipeline"),
                        "embeddings": meta.get("encoder_dtype", "packed")}
    transformer = Transformer2DModel.from_pretrained(pack / "transformer_repo", subfolder="transformer", torch_dtype=torch.float16)
    pipe = PixArtSigmaPipeline.from_pretrained(pack / "pipeline", transformer=transformer, text_encoder=None,
                                               tokenizer=None, torch_dtype=torch.float16)
    embeds = torch.load(pack / "embeds.pt")
    return run_pixart(pipe, embeds, n, result)


def run_pixart(pipe, embeds: dict, n: int, result: dict) -> Path:
    import torch

    prompts = prompts_table(n)
    missing = set(prompts.prompt) - set(embeds)
    if missing:
        raise KeyError(f"no embedding for {sorted(missing)[:3]}")
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    out = OUT / "pixart_sigma"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for _, row in prompts.iterrows():
        pe, pm, ne, nm = (t.to("cuda") for t in embeds[row.prompt])
        pe, ne = pe.half(), ne.half()
        gen = torch.Generator("cuda").manual_seed(int(row.seed))
        image = pipe(prompt=None, negative_prompt=None, prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne,
                     negative_prompt_attention_mask=nm, num_inference_steps=20, guidance_scale=4.5,
                     height=512, width=512, generator=gen, use_resolution_binning=False).images[0]
        image.save(out / row.file, format="PNG", compress_level=6)
        if row.seed % 50 == 0:
            el = time.time() - start
            print(f"pixart {row.seed + 1}/{n} {el:.0f}s eta {el / (row.seed + 1) * (n - row.seed - 1) / 60:.1f} min", flush=True)
    prompts["sha256"] = [sha256(out / f) for f in prompts.file]
    prompts.to_csv(OUT / "prompts.csv", index=False)
    result["pixart"].update(images=n, seconds=round(time.time() - start, 1), steps=20, guidance_scale=4.5, size=512,
                            dtype="float16", gpu=torch.cuda.get_device_name(0))
    del pipe
    torch.cuda.empty_cache()
    return out


def generate_pixart(n: int, result: dict) -> Path:
    import torch
    from diffusers import PixArtSigmaPipeline, Transformer2DModel
    from huggingface_hub import HfApi

    api = HfApi()
    t_repo, p_repo = "PixArt-alpha/PixArt-Sigma-XL-2-512-MS", "PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers"
    t_rev, p_rev = api.model_info(t_repo).sha, api.model_info(p_repo).sha
    result["pixart"] = {"transformer": t_repo, "transformer_revision": t_rev, "pipeline": p_repo, "pipeline_revision": p_rev}
    transformer = Transformer2DModel.from_pretrained(t_repo, subfolder="transformer", revision=t_rev, torch_dtype=torch.float16)
    pipe = PixArtSigmaPipeline.from_pretrained(p_repo, transformer=transformer, revision=p_rev, torch_dtype=torch.float16)
    prompts = prompts_table(n)
    unique = sorted(prompts.prompt.unique())
    pipe.text_encoder.to("cuda")
    embeds = {}
    with torch.inference_mode():
        for text in unique:
            pe, pm, ne, nm = pipe.encode_prompt(text, do_classifier_free_guidance=True, negative_prompt="",
                                                device="cuda", max_sequence_length=300)
            if not (torch.isfinite(pe).all() and torch.isfinite(ne).all()):
                raise RuntimeError(f"non-finite T5 embedding for {text!r}")
            embeds[text] = (pe.cpu(), pm.cpu(), ne.cpu(), nm.cpu())
    pipe.text_encoder.to("cpu")
    del pipe.text_encoder
    pipe.text_encoder = None
    torch.cuda.empty_cache()
    pipe.transformer.to("cuda")
    pipe.vae.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    out = OUT / "pixart_sigma"
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for _, row in prompts.iterrows():
        pe, pm, ne, nm = (t.to("cuda") for t in embeds[row.prompt])
        gen = torch.Generator("cuda").manual_seed(int(row.seed))
        image = pipe(prompt=None, negative_prompt=None, prompt_embeds=pe, prompt_attention_mask=pm, negative_prompt_embeds=ne,
                     negative_prompt_attention_mask=nm, num_inference_steps=20, guidance_scale=4.5,
                     height=512, width=512, generator=gen, use_resolution_binning=False).images[0]
        image.save(out / row.file, format="PNG", compress_level=6)
        if row.seed % 50 == 0:
            el = time.time() - start
            print(f"pixart {row.seed + 1}/{n} {el:.0f}s eta {el / (row.seed + 1) * (n - row.seed - 1) / 60:.1f} min", flush=True)
    prompts["sha256"] = [sha256(out / f) for f in prompts.file]
    prompts.to_csv(OUT / "prompts.csv", index=False)
    result["pixart"].update(images=n, seconds=round(time.time() - start, 1), steps=20, guidance_scale=4.5, size=512,
                            dtype="float16", gpu=torch.cuda.get_device_name(0))
    del pipe
    torch.cuda.empty_cache()
    return out


def yunet(result: dict) -> Path:
    path = Path("/tmp/yunet.onnx")
    for url in YUNET_URLS:
        try:
            urllib.request.urlretrieve(url, path)
            if path.stat().st_size > 100_000:
                result["yunet"] = {"url": url, "sha256": sha256(path), "bytes": path.stat().st_size}
                return path
        except Exception as exc:  # noqa: BLE001
            print(f"yunet download failed from {url}: {exc!r}", flush=True)
    raise RuntimeError("could not download YuNet")


def ffhq_quad(eye_l, eye_r, mouth_l, mouth_r) -> tuple[np.ndarray, float]:
    """FFHQ crop rectangle (ffhq-dataset/download_ffhq.py) from image-left/right eye and mouth points."""
    eye_avg = (eye_l + eye_r) * 0.5
    eye_to_eye = eye_r - eye_l
    mouth_avg = (mouth_l + mouth_r) * 0.5
    eye_to_mouth = mouth_avg - eye_avg
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    return quad, float(np.hypot(*x) * 2)


def align_dir(src: Path, dst: Path, detector, report: list, name: str) -> None:
    import cv2
    from PIL import Image

    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.png")):
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(bgr)
        if faces is None or len(faces) == 0:
            report.append(dict(source=name, file=path.name, kept=False, score=np.nan, faces=0))
            continue
        f = faces[np.argmax(faces[:, -1])]
        # YuNet: right eye (image left), left eye, nose tip, right mouth corner (image left), left mouth corner
        eye_l, eye_r, mouth_l, mouth_r = f[4:6], f[6:8], f[10:12], f[12:14]
        quad, qsize = ffhq_quad(eye_l.astype(float), eye_r.astype(float), mouth_l.astype(float), mouth_r.astype(float))
        rgb = np.asarray(Image.open(path).convert("RGB"))
        pad = int(np.ceil(max(0.0, -quad.min(), quad[:, 0].max() - w, quad[:, 1].max() - h))) + 4
        padded = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        q = (quad + pad).flatten()
        big = Image.fromarray(padded).transform((OUT_SIZE * 4, OUT_SIZE * 4), Image.Transform.QUAD, q,
                                                Image.Resampling.BILINEAR)
        out = big.resize((OUT_SIZE, OUT_SIZE), Image.Resampling.BICUBIC)
        out.save(dst / path.name, format="PNG", compress_level=6)
        report.append(dict(source=name, file=path.name, kept=True, score=float(f[-1]), faces=int(len(faces)),
                           crop_px=round(qsize, 1), padded=pad > 4))


def main() -> dict:
    import cv2
    import pandas as pd

    import torch

    n = int(PARAMETERS.get("n_images", 1000))
    result: dict = {"stage": "generate", "parameters": PARAMETERS, "gpu": torch.cuda.get_device_name(0)}
    pack = find_pack()
    if PARAMETERS.get("skip_generate"):
        pixart = None
    elif pack is not None:
        pixart = generate_pixart_offline(pack, n, result)
    else:
        pixart = generate_pixart(n, result)
    result["stage"] = "align"
    if pack is not None:
        model = pack / "yunet.onnx"
        result["yunet"] = {"path": str(model), "sha256": sha256(model)}
    else:
        model = yunet(result)
    detector = cv2.FaceDetectorYN.create(str(model), "", (512, 512), SCORE, 0.3, 5000)
    sdxl = sorted({h for d in range(6) for h in glob.glob("/kaggle/input/" + "*/" * d + "sdxl_gen/sdxl_turbo")})
    assert len(sdxl) == 1, f"expected one sdxl_gen/sdxl_turbo, found {sdxl}"
    report: list = []
    align_dir(Path(sdxl[0]), OUT / "ext/sdxl_turbo_aligned", detector, report, "sdxl_turbo_aligned")
    if pixart is not None:
        align_dir(pixart, OUT / "ext/pixart_sigma_aligned", detector, report, "pixart_sigma_aligned")
    rep = pd.DataFrame(report)
    rep.to_csv(OUT / "align_report.csv", index=False)
    result["align"] = {s: {"kept": int(g.kept.sum()), "dropped": int((~g.kept).sum()),
                           "padded": int(g.get("padded", pd.Series(False)).fillna(False).sum())}
                       for s, g in rep.groupby("source")}
    result["opencv"] = cv2.__version__
    result["stage"] = "done"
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
