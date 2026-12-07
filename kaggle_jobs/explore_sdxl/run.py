"""Generate the SDXL-Turbo source of docs/ADDENDUM_20261207.md section 6 (fixed prompts and seeds)."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")
IMAGES = OUT / "sdxl_turbo"
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
AGES = ("young adult", "middle-aged", "elderly")
GENDERS = ("man", "woman")
GROUPS = ("Asian", "Black", "White", "Indian", "Middle Eastern", "Latino")
TEMPLATE = "a close-up portrait photograph of a {age} {group} {gender}, looking at the camera, plain background"


def main() -> dict:
    import pandas as pd
    import torch
    from diffusers import AutoPipelineForText2Image
    from huggingface_hub import HfApi

    combos = list(itertools.product(AGES, GENDERS, GROUPS))
    n = int(PARAMETERS.get("n_images", 1000))
    rows = []
    for seed in range(n):
        age, gender, group = combos[seed % len(combos)]
        rows.append(dict(seed=seed, file=f"{seed:04d}.png", prompt=TEMPLATE.format(age=age, gender=gender, group=group)))
    prompts = pd.DataFrame(rows)
    revision = HfApi().model_info("stabilityai/sdxl-turbo").sha
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", revision=revision,
                                                     torch_dtype=torch.float16, variant="fp16").to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    IMAGES.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for i in range(0, n, 4):
        part = prompts.iloc[i:i + 4]
        generators = [torch.Generator("cuda").manual_seed(int(s)) for s in part.seed]
        images = pipe(prompt=part.prompt.tolist(), num_inference_steps=1, guidance_scale=0.0,
                      height=512, width=512, generator=generators).images
        for image, name in zip(images, part.file):
            image.save(IMAGES / name, format="PNG", compress_level=6)
        if i % 80 == 0:
            print(f"{i + len(part)}/{n} {time.time() - start:.0f}s", flush=True)
    prompts["sha256"] = [hashlib.sha256((IMAGES / f).read_bytes()).hexdigest() for f in prompts.file]
    prompts.to_csv(OUT / "prompts.csv", index=False)
    return {"stage": "done", "model": "stabilityai/sdxl-turbo", "revision": revision, "images": n,
            "seconds": round(time.time() - start, 1), "gpu": torch.cuda.get_device_name(0),
            "settings": {"steps": 1, "guidance_scale": 0.0, "size": 512, "dtype": "float16"}}


if __name__ == "__main__":
    try:
        result = main()
    except BaseException:  # noqa: BLE001
        (OUT / "traceback.txt").write_text(traceback.format_exc())
        result = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
