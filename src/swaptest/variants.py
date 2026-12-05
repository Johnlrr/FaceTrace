"""Image variants of the swap test and the training intervention (PREREGISTRATION.md section 3).

Every operation works on files: a variant is decoded from the original bytes, processed
with Pillow, encoded (PNG or JPEG 95, 4:2:0, baseline) and decoded again, before the
model's own resize to 224. Variant names are shared by code and result files:

  orig     the original file
  png244   244 px, saved PNG (for sources that are already 244 px, the original pixels)
  jpeg244  png244 saved as JPEG quality 95, 4:2:0, baseline
  png112   112 px, saved PNG; FFHQ goes 1024 -> 244 -> 112, every other source is resized
           from its original pixels (imdb_wiki and the PNG 244 sources: 244 -> 112)

Which (image, variant) pairs exist, and which pairs reuse the features of another
variant because their pixels are identical, is decided by `extraction_plan`.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import pandas as pd
from PIL import Image

VARIANTS = ("orig", "png244", "jpeg244", "png112")
BASE_SIZE = 244
SMALL_SIZE = 112
MODEL_SIZE = 224
JPEG_SETTINGS = {"quality": 95, "subsampling": 2, "progressive": False, "optimize": False}
PNG_SETTINGS = {"optimize": False, "compress_level": 6}
RESAMPLE = Image.Resampling.BICUBIC

# The four fake sources that are PNG 244 px in their original form (section 2).
CLEAN_FAKE_SOURCES = ("commercial_tools", "stylegan3", "StableDiffusion1.5", "StableDiffusion_Inpainting")
FFHQ_SOURCE = "ffhq"
# Trial fake source of the development fold (fold 5 validation, PNG 256). Its jpeg244 is
# extracted separately, only for the dry run of the swap test (PREREGISTRATION.md section 10).
DEV_TRIAL_SOURCE = "STARGAN"


def decode(data: bytes) -> Image.Image:
    """Decode file bytes to an RGB image with its pixels loaded."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        return image.convert("RGB")


def resize(image: Image.Image, size: int) -> Image.Image:
    """Square bicubic resize. Pillow scales the filter support when shrinking (antialias)."""
    if image.size == (size, size):
        return image.copy()
    return image.resize((size, size), resample=RESAMPLE)


def encode_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", **PNG_SETTINGS)
    return buffer.getvalue()


def encode_jpeg95(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", **JPEG_SETTINGS)
    return buffer.getvalue()


@dataclass(frozen=True)
class VariantFile:
    """A variant as a file: its bytes (what a metadata reader sees) and decoded pixels."""

    data: bytes
    image: Image.Image


def _png244(original: Image.Image, source: str) -> Image.Image:
    # FFHQ: 1024 -> 244. Other sources: resize only if the side is not already 244.
    return resize(original, BASE_SIZE)


def make_variant(original_bytes: bytes, variant: str, source: str) -> VariantFile:
    """Build one variant from the original file bytes of an image of `source`."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if variant == "orig":
        if source == FFHQ_SOURCE:
            raise ValueError("FFHQ has no orig variant in the design (only png244, jpeg244, png112)")
        return VariantFile(original_bytes, decode(original_bytes))
    original = decode(original_bytes)
    if original.width != original.height:
        raise ValueError(f"expected a square image, got {original.size}")
    if variant == "png244":
        data = encode_png(_png244(original, source))
    elif variant == "jpeg244":
        if source not in (FFHQ_SOURCE, DEV_TRIAL_SOURCE, *CLEAN_FAKE_SOURCES):
            raise ValueError(f"jpeg244 is only defined for FFHQ and the PNG 244 sources, not {source}")
        data = encode_jpeg95(decode(encode_png(_png244(original, source))))
    else:  # png112
        start = _png244(original, source) if source == FFHQ_SOURCE else original
        data = encode_png(resize(start, SMALL_SIZE))
    return VariantFile(data, decode(data))


def model_input(image: Image.Image) -> Image.Image:
    """Model resize, shared by DINOv3 and the radial spectrum: straight to 224, bicubic, no crop."""
    return resize(image, MODEL_SIZE)


# ---------------------------------------------------------------------------------------
# Which pairs exist


def _native_244(row) -> bool:
    return int(row["width"]) == BASE_SIZE and int(row["height"]) == BASE_SIZE


def extraction_plan(main: pd.DataFrame, ffhq: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every logical (image, variant) pair, with `extract_as`: the variant whose features it uses.

    `main` is manifests/aiface_main.csv; `ffhq` maps a list name ("prereg", "dev") to its
    manifest. A png244 of an image that is already 244 px has the original's pixels (a PNG
    of a decoded JPEG holds exactly the decoded pixels), so it reuses the orig features.
    Columns: image_id, package, path, source, label, ffhq_list, variant, extract_as.
    """
    rows = []
    for row in main.to_dict("records"):
        base = {"image_id": row["image_id"], "package": row["package"], "path": row["path"],
                "source": row["generator"], "label": int(row["label"]), "ffhq_list": ""}
        native = _native_244(row)
        rows.append({**base, "variant": "orig", "extract_as": "orig"})
        rows.append({**base, "variant": "png244", "extract_as": "orig" if native else "png244"})
        rows.append({**base, "variant": "png112", "extract_as": "png112"})
        if row["generator"] in CLEAN_FAKE_SOURCES:
            if not native:
                raise ValueError(f"{row['image_id']}: clean source is not 244 px")
            rows.append({**base, "variant": "jpeg244", "extract_as": "jpeg244"})
    for name, table in ffhq.items():
        for row in table.to_dict("records"):
            base = {"image_id": row["image_id"], "package": "ffhq", "path": row["path"],
                    "source": FFHQ_SOURCE, "label": 0, "ffhq_list": name}
            for variant in ("png244", "jpeg244", "png112"):
                rows.append({**base, "variant": variant, "extract_as": variant})
    plan = pd.DataFrame(rows)
    if plan.duplicated(["image_id", "variant"]).any():
        raise ValueError("an image appears twice (FFHQ lists must be disjoint)")
    return plan


def dev_trial_jobs(main: pd.DataFrame) -> pd.DataFrame:
    """Extra pairs for the development dry run: jpeg244 of every STARGAN image."""
    trial = main[main["generator"] == DEV_TRIAL_SOURCE]
    return pd.DataFrame({"image_id": trial["image_id"], "package": trial["package"], "path": trial["path"],
                         "source": DEV_TRIAL_SOURCE, "label": trial["label"].astype(int), "ffhq_list": "",
                         "variant": "jpeg244"}).reset_index(drop=True)


def extraction_jobs(plan: pd.DataFrame) -> pd.DataFrame:
    """The pairs that really go through DINOv3 (one row per image and extracted variant)."""
    jobs = plan[plan["variant"] == plan["extract_as"]]
    return jobs.drop(columns=["extract_as"]).reset_index(drop=True)
