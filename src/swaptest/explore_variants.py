"""Image variants of the exploratory addendum (docs/ADDENDUM_20261207.md, sections 3-6).

Names (all built from the original file bytes, like variants.make_variant):

  orig, png244, png112, jpeg244   as in variants.py; jpeg244 is also defined here for the
                                  sources variants.py does not cover (JPEG 95 of png244)
  jpeg112                         JPEG 95 of the png112 pixels
  jpegq{q}                        JPEG quality q (4:2:0, baseline) of the base image
  webpq{q}                        lossy WebP quality q (method 4) of the base image
  png{s}                          PNG of the base image resized to s px (bicubic)
  png112_jpegq75, png160_jpegq85  resize, then JPEG at that quality
  canon__{v}                      input canonicalization C applied to variant v:
                                  resize to 112 px, JPEG 90 (4:2:0, baseline), decode
  canon224__{v}                   the same at 224 px (docs/ADDENDUM_20261208.md section 5)

External fake sources (SDXL-Turbo, and the aligned sources of docs/ADDENDUM_20261208.md
section 6) are PNG files resized to 244 px that play the role of a native file.

The base image of the grid is the png244 pixels (fakes, FFHQ, SDXL-Turbo) or the original
244 px JPEG file (imdb_wiki), i.e. the real-like or fake-like 244 px image of the swap test.
"""

from __future__ import annotations

import io
import re

from PIL import Image

from .variants import (CLEAN_FAKE_SOURCES, DEV_TRIAL_SOURCE, FFHQ_SOURCE, MODEL_SIZE, PNG_SETTINGS,
                       VariantFile, decode, encode_png, make_variant, resize)

SDXL_SOURCE = "sdxl_turbo"
EXTERNAL_SOURCES = (SDXL_SOURCE, "sdxl_turbo_aligned", "pixart_sigma_aligned")
GRID = ("jpegq100", "jpegq90", "jpegq80", "jpegq70", "jpegq60", "jpegq50",
        "webpq90", "webpq75", "webpq50",
        "png64", "png96", "png160", "png200",
        "png112_jpegq75", "png160_jpegq85")
# Fixed order of the 18 paths of section 3 (existing three first).
PATHS = ("png244", "jpeg244", "png112", *GRID)
# docs/ADDENDUM_20261209.md section 6: content-neutral null set (lossless PNG, storage unchanged)
# and storage paths outside the 18.
NULL = ("null_flip",
        *(f"null_sh{d}{k}" for d in (1, 2) for k in "lrud"),
        *(f"null_flipsh1{k}" for k in "lrud"),
        "null_brp1", "null_brm1", "null_brp2", "null_brm2")
UNSEEN = ("jpegq85", "jpegq40", "webpq60", "webpq30", "png128", "png128_jpegq65")
CANON_SIZE, CANON_QUALITY = 112, 90
CANON_PREFIXES = {"canon__": CANON_SIZE, "canon224__": 224}
_OFFICIAL = {"orig", "png244", "jpeg244", "png112"}


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, subsampling=2, progressive=False, optimize=False)
    return buffer.getvalue()


def encode_webp(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="WEBP", quality=quality, method=4, lossless=False)
    return buffer.getvalue()


def _png244(original: Image.Image) -> Image.Image:
    return decode(encode_png(resize(original, 244)))


def _base(original_bytes: bytes, source: str) -> Image.Image:
    original = decode(original_bytes)
    if source == "imdb_wiki":
        if original.size != (244, 244):
            raise ValueError(f"imdb_wiki base must be the 244 px original, got {original.size}")
        return original
    return _png244(original)


def _sdxl_bytes(original_bytes: bytes) -> bytes:
    """SDXL-Turbo 512 px PNG -> the 244 px PNG that plays the role of a native file."""
    return encode_png(resize(decode(original_bytes), 244))


def make(original_bytes: bytes, variant: str, source: str) -> VariantFile:
    for prefix, size in CANON_PREFIXES.items():
        if variant.startswith(prefix):
            inner = make(original_bytes, variant[len(prefix):], source)
            data = encode_jpeg(resize(inner.image, size), CANON_QUALITY)
            return VariantFile(data, decode(data))
    if source in EXTERNAL_SOURCES:
        original_bytes, source = _sdxl_bytes(original_bytes), "sdxl_as_png244"
        if variant == "orig":
            return VariantFile(original_bytes, decode(original_bytes))
    official_ok = source in (FFHQ_SOURCE, DEV_TRIAL_SOURCE, *CLEAN_FAKE_SOURCES) or variant != "jpeg244"
    if variant in _OFFICIAL and official_ok and source != "sdxl_as_png244":
        return make_variant(original_bytes, variant, source)
    original = decode(original_bytes)
    if variant == "png244":
        data = encode_png(resize(original, 244))
    elif variant == "jpeg244":
        data = encode_jpeg(_png244(original), 95)
    elif variant in ("png112", "jpeg112"):
        start = _png244(original) if source == FFHQ_SOURCE else original
        small = decode(encode_png(resize(start, 112)))
        data = encode_png(small) if variant == "png112" else encode_jpeg(small, 95)
    else:
        base = _base(original_bytes, "imdb_wiki" if source == "imdb_wiki" else "png")
        data = _grid(base, variant)
    return VariantFile(data, decode(data))


def _shift(image: Image.Image, dx: int, dy: int) -> Image.Image:
    """Translate by (dx, dy) pixels, replicating the edge rows and columns."""
    import numpy as np
    a = np.asarray(image.convert("RGB"))
    h, w = a.shape[:2]
    rows = np.clip(np.arange(h) - dy, 0, h - 1)
    cols = np.clip(np.arange(w) - dx, 0, w - 1)
    return Image.fromarray(a[rows][:, cols])


def _null(base: Image.Image, variant: str) -> Image.Image:
    import numpy as np
    step = {"l": (-1, 0), "r": (1, 0), "u": (0, -1), "d": (0, 1)}
    image = base.convert("RGB")
    if variant == "null_flip":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if m := re.fullmatch(r"null_sh([12])([lrud])", variant):
        dx, dy = step[m[2]]
        return _shift(image, dx * int(m[1]), dy * int(m[1]))
    if m := re.fullmatch(r"null_flipsh1([lrud])", variant):
        return _shift(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), *step[m[1]])
    if m := re.fullmatch(r"null_br([pm])([12])", variant):
        delta = int(m[2]) * (1 if m[1] == "p" else -1)
        return Image.fromarray(np.clip(np.asarray(image).astype(np.int16) + delta, 0, 255).astype(np.uint8))
    raise ValueError(f"unknown null variant {variant!r}")


def _grid(base: Image.Image, variant: str) -> bytes:
    if variant.startswith("null_"):
        return encode_png(_null(base, variant))
    if m := re.fullmatch(r"jpegq(\d+)", variant):
        return encode_jpeg(base, int(m[1]))
    if m := re.fullmatch(r"webpq(\d+)", variant):
        return encode_webp(base, int(m[1]))
    if m := re.fullmatch(r"png(\d+)", variant):
        return encode_png(resize(base, int(m[1])))
    if m := re.fullmatch(r"png(\d+)_jpegq(\d+)", variant):
        return encode_jpeg(resize(base, int(m[1])), int(m[2]))
    raise ValueError(f"unknown variant {variant!r}")


def model_input(image: Image.Image) -> Image.Image:
    """Backbones: straight resize to 224, as variants.model_input."""
    return resize(image, MODEL_SIZE)


def detector_input(image: Image.Image, detector: str) -> Image.Image:
    """Published detectors, following their official test transforms.

    univfd: CenterCrop(224) (validate.py); images smaller than 224 px are first resized to
            224 (bicubic) instead of zero-padded, a documented deviation.
    npr:    Resize((256, 256)) without crop (test.py, settings for mixed image sizes).
    sp_dinov3lin: Resize(256, bicubic) then CenterCrop(224) (Simplicity Prevails models.py, DINO transform),
            with torchvision's own functions on the PIL image.
    """
    if detector == "npr":
        return image.resize((256, 256), resample=Image.Resampling.BILINEAR)
    if detector == "sp_dinov3lin":
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as TF
        return TF.center_crop(TF.resize(image, 256, interpolation=InterpolationMode.BICUBIC), 224)
    if detector != "univfd":
        raise ValueError(f"unknown detector {detector!r}")
    if min(image.size) < MODEL_SIZE:
        return resize(image, MODEL_SIZE)
    left = (image.width - MODEL_SIZE) // 2
    top = (image.height - MODEL_SIZE) // 2
    return image.crop((left, top, left + MODEL_SIZE, top + MODEL_SIZE))


__all__ = ["CANON_PREFIXES", "EXTERNAL_SOURCES", "GRID", "PATHS", "SDXL_SOURCE", "PNG_SETTINGS", "make", "model_input", "detector_input"]
