"""File-level metadata of an image, read from its raw bytes without decoding pixels.

Everything measured here is available to a detector "for free" (container format,
size, compression settings), which is exactly what a metadata shortcut exploits.
"""

from __future__ import annotations

import io
from pathlib import PurePosixPath
from typing import Any

from PIL import Image, JpegImagePlugin

# IJG / JPEG Annex K reference tables. Only their sums are used, so order does not matter.
STD_LUMINANCE = (
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
)

SUBSAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}

# PNG info keys that are image properties rather than embedded text.
_PNG_NON_TEXT = {"dpi", "gamma", "transparency", "icc_profile", "srgb", "chromaticity", "aspect", "exif"}

METADATA_COLUMNS = (
    "true_format",
    "extension",
    "extension_matches",
    "width",
    "height",
    "file_bytes",
    "bytes_per_pixel",
    "mode",
    "jpeg_quality",
    "jpeg_subsampling",
    "jpeg_progressive",
    "has_exif",
    "has_icc",
    "png_text_chunks",
)


def sniff_format(head: bytes) -> str:
    """Container format from magic bytes, independent of the file name."""
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:2] == b"BM":
        return "bmp"
    return "other"


def estimate_jpeg_quality(luminance_table: list[int] | tuple[int, ...] | None) -> float | None:
    """Invert IJG quality scaling from the luminance quantization table.

    IJG scales the reference table by S = 5000/Q (Q < 50) or 200 - 2Q (Q >= 50).
    The ratio of table sums recovers S; clipping at 1 makes Q >= ~98 approximate.
    """
    if not luminance_table:
        return None
    scale = 100.0 * sum(luminance_table) / sum(STD_LUMINANCE)
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return round(min(max(quality, 1.0), 100.0), 1)


def _extension(name: str) -> str:
    suffix = PurePosixPath(name).suffix.lower().lstrip(".")
    return {"jpg": "jpeg", "jpe": "jpeg"}.get(suffix, suffix)


def image_metadata(data: bytes, name: str = "") -> dict[str, Any]:
    """Metadata of one encoded image; `name` is only used for its extension."""
    true_format = sniff_format(data[:16])
    extension = _extension(name)
    row: dict[str, Any] = dict.fromkeys(METADATA_COLUMNS)
    row.update(
        true_format=true_format,
        extension=extension,
        extension_matches=(extension == true_format) if extension else None,
        file_bytes=len(data),
    )
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        info = image.info
        row.update(
            width=width,
            height=height,
            bytes_per_pixel=len(data) / float(width * height),
            mode=image.mode,
            has_exif=bool(info.get("exif")),
            has_icc=bool(info.get("icc_profile")),
        )
        if true_format == "jpeg":
            tables = getattr(image, "quantization", None) or {}
            row["jpeg_quality"] = estimate_jpeg_quality(tables.get(0))
            row["jpeg_subsampling"] = SUBSAMPLING.get(JpegImagePlugin.get_sampling(image), "other")
            row["jpeg_progressive"] = bool(info.get("progressive") or info.get("progression"))
        elif true_format == "png":
            row["png_text_chunks"] = sum(1 for key in info if key not in _PNG_NON_TEXT)
    return row
