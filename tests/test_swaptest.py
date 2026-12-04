import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.audit.metadata import image_metadata
from src.swaptest import variants as V


def _image_bytes(size: int, fmt: str, seed: int = 0, **save) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format=fmt, **save)
    return buffer.getvalue()


def _pixels(image: Image.Image) -> np.ndarray:
    return np.asarray(image)


def test_png_of_a_jpeg_keeps_decoded_pixels():
    jpeg = _image_bytes(244, "JPEG", quality=95)
    png = V.make_variant(jpeg, "png244", "imdb_wiki")
    assert image_metadata(png.data)["true_format"] == "png"
    assert np.array_equal(_pixels(png.image), _pixels(V.decode(jpeg)))


def test_jpeg244_is_quality_95_420_baseline():
    original = _image_bytes(244, "PNG")
    out = V.make_variant(original, "jpeg244", "stylegan3")
    meta = image_metadata(out.data)
    assert meta["true_format"] == "jpeg"
    assert meta["jpeg_quality"] == 95.0
    assert meta["jpeg_subsampling"] == "4:2:0"
    assert meta["jpeg_progressive"] is False
    assert out.image.size == (244, 244)


@pytest.mark.parametrize(("size", "source"), [(244, "stylegan3"), (160, "STGAN"), (1024, "STYLEGAN"), (112, "DCFACe")])
def test_sizes(size, source):
    original = _image_bytes(size, "PNG")
    assert V.make_variant(original, "png244", source).image.size == (244, 244)
    small = V.make_variant(original, "png112", source)
    assert small.image.size == (112, 112)
    assert image_metadata(small.data)["true_format"] == "png"


def test_native_244_png_variant_is_the_original():
    original = _image_bytes(244, "PNG")
    assert np.array_equal(_pixels(V.make_variant(original, "png244", "stylegan3").image), _pixels(V.decode(original)))


def test_ffhq_goes_through_244_before_112():
    original = _image_bytes(1024, "PNG")
    via_244 = V.resize(V.resize(V.decode(original), 244), 112)
    out = V.make_variant(original, "png112", "ffhq")
    assert np.array_equal(_pixels(out.image), _pixels(via_244))
    direct = V.resize(V.decode(original), 112)
    assert not np.array_equal(_pixels(out.image), _pixels(direct))


def test_ffhq_jpeg_is_the_png244_saved_as_jpeg():
    original = _image_bytes(1024, "PNG")
    png = V.make_variant(original, "png244", "ffhq")
    jpeg = V.make_variant(original, "jpeg244", "ffhq")
    assert np.array_equal(_pixels(jpeg.image), _pixels(V.decode(V.encode_jpeg95(png.image))))


def test_jpeg244_refused_for_other_sources():
    with pytest.raises(ValueError):
        V.make_variant(_image_bytes(256, "PNG"), "jpeg244", "AttGAN")


def test_extraction_plan_matches_design_counts():
    main = pd.read_csv("manifests/aiface_main.csv")
    ffhq = {"prereg": pd.read_csv("manifests/ffhq_prereg.csv"), "dev": pd.read_csv("manifests/ffhq_dev.csv")}
    jobs = V.extraction_jobs(V.extraction_plan(main, ffhq))
    counts = jobs.groupby("variant").size().to_dict()
    assert counts == {"orig": 47_356, "png244": 17_000 + 1_300, "png112": 47_356 + 1_300, "jpeg244": 6_678 + 1_300}
    assert len(jobs) == 122_290
