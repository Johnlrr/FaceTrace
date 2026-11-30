"""Tests for src/audit: path parsing, identity keys, metadata, metadata-only baselines."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.audit.aiface import identity_key, parse_image_path
from src.audit.baselines import per_generator_metrics, run_baselines, select_threshold
from src.audit.metadata import estimate_jpeg_quality, image_metadata, sniff_format


def encode(fmt: str, size=(64, 48), **kwargs) -> bytes:
    rng = np.random.default_rng(0)
    image = Image.fromarray((rng.random((size[1], size[0], 3)) * 255).astype("uint8"))
    buffer = io.BytesIO()
    image.save(buffer, fmt, **kwargs)
    return buffer.getvalue()


def test_parse_image_path_handles_commercial_tools_and_renames():
    parsed = parse_image_path("/AI_Face_imagesV2/DMs/CommercialTools/if/331_face1.png")
    assert parsed == {
        "family": "diffusion",
        "archive": "DMs__CommercialTools",
        "generator": "if",
        "inner_path": "if/331_face1.png",
    }
    assert parse_image_path("/AI_Face_imagesV2/GANs/ProGAN images/zip001000/001524.png")["generator"] == "ProGAN"
    assert parse_image_path("/AI_Face_imagesV2/Real/FFHQ/52497.png")["generator"] == "ffhq"


def test_identity_keys_link_wiki_sources_to_generated_faces():
    assert identity_key("imdb_wiki", "imdb/50/nm1113550_rm2296575744_1996-4-14_2015_face1.jpg") == "imdb:nm1113550"
    assert identity_key("imdb_wiki", "wiki/66/19166_1959-10-05_2007_face1.jpg") == "wiki:19166"
    assert identity_key("StableDiffusion1.5", "66/19166_1959-10-05_2007_face1.png") == "wiki:19166"
    assert identity_key("ffhq", "52497.png") == "ffhq:52497"
    assert identity_key("AttGAN", "9033.png") is None


def test_metadata_reads_format_from_bytes_not_name():
    png = image_metadata(encode("PNG"), "disguised.jpg")
    assert png["true_format"] == "png" and png["extension"] == "jpeg" and png["extension_matches"] is False
    assert (png["width"], png["height"]) == (64, 48)
    jpeg = image_metadata(encode("JPEG", quality=70), "x.jpg")
    assert jpeg["true_format"] == "jpeg" and jpeg["jpeg_quality"] == pytest.approx(70, abs=0.5)
    assert sniff_format(b"garbage") == "other"
    assert estimate_jpeg_quality(None) is None


def _synthetic_metadata(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for split in ("train", "val", "test"):
        for i in range(n):
            label = i % 2
            rows.append(
                {
                    "split": split,
                    "label": label,
                    "generator": "real" if label == 0 else f"gen_{split}",
                    "extension": "png" if label else "jpeg",
                    "true_format": "png" if label else "jpeg",
                    "width": 256 if label else 244,
                    "height": 256 if label else 244,
                    "file_bytes": float(rng.integers(5000, 9000) * (10 if label else 1)),
                    "bytes_per_pixel": 1.0,
                    "jpeg_quality": None if label else 90.0,
                    "jpeg_subsampling": None if label else "4:2:0",
                    "has_exif": False,
                }
            )
    return pd.DataFrame(rows)


def test_metadata_baselines_solve_a_confounded_design():
    results, descriptions = run_baselines(_synthetic_metadata())
    test = results[(results["split"] == "test") & (results["generator"] == "ALL")].set_index("baseline")
    assert set(test.index) == {"extension", "file_size", "size_tree", "metadata_tree"}
    assert (test["auroc"] > 0.99).all() and (test["bacc"] > 0.99).all()
    assert "threshold" in descriptions["extension"]


def test_per_generator_metrics_separate_generators():
    frame = pd.DataFrame(
        {
            "label": [0, 0, 1, 1, 1, 1],
            "generator": ["real", "real", "a", "a", "b", "b"],
            "score": [0.1, 0.2, 0.9, 0.8, 0.05, 0.15],
        }
    )
    metrics = per_generator_metrics(frame, "score", 0.5).set_index("generator")
    assert metrics.loc["a", "auroc"] == 1.0
    assert metrics.loc["b", "auroc"] == 0.25
    assert metrics.loc["b", "fake_detected"] == 0.0
    threshold = select_threshold(np.array([0, 1]), np.array([0.2, 0.8]))
    assert 0.2 < threshold <= 0.8


def test_phash_survives_reencoding_but_separates_different_images():
    from src.audit.dedup import hamming, near_duplicates, phash

    rng = np.random.default_rng(3)
    base = (rng.random((8, 8, 3)) * 255).astype("uint8")
    face = Image.fromarray(base).resize((256, 256), Image.Resampling.BICUBIC)
    other = Image.fromarray((rng.random((8, 8, 3)) * 255).astype("uint8")).resize((256, 256))

    def save(image, fmt, **kwargs):
        buffer = io.BytesIO()
        image.save(buffer, fmt, **kwargs)
        return buffer.getvalue()

    original = phash(save(face, "PNG"))
    recompressed = phash(save(face.resize((200, 200)), "JPEG", quality=70))
    different = phash(save(other, "PNG"))
    assert hamming(original, recompressed) <= 2
    assert hamming(original, different) > 12
    pairs = near_duplicates(
        pd.DataFrame({"image_id": ["a", "b"], "phash": [original, different]}),
        pd.DataFrame({"image_id": ["c"], "phash": [recompressed]}),
    )
    assert pairs[["image_id_left", "image_id_right"]].values.tolist() == [["a", "c"]]


def test_near_duplicates_accepts_hex_strings_above_int64():
    from src.audit.dedup import near_duplicates

    big = (1 << 63) + 5
    pairs = near_duplicates(
        pd.DataFrame({"image_id": ["a"], "phash": [format(big, "016x")]}),
        pd.DataFrame({"image_id": ["b"], "phash": [big ^ 1]}),
    )
    assert pairs["distance"].tolist() == [1]


def test_format_balanced_reals_matches_format_counts_per_group():
    from src.audit.manifest import format_balanced_reals

    fakes = pd.DataFrame({
        "fold_group": [1] * 6 + [2] * 4,
        "generator": ["a"] * 4 + ["b"] * 2 + ["c"] * 4,
        "true_format": ["png"] * 4 + ["jpeg"] * 2 + ["png"] * 4,
    })
    reals = pd.DataFrame({
        "fold_group": [1] * 10 + [2] * 2,
        "true_format": ["jpeg"] * 5 + ["png"] * 5 + ["png"] * 2,
    })
    kept_fakes, kept_reals = format_balanced_reals(fakes, reals)
    count = lambda frame: frame.groupby(["fold_group", "true_format"]).size().to_dict()  # noqa: E731
    assert count(kept_fakes) == count(kept_reals) == {(1, "jpeg"): 2, (1, "png"): 4, (2, "png"): 2}


def test_merge_linked_keys_joins_people_sharing_a_photo():
    from src.audit.dedup import merge_linked_keys

    keys = pd.Series({"p1": "imdb:b", "p2": "imdb:a", "p3": "imdb:c", "p4": "imdb:c", "p5": "imdb:d"})
    pairs = pd.DataFrame({"image_id_left": ["p1", "p4"], "image_id_right": ["p2", "p5"]})
    merged = merge_linked_keys(keys, pairs)
    assert merged.to_dict() == {"p1": "imdb:a", "p2": "imdb:a", "p3": "imdb:c", "p4": "imdb:c", "p5": "imdb:c"}


def test_ffhq_package_reads_original_release_layout(tmp_path):
    from src.audit.packages import PackageReader, ffhq_path

    folder = tmp_path / "input" / "ffhq-1024x1024" / "images1024x1024"
    folder.mkdir(parents=True)
    (folder / "00042.png").write_bytes(b"png-bytes")
    assert ffhq_path("42.png") == "images1024x1024/00042.png"
    reader = PackageReader({"ffhq": tmp_path / "input"})
    assert reader.read("ffhq", ffhq_path("42.png")) == b"png-bytes"


def test_reading_order_follows_zip_layout(tmp_path):
    import zipfile

    from src.audit.packages import PackageReader

    archive = tmp_path / "GANs__X.zip.bin"
    with zipfile.ZipFile(archive, "w") as handle:
        for name in ("X/c.png", "X/a.png", "X/b.png"):
            handle.writestr(name, name)
    manifest = pd.DataFrame({"package": "raw", "path": [f"GANs__X.zip.bin::X/{n}.png" for n in "abc"]})
    ordered = PackageReader({"raw": tmp_path}).reading_order(manifest)
    assert ordered["path"].str[-5:].tolist() == ["c.png", "a.png", "b.png"]
