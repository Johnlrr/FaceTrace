import io
from pathlib import Path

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


# --------------------------------------------------------------------------- heads and scoring

from src.swaptest import heads as H  # noqa: E402
from src.swaptest.scores import annotate, check_scores, scoring_plan  # noqa: E402


def _tiny_design():
    """Six groups, each with 4 real (imdb 244) and 4 fake images (stylegan3 244 or STGAN 160)."""
    rows = []
    for group in range(1, 7):
        for i in range(4):
            rows.append({"image_id": f"real/{group}/{i}", "package": "raw", "path": f"r{group}{i}",
                         "generator": "imdb_wiki", "label": 0, "width": 244, "height": 244,
                         "fold_group": group, "person_cluster": f"p{group}{i // 2}"})
            source, size = ("stylegan3", 244) if group % 2 else ("STGAN", 160)
            rows.append({"image_id": f"fake/{group}/{i}", "package": "raw", "path": f"f{group}{i}",
                         "generator": source, "label": 1, "width": size, "height": size,
                         "fold_group": group, "person_cluster": f"fake/{group}/{i}"})
    main = pd.DataFrame(rows)
    ffhq = {"prereg": pd.DataFrame({"image_id": ["Real__FFHQ/1.png"], "path": ["images1024x1024/00001.png"]}),
            "dev": pd.DataFrame({"image_id": ["Real__FFHQ/2.png"], "path": ["images1024x1024/00002.png"]})}
    folds = pd.read_csv("manifests/folds.csv")
    jobs = V.extraction_jobs(V.extraction_plan(main, ffhq))
    rng = np.random.default_rng(0)
    labels = jobs["label"].to_numpy()
    cls = (rng.normal(size=(len(jobs), 8)) + labels[:, None]).astype(np.float16)
    fourier = (rng.normal(size=(len(jobs), 4)) - labels[:, None]).astype(np.float16)
    index = jobs.assign(row=np.arange(len(jobs)))
    return main, ffhq, folds, H.FeatureStore(cls, fourier, index, main, ffhq)


def test_training_weights_sum_to_one_per_image():
    train = pd.DataFrame({"image_id": ["a", "b"], "label": [0, 1]})
    for head, expected in (("link_head", [0.9, 0.1, 0.1, 0.9]), ("balanced_head", [0.5, 0.5, 0.5, 0.5])):
        ids, variants, labels, weights = H.training_rows(head, train)
        assert variants == ["png244", "png244", "png112", "png112"]
        assert list(weights[[0, 2, 1, 3]]) == expected
        assert np.allclose(pd.Series(weights).groupby(ids).sum(), 1.0)
    ids, variants, _, weights = H.training_rows("orig_head", train)
    assert variants == ["orig", "orig"] and list(weights) == [1.0, 1.0]


def test_feature_store_reuses_orig_for_native_244():
    _, _, _, store = _tiny_design()
    assert store.rows(["fake/1/0"], ["png244"])[0] == store.rows(["fake/1/0"], ["orig"])[0]
    assert store.rows(["fake/2/0"], ["png244"])[0] != store.rows(["fake/2/0"], ["orig"])[0]
    with pytest.raises(KeyError):
        store.rows(["fake/2/0"], ["jpeg244"])


def test_standardization_uses_the_training_rows():
    features = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, scale = H.standardization(features)
    assert np.allclose(mean, [2.0, 5.0]) and np.allclose(scale, [1.0, 1.0])


def test_fit_and_score_cover_the_plan():
    main, _, folds, store = _tiny_design()
    heads = {fold: H.fit_fold(fold, main, folds, store) for fold in range(1, 7)}
    assert all(h.info["converged"] for fh in heads.values() for h in fh.values())
    assert heads[1]["link_head"].info["train_rows"] == 2 * heads[1]["orig_head"].info["train_rows"]
    rows = scoring_plan(store.plan, main, folds)
    scores = H.score_rows(rows, heads, store)
    check_scores(scores, rows)
    assert list(scores.index) == list(rows.index)


def test_dev_mode_scores_only_development_rows():
    import importlib.util

    spec = importlib.util.spec_from_file_location("model_score", "scripts/model_score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    main, _, folds, store = _tiny_design()
    rows = module.development_rows(scoring_plan(store.plan, main, folds), main, folds)
    annotated = annotate(rows.assign(logit=0.0), main, folds)
    assert set(annotated["fold"]) == {5}
    assert set(annotated["role"]) == {"val", "ffhq"}
    assert set(annotated.loc[annotated["role"] == "val", "fold_group"]) == {6}
    assert set(annotated.loc[annotated["role"] == "ffhq", "image_id"]) == {"Real__FFHQ/2.png"}


def test_official_mode_waits_for_step_two(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("model_score", "scripts/model_score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    unlocked = tmp_path / "unlocked.md"
    unlocked.write_text("## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit | Người |\n| Hai | | | |\n", encoding="utf-8")
    assert module.step_two_locked(unlocked) is False
    locked = tmp_path / "PREREGISTRATION.md"
    locked.write_text("## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit | Người |\n| Hai | 12:00 ngày 05/12/2026 | `abc1234` | Bảo |\n", encoding="utf-8")
    assert module.step_two_locked(locked) is True


def test_dev_trial_jpeg_for_stargan_only():
    out = V.make_variant(_image_bytes(256, "PNG"), "jpeg244", "STARGAN")
    assert out.image.size == (244, 244) and image_metadata(out.data)["jpeg_quality"] == 95.0
    jobs = V.dev_trial_jobs(pd.read_csv("manifests/aiface_main.csv"))
    assert len(jobs) == 2000 and set(jobs["variant"]) == {"jpeg244"} and set(jobs["source"]) == {"STARGAN"}
