"""Regression checks for integrating operating, Local and statistics PRs."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.swaptest import operating as OP
from src.swaptest.scores import annotate
from src.swaptest.stats import analyze_scores

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def test_operating_mock_rejects_registered_manifests_before_opening_scores(tmp_path):
    cli = module("op_guard", ROOT / "scripts/operating_eval.py")
    with pytest.raises(SystemExit, match="synthetic|registered|manifests"):
        cli.run(mode="official", allow_unlocked_mock=True,
                scores_path=tmp_path / "missing.csv", manifests_dir=ROOT / "manifests",
                out_dir=tmp_path / "out")


@pytest.mark.parametrize("name", ["aiface_main.csv", "ffhq_prereg.csv", "ffhq_dev.csv"])
def test_local_mock_rejects_subset_ids_regardless_of_file_checksum(tmp_path, name):
    cli = module("local_guard", ROOT / "scripts/local_score.py")
    copied = tmp_path / "invented_location"
    copied.mkdir()
    pd.read_csv(ROOT / "manifests" / name).iloc[:1].to_csv(copied / name, index=False)
    with pytest.raises(SystemExit, match="registered"):
        cli._enforce_mock_safety(copied, tmp_path / "out.csv", tmp_path / "out.json", ROOT / "PREREGISTRATION.md")


def test_operating_lock_needs_section11_and_timestamp(tmp_path):
    path = tmp_path / "protocol.md"
    for text in (
        "## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit |\n| Hai | | `deadbeef` |\n",
        "## 9. Other table\n| Bước | Giờ khóa | Mã commit |\n| Hai | noon | `deadbeef` |\n",
    ):
        path.write_text(text, encoding="utf-8")
        assert OP.step_two_locked(path) is False


def test_model_score_also_requires_timestamp_and_section11(tmp_path):
    cli = module("model_guard", ROOT / "scripts/model_score.py")
    path = tmp_path / "protocol.md"
    path.write_text("## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit |\n| Hai | | `deadbeef` |\n", encoding="utf-8")
    assert cli.step_two_locked(path) is False


def augmented_dev():
    fixture = module("op_fixtures", ROOT / "tests/test_swaptest_operating.py")
    main, folds, ffhq = fixture._synthetic_manifests()
    base = fixture._synthetic_scores(main, folds, ffhq, mode="dev")
    ids = main.loc[(main.generator == "STARGAN") & (main.fold_group == 6), "image_id"]
    extra = base[(base.image_id.isin(ids)) & (base.variant == "orig")].copy()
    extra["variant"] = "jpeg244"
    extra["logit"] -= .3
    return pd.concat([base, extra], ignore_index=True), main, folds, ffhq


def test_complete_dev_jpeg_supplement_merges_with_statistics_40_cells():
    scores, main, folds, ffhq = augmented_dev()
    validation = OP.validate_scores(scores, main, folds, ffhq, mode="dev")
    assert validation["valid"]
    ann = annotate(scores, main, folds)
    thresholds = OP.compute_thresholds(ann, folds)
    operating = OP.compute_swap_operating(ann, thresholds, mode="dev")
    stats = analyze_scores(scores, main, folds, ffhq, mode="dev", replicates=2)
    merged = OP.merge_swap_tables(stats.cells, operating)
    assert merged.shape == (40, 14)
    assert len(merged.query("factor == 'jpeg'")) == 8
    shifts = OP.compute_score_shifts(ann, thresholds, mode="dev")
    assert len(shifts.query("factor == 'jpeg' and side == 'fake'")) == 2


def test_partial_dev_jpeg_supplement_is_rejected():
    scores, main, folds, ffhq = augmented_dev()
    jpeg = scores[(scores.variant == "jpeg244") & scores.image_id.str.startswith("fake/")]
    with pytest.raises(ValueError, match="missing"):
        OP.validate_scores(scores.drop(index=jpeg.index[0]), main, folds, ffhq, mode="dev")
