from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.swaptest import operating as OP
from src.swaptest.scores import HEADS, annotate

REPO_ROOT = Path(__file__).resolve().parents[1]


def _unlocked_prereg(tmp_path: Path) -> Path:
    """A fixed fixture, independent of the team's live implementation-freeze date."""
    path = tmp_path / "PREREG_unlocked.md"
    path.write_text(
        "## 1. Schedule\n| Bước | Thời điểm | Nội dung |\n"
        "| Hai | Trưa 05/12/2026 | Mục 9: implementation |\n"
        "## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit | Người duyệt |\n"
        "|---|---|---|---|\n| Hai | | | |\n", encoding="utf-8")
    return path


def _synthetic_manifests():
    """Minimal 6-group manifest matching AI-Face v2 structure (clean PNG 244 sources in groups 1-4)."""
    group_fakes = {
        1: ("commercial_tools", 244),
        2: ("stylegan3", 244),
        3: ("StableDiffusion1.5", 244),
        4: ("StableDiffusion_Inpainting", 244),
        5: ("DCFace", 112),
        6: ("STARGAN", 256),
    }
    rows = []
    for group in range(1, 7):
        fake_src, fake_size = group_fakes[group]
        for i in range(4):
            rows.append(
                {
                    "image_id": f"real/{group}/{i}",
                    "package": "raw",
                    "path": f"r_{group}_{i}.jpg",
                    "generator": "imdb_wiki",
                    "label": 0,
                    "width": 244,
                    "height": 244,
                    "fold_group": group,
                    "person_cluster": f"p_{group}_{i // 2}",
                }
            )
            rows.append(
                {
                    "image_id": f"fake/{group}/{i}",
                    "package": "raw",
                    "path": f"f_{group}_{i}.png",
                    "generator": fake_src,
                    "label": 1,
                    "width": fake_size,
                    "height": fake_size,
                    "fold_group": group,
                    "person_cluster": f"fake/{group}/{i}",
                }
            )
    main = pd.DataFrame(rows)
    ffhq = {
        "prereg": pd.DataFrame(
            {
                "image_id": [f"Real__FFHQ/prereg_{i}.png" for i in range(5)],
                "path": [f"images1024x1024/{i:05d}.png" for i in range(5)],
            }
        ),
        "dev": pd.DataFrame(
            {
                "image_id": [f"Real__FFHQ/dev_{i}.png" for i in range(5)],
                "path": [f"images1024x1024/{100 + i:05d}.png" for i in range(5)],
            }
        ),
    }
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    return main, folds, ffhq


def _synthetic_scores(main: pd.DataFrame, folds: pd.DataFrame, ffhq: dict[str, pd.DataFrame], mode: str = "official") -> pd.DataFrame:
    expected = OP.expected_scores_plan(main, folds, ffhq, mode=mode)
    rng = np.random.default_rng(2026)
    ann = annotate(expected.assign(logit=0.0), main, folds)
    variant_shift = {"orig": 0.0, "png244": 0.0, "jpeg244": -0.5, "png112": 0.7}
    logits = rng.normal(0.0, 0.8, len(expected)) + 2.0 * ann["label"].to_numpy() + expected["variant"].map(variant_shift).to_numpy()
    return expected.assign(logit=np.round(logits, 6))


# --------------------------------------------------------------------------- validation tests


def test_validate_scores_passes_for_valid_official_and_dev():
    main, folds, ffhq = _synthetic_manifests()
    for mode in ("official", "dev"):
        scores = _synthetic_scores(main, folds, ffhq, mode=mode)
        report = OP.validate_scores(scores, main, folds, ffhq, mode=mode)
        assert report["valid"] is True
        assert report["duplicates"] == 0
        assert report["missing"] == 0
        assert report["extra"] == 0
        assert report["non_finite_logits"] == 0
        assert report["embargo_violations"] == 0


def test_validate_scores_catches_bad_columns_duplicates_missing_extra():
    main, folds, ffhq = _synthetic_manifests()
    scores = _synthetic_scores(main, folds, ffhq, mode="official")

    with pytest.raises(ValueError, match="columns"):
        OP.validate_scores(scores.rename(columns={"logit": "score"}), main, folds, ffhq, mode="official")

    dup = pd.concat([scores, scores.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        OP.validate_scores(dup, main, folds, ffhq, mode="official")

    missing = scores.iloc[1:].reset_index(drop=True)
    with pytest.raises(ValueError, match="missing expected keys"):
        OP.validate_scores(missing, main, folds, ffhq, mode="official")

    extra_row = pd.DataFrame(
        [{"image_id": "fake/1/0", "variant": "orig", "head": "orig_head", "fold": 5, "logit": 0.1}]
    )
    with pytest.raises(ValueError, match="unexpected extra keys"):
        OP.validate_scores(pd.concat([scores, extra_row], ignore_index=True), main, folds, ffhq, mode="official")


@pytest.mark.parametrize("bad_logit", [np.nan, np.inf, -np.inf])
def test_validate_scores_catches_non_finite_logits(bad_logit):
    main, folds, ffhq = _synthetic_manifests()
    scores = _synthetic_scores(main, folds, ffhq, mode="dev")
    scores.loc[0, "logit"] = bad_logit
    with pytest.raises(ValueError, match="non-finite"):
        OP.validate_scores(scores, main, folds, ffhq, mode="dev")


def test_validate_scores_catches_invalid_head_variant_fold():
    main, folds, ffhq = _synthetic_manifests()
    scores = _synthetic_scores(main, folds, ffhq, mode="dev")

    bad_head = scores.copy()
    bad_head.loc[0, "head"] = "unknown_head"
    with pytest.raises(ValueError, match="unexpected head"):
        OP.validate_scores(bad_head, main, folds, ffhq, mode="dev")

    bad_var = scores.copy()
    bad_var.loc[0, "variant"] = "webp244"
    with pytest.raises(ValueError, match="unexpected variant"):
        OP.validate_scores(bad_var, main, folds, ffhq, mode="dev")

    bad_fold = scores.copy()
    bad_fold.loc[0, "fold"] = 9
    with pytest.raises(ValueError, match="unexpected fold"):
        OP.validate_scores(bad_fold, main, folds, ffhq, mode="dev")


def test_validate_scores_dev_mode_enforces_embargo():
    main, folds, ffhq = _synthetic_manifests()
    dev_scores = _synthetic_scores(main, folds, ffhq, mode="dev")

    # Non-fold-5 row (fold 1)
    fold1_row = pd.DataFrame(
        [{"image_id": "real/2/0", "variant": "orig", "head": "orig_head", "fold": 1, "logit": 0.2}]
    )
    with pytest.raises(ValueError, match="dev-mode embargo violation"):
        OP.validate_scores(pd.concat([dev_scores, fold1_row], ignore_index=True), main, folds, ffhq, mode="dev")

    # Fold 5 test row (group 5)
    test_row = pd.DataFrame(
        [{"image_id": "real/5/0", "variant": "orig", "head": "orig_head", "fold": 5, "logit": 0.2}]
    )
    with pytest.raises(ValueError, match="dev-mode embargo violation"):
        OP.validate_scores(pd.concat([dev_scores, test_row], ignore_index=True), main, folds, ffhq, mode="dev")

    # Embargoed ffhq_prereg row
    prereg_row = pd.DataFrame(
        [{"image_id": "Real__FFHQ/prereg_0.png", "variant": "png244", "head": "orig_head", "fold": 5, "logit": 0.2}]
    )
    with pytest.raises(ValueError, match="ffhq_prereg"):
        OP.validate_scores(pd.concat([dev_scores, prereg_row], ignore_index=True), main, folds, ffhq, mode="dev")


# --------------------------------------------------------------------------- threshold tests


def test_compute_thresholds_uses_head_training_variant_and_exact_q95():
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    # Fold 1 val is group 2. Create 20 real val images with distinct logits for orig vs png244,
    # plus fake val images and test images that must be ignored.
    orig_logits = np.linspace(0.0, 19.0, 20)
    png244_logits = np.linspace(100.0, 119.0, 20)
    rows = []
    for head in HEADS:
        for i in range(20):
            rows.append({"image_id": f"r{i}", "variant": "orig", "head": head, "fold": 1, "logit": orig_logits[i],
                         "source": "imdb_wiki", "label": 0, "fold_group": 2, "boot_key": f"r{i}", "role": "val"})
            rows.append({"image_id": f"r{i}", "variant": "png244", "head": head, "fold": 1, "logit": png244_logits[i],
                         "source": "imdb_wiki", "label": 0, "fold_group": 2, "boot_key": f"r{i}", "role": "val"})
            # Fake val image with huge logit — must be excluded from threshold calculation.
            rows.append({"image_id": f"f{i}", "variant": "orig", "head": head, "fold": 1, "logit": 9999.0,
                         "source": "stylegan3", "label": 1, "fold_group": 2, "boot_key": f"f{i}", "role": "val"})
            rows.append({"image_id": f"f{i}", "variant": "png244", "head": head, "fold": 1, "logit": 9999.0,
                         "source": "stylegan3", "label": 1, "fold_group": 2, "boot_key": f"f{i}", "role": "val"})
            # Test real image with huge logit — must be excluded.
            rows.append({"image_id": f"t{i}", "variant": "orig", "head": head, "fold": 1, "logit": 8888.0,
                         "source": "imdb_wiki", "label": 0, "fold_group": 1, "boot_key": f"t{i}", "role": "test"})
    annotated = pd.DataFrame(rows)

    thresholds = OP.compute_thresholds(annotated, folds)
    by_head = thresholds.set_index("head")

    expected_orig = float(np.quantile(orig_logits, 0.95))  # 18.05
    expected_png244 = float(np.quantile(png244_logits, 0.95))  # 118.05

    assert np.isclose(by_head.loc["orig_head", "threshold"], expected_orig)
    assert by_head.loc["orig_head", "training_variant"] == "orig"
    assert np.isclose(by_head.loc["fourier", "threshold"], expected_orig)
    assert by_head.loc["fourier", "training_variant"] == "orig"

    assert np.isclose(by_head.loc["link_head", "threshold"], expected_png244)
    assert by_head.loc["link_head", "training_variant"] == "png244"
    assert np.isclose(by_head.loc["balanced_head", "threshold"], expected_png244)
    assert by_head.loc["balanced_head", "training_variant"] == "png244"

    # Exactly 1 of 20 (19.0 > 18.05) -> val_bpcer == 0.05
    assert np.allclose(thresholds["val_bpcer"], 0.05)
    assert (thresholds["val_group"] == 2).all()
    assert (thresholds["n_real_val"] == 20).all()


def test_evaluate_cell_operating_strict_greater_than_boundary():
    # PREREGISTRATION.md section 5: "Điểm lớn hơn ngưỡng là 'giả'."
    threshold = 1.0
    # Real: [-1.0, 0.5, 1.0, 1.5] -> only 1.5 > 1.0 => BPCER = 1/4 = 0.25
    real = np.array([-1.0, 0.5, 1.0, 1.5])
    # Fake: [0.5, 1.0, 1.1, 2.0, 3.0] -> 0.5 and 1.0 are <= 1.0 => APCER = 2/5 = 0.40
    fake = np.array([0.5, 1.0, 1.1, 2.0, 3.0])
    res = OP.evaluate_cell_operating(real, fake, threshold)
    assert np.isclose(res["bpcer"], 0.25)
    assert np.isclose(res["apcer"], 0.40)
    assert res["n_real"] == 4
    assert res["n_fake"] == 5
    assert res["threshold"] == 1.0


# --------------------------------------------------------------------------- operating cells & score shifts


def test_compute_swap_operating_and_score_shifts_deterministic():
    # Deterministic 1-fold (fold 1, commercial_tools + ffhq + imdb_wiki) test for exact hand-checked values.
    threshold = 0.5
    thresholds = pd.DataFrame(
        [{"fold": 1, "head": "orig_head", "training_variant": "orig", "val_group": 2,
          "n_real_val": 20, "threshold": threshold, "val_bpcer": 0.05}]
    )
    # 4 FFHQ real images:
    #   jpeg244 (R): [0.0, 0.2, 0.6, 0.8] -> pred_R = [F, F, T, T] -> BPCER(R) = 2/4 = 0.50
    #   png244  (F): [0.1, 0.9, 0.4, 1.2] -> pred_F = [F, T, F, T] -> BPCER(F) = 2/4 = 0.50
    #   png112  (F_size): [0.7, 0.8, 0.9, 1.0] -> pred = [T, T, T, T] -> BPCER = 1.0
    #   Real JPEG shift = logit(png244) - logit(jpeg244) = [+0.1, +0.7, -0.2, +0.4]
    #     mean = 0.25, median = 0.25, frac_positive = 3/4 = 0.75
    #     flips R->F: img1 (F->T) => n_flip_real_to_fake = 1; img2 (T->F) => n_flip_fake_to_real = 1; total = 2 (rate 0.5)
    # 4 commercial_tools fake images:
    #   png244  (F): [1.0, 0.8, 0.2, 0.6] -> pred_F = [T, T, F, T] -> APCER(F) = 1/4 = 0.25
    #   jpeg244 (R): [0.4, 0.9, 0.7, 0.3] -> pred_R = [F, T, T, F] -> APCER(R) = 2/4 = 0.50
    #   png112  (F_size): [1.2, 1.1, 0.9, 0.8] -> pred = [T, T, T, T] -> APCER = 0.0
    #   Fake JPEG shift = logit(jpeg244) - logit(png244) = [-0.6, +0.1, +0.5, -0.3]
    #     mean = -0.075, frac_positive = 2/4 = 0.50
    #     flips F->R: img0 (T->F), img3 (T->F) => n_flip_fake_to_real = 2; img2 (F->T) => n_flip_real_to_fake = 1; total = 3 (rate 0.75)
    rows = []
    ffhq_vals = {
        "jpeg244": [0.0, 0.2, 0.6, 0.8],
        "png244": [0.1, 0.9, 0.4, 1.2],
        "png112": [0.7, 0.8, 0.9, 1.0],
    }
    imdb_vals = {
        "png244": [0.1, 0.2, 0.3, 0.4],
        "png112": [0.6, 0.2, 0.7, 0.1],
    }
    fake_vals = {
        "png244": [1.0, 0.8, 0.2, 0.6],
        "jpeg244": [0.4, 0.9, 0.7, 0.3],
        "png112": [1.2, 1.1, 0.9, 0.8],
    }
    for var, vals in ffhq_vals.items():
        for i, v in enumerate(vals):
            rows.append({"image_id": f"ffhq_{i}", "variant": var, "head": "orig_head", "fold": 1, "logit": v,
                         "source": "ffhq", "label": 0, "fold_group": pd.NA, "boot_key": f"ffhq_{i}", "role": "ffhq"})
    for var, vals in imdb_vals.items():
        for i, v in enumerate(vals):
            rows.append({"image_id": f"imdb_{i}", "variant": var, "head": "orig_head", "fold": 1, "logit": v,
                         "source": "imdb_wiki", "label": 0, "fold_group": 1, "boot_key": f"imdb_{i}", "role": "test"})
    for var, vals in fake_vals.items():
        for i, v in enumerate(vals):
            rows.append({"image_id": f"fake_{i}", "variant": var, "head": "orig_head", "fold": 1, "logit": v,
                         "source": "commercial_tools", "label": 1, "fold_group": 1, "boot_key": f"fake_{i}", "role": "test"})
    # Add dummy rows for groups 2-4 so official mode can evaluate all 4 folds.
    for g, src in [(2, "stylegan3"), (3, "StableDiffusion1.5"), (4, "StableDiffusion_Inpainting")]:
        thresholds = pd.concat(
            [thresholds, pd.DataFrame([{"fold": g, "head": "orig_head", "training_variant": "orig",
                                        "val_group": (g % 6) + 1, "n_real_val": 4, "threshold": 0.5, "val_bpcer": 0.05}])],
            ignore_index=True,
        )
        for var in ("jpeg244", "png244", "png112"):
            for i in range(2):
                rows.append({"image_id": f"ffhq_{i}", "variant": var, "head": "orig_head", "fold": g, "logit": 0.0,
                             "source": "ffhq", "label": 0, "fold_group": pd.NA, "boot_key": f"ffhq_{i}", "role": "ffhq"})
                rows.append({"image_id": f"fake_{g}_{i}", "variant": var, "head": "orig_head", "fold": g, "logit": 1.0,
                             "source": src, "label": 1, "fold_group": g, "boot_key": f"fake_{g}_{i}", "role": "test"})
        for var in ("png244", "png112"):
            for i in range(2):
                rows.append({"image_id": f"imdb_{g}_{i}", "variant": var, "head": "orig_head", "fold": g, "logit": 0.0,
                             "source": "imdb_wiki", "label": 0, "fold_group": g, "boot_key": f"imdb_{g}_{i}", "role": "test"})

    annotated = pd.DataFrame(rows)
    op_df = OP.compute_swap_operating(annotated, thresholds, mode="official")
    g1_jpeg = op_df[(op_df["fold_group"] == 1) & (op_df["factor"] == "jpeg")].set_index("cell")
    assert np.isclose(g1_jpeg.loc["benchmark", "apcer"], 0.25)
    assert np.isclose(g1_jpeg.loc["benchmark", "bpcer"], 0.50)
    assert np.isclose(g1_jpeg.loc["reversed", "apcer"], 0.50)
    assert np.isclose(g1_jpeg.loc["reversed", "bpcer"], 0.50)
    assert np.isclose(g1_jpeg.loc["same_R", "apcer"], 0.50)
    assert np.isclose(g1_jpeg.loc["same_F", "apcer"], 0.25)

    g1_size_imdb = op_df[(op_df["fold_group"] == 1) & (op_df["factor"] == "size") & (op_df["real_source"] == "imdb_wiki")].set_index("cell")
    assert np.isclose(g1_size_imdb.loc["benchmark", "bpcer"], 0.0)
    assert np.isclose(g1_size_imdb.loc["benchmark", "apcer"], 0.0)
    assert np.isclose(g1_size_imdb.loc["reversed", "bpcer"], 0.50)
    assert np.isclose(g1_size_imdb.loc["reversed", "apcer"], 0.25)

    shifts = OP.compute_score_shifts(annotated, thresholds, mode="official")
    real_jpeg = shifts[(shifts["fold_group"] == 1) & (shifts["factor"] == "jpeg") & (shifts["side"] == "real")].iloc[0]
    assert real_jpeg["variant_from"] == "jpeg244" and real_jpeg["variant_to"] == "png244"
    assert np.isclose(real_jpeg["mean_shift"], 0.25)
    assert np.isclose(real_jpeg["median_shift"], 0.25)
    assert np.isclose(real_jpeg["frac_positive_shift"], 0.75)
    assert real_jpeg["n_flip_real_to_fake"] == 1
    assert real_jpeg["n_flip_fake_to_real"] == 1
    assert real_jpeg["n_flip_total"] == 2
    assert np.isclose(real_jpeg["flip_rate_total"], 0.50)

    fake_jpeg = shifts[(shifts["fold_group"] == 1) & (shifts["factor"] == "jpeg") & (shifts["side"] == "fake")].iloc[0]
    assert fake_jpeg["variant_from"] == "png244" and fake_jpeg["variant_to"] == "jpeg244"
    assert np.isclose(fake_jpeg["mean_shift"], -0.075)
    assert np.isclose(fake_jpeg["frac_positive_shift"], 0.50)
    assert fake_jpeg["n_flip_fake_to_real"] == 2
    assert fake_jpeg["n_flip_real_to_fake"] == 1
    assert fake_jpeg["n_flip_total"] == 3
    assert np.isclose(fake_jpeg["flip_rate_total"], 0.75)


def test_paired_shift_raises_on_unpaired_image():
    sub_from = pd.DataFrame({"image_id": ["a", "b"], "logit": [0.1, 0.2]})
    sub_to = pd.DataFrame({"image_id": ["a"], "logit": [0.3]})
    with pytest.raises(ValueError, match="unpaired"):
        OP._paired_shift_metrics(sub_from, sub_to, 0.0, "test")


# --------------------------------------------------------------------------- table merge tests


def _sample_stats_and_operating():
    op = pd.DataFrame(
        [
            {
                "head": "orig_head",
                "factor": "jpeg",
                "cell": cell,
                "fake_source": "commercial_tools",
                "real_source": "ffhq",
                "fold_group": 1,
                "apcer": 0.10,
                "bpcer": 0.05,
                "threshold": 0.42,
                "n_real": 1000,
                "n_fake": 809,
            }
            for cell in OP.CELLS
        ]
    )
    stats = op[list(OP.JOIN_KEYS) + ["n_real", "n_fake"]].assign(
        auroc=0.91, ci_low=0.88, ci_high=0.94
    )
    return stats, op


def test_merge_swap_tables_exact_14_column_schema():
    stats, op = _sample_stats_and_operating()
    merged = OP.merge_swap_tables(stats.sample(frac=1.0, random_state=7), op)
    assert tuple(merged.columns) == OP.SWAP_CELL_COLUMNS
    assert len(merged) == 4
    assert list(merged["cell"]) == list(OP.CELLS)
    assert (merged["n_real"] == 1000).all()
    assert (merged["n_fake"] == 809).all()


def test_merge_swap_tables_fails_on_key_or_count_mismatch():
    stats, op = _sample_stats_and_operating()

    with pytest.raises(ValueError, match="join key mismatch"):
        OP.merge_swap_tables(stats.iloc[:-1], op)

    dup_stats = pd.concat([stats, stats.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate join keys"):
        OP.merge_swap_tables(dup_stats, op)

    bad_count = stats.copy()
    bad_count.loc[0, "n_real"] = 999
    with pytest.raises(ValueError, match="inconsistent n_real"):
        OP.merge_swap_tables(bad_count, op)

    inverted_ci = stats.copy()
    inverted_ci.loc[0, "ci_low"] = 0.95
    inverted_ci.loc[0, "ci_high"] = 0.90
    with pytest.raises(ValueError, match="ci_low <= ci_high"):
        OP.merge_swap_tables(inverted_ci, op)


@pytest.mark.parametrize(
    ("col", "bad_val"),
    [
        ("n_real", 1000.7),
        ("n_fake", 809.3),
        ("n_real", -1),
        ("n_real", np.nan),
        ("n_real", np.inf),
        ("n_real", True),
        ("n_real", "1000.7"),
        ("n_fake", "not_an_int"),
    ],
)
def test_merge_swap_tables_rejects_non_exact_integer_counts(col, bad_val):
    stats, op = _sample_stats_and_operating()
    bad_stats = stats.copy()
    bad_stats[col] = bad_stats[col].astype(object)
    bad_stats.loc[0, col] = bad_val
    with pytest.raises(ValueError, match="exact non-negative integers"):
        OP.merge_swap_tables(bad_stats, op)


def test_merge_swap_tables_percentile_bootstrap_ci_validation():
    stats, op = _sample_stats_and_operating()

    # Percentile bootstrap does not guarantee point-estimate containment:
    # both auroc < ci_low and auroc > ci_high must pass when 0 <= ci_low <= ci_high <= 1 and 0 <= auroc <= 1.
    shifted = stats.copy()
    shifted.loc[0, ["auroc", "ci_low", "ci_high"]] = [0.85, 0.87, 0.93]
    shifted.loc[1, ["auroc", "ci_low", "ci_high"]] = [0.96, 0.88, 0.94]
    merged = OP.merge_swap_tables(shifted, op)
    assert len(merged) == 4

    # Inverted bounds must still raise.
    inverted = stats.copy()
    inverted.loc[0, ["auroc", "ci_low", "ci_high"]] = [0.90, 0.92, 0.88]
    with pytest.raises(ValueError, match="ci_low <= ci_high"):
        OP.merge_swap_tables(inverted, op)

    # Out-of-[0, 1] values must still raise.
    for col, val in (("auroc", 1.05), ("ci_low", -0.05), ("ci_high", 1.05)):
        oob = stats.copy()
        oob.loc[0, col] = val
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            OP.merge_swap_tables(oob, op)


def test_step_two_locked_on_fixture_and_section_11_variants(tmp_path: Path):
    real_prereg = _unlocked_prereg(tmp_path)
    # 1) Untouched repository PREREGISTRATION.md must be unlocked.
    assert OP.step_two_locked(real_prereg) is False

    base_text = real_prereg.read_text(encoding="utf-8")
    assert "| Hai | | | |" in base_text

    # 2) Filling Section 11 'Hai' row with a real commit hash locks step two (even though Section 1 has '| Hai | ...').
    locked_copy = tmp_path / "PREREG_locked.md"
    locked_copy.write_text(
        base_text.replace("| Hai | | | |", "| Hai | 12:00 ngày 05/12/2026 | `deadbeef` | Bảo |", 1),
        encoding="utf-8",
    )
    assert OP.step_two_locked(locked_copy) is True

    # 3) Blank or placeholder values in Section 11 'Hai' row must remain unlocked.
    for placeholder in ("", "TBD", "chưa khóa", "—", "_(điền)_"):
        placeholder_copy = tmp_path / "PREREG_placeholder.md"
        placeholder_copy.write_text(
            base_text.replace("| Hai | | | |", f"| Hai | 12:00 ngày 05/12/2026 | {placeholder} | Bảo |", 1),
            encoding="utf-8",
        )
        assert OP.step_two_locked(placeholder_copy) is False

    # 4) A hex string in Section 1 'Hai' row must NEVER trigger lock when Section 11 'Hai' row is blank.
    section1_hex_copy = tmp_path / "PREREG_section1_hex.md"
    section1_hex_copy.write_text(
        base_text.replace("| Hai | Trưa 05/12/2026 |", "| Hai | Trưa 05/12/2026 | `deadbeef` ", 1),
        encoding="utf-8",
    )
    assert OP.step_two_locked(section1_hex_copy) is False


# --------------------------------------------------------------------------- end-to-end CLI tests


def _write_synthetic_manifests(tmp_path: Path):
    main, folds, ffhq = _synthetic_manifests()
    mdir = tmp_path / "manifests"
    mdir.mkdir()
    main.to_csv(mdir / "aiface_main.csv", index=False)
    folds.to_csv(mdir / "folds.csv", index=False)
    ffhq["prereg"].to_csv(mdir / "ffhq_prereg.csv", index=False)
    ffhq["dev"].to_csv(mdir / "ffhq_dev.csv", index=False)
    return mdir, main, folds, ffhq


def test_cli_operating_eval_refuses_official_when_unlocked(tmp_path: Path):
    mdir, main, folds, ffhq = _write_synthetic_manifests(tmp_path)
    scores_path = tmp_path / "scores.csv"
    _synthetic_scores(main, folds, ffhq, mode="official").to_csv(scores_path, index=False)

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/operating_eval.py"),
            "--mode",
            "official",
            "--scores",
            str(scores_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--manifests-dir",
            str(mdir),
            "--prereg",
            str(_unlocked_prereg(tmp_path)),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "step two is not recorded" in proc.stderr


def test_cli_operating_eval_dev_and_official_plus_merge_end_to_end(tmp_path: Path):
    mdir, main, folds, ffhq = _write_synthetic_manifests(tmp_path)

    # 1) Dev mode CLI
    dev_scores_path = tmp_path / "dev_scores.csv"
    _synthetic_scores(main, folds, ffhq, mode="dev").to_csv(dev_scores_path, index=False)
    dev_out = tmp_path / "out_dev"
    proc_dev = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/operating_eval.py"),
            "--mode",
            "dev",
            "--scores",
            str(dev_scores_path),
            "--out-dir",
            str(dev_out),
            "--manifests-dir",
            str(mdir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dev_summary = json.loads(proc_dev.stdout)
    assert dev_summary["mode"] == "dev"
    assert dev_summary["validation"]["valid"] is True
    assert (dev_out / "thresholds.csv").exists()
    assert (dev_out / "operating_cells.csv").exists()
    assert (dev_out / "score_shifts.csv").exists()
    assert (dev_out / "validation_report.json").exists()

    # 2) Official mode CLI with --allow-unlocked-mock + merge CLI
    off_scores_path = tmp_path / "official_scores.csv"
    _synthetic_scores(main, folds, ffhq, mode="official").to_csv(off_scores_path, index=False)
    off_out = tmp_path / "out_official"
    proc_off = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/operating_eval.py"),
            "--mode",
            "official",
            "--scores",
            str(off_scores_path),
            "--out-dir",
            str(off_out),
            "--manifests-dir",
            str(mdir),
            "--prereg",
            str(_unlocked_prereg(tmp_path)),
            "--allow-unlocked-mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    off_summary = json.loads(proc_off.stdout)
    assert off_summary["unlocked_mock"] is True
    assert off_summary["validation"]["valid"] is True

    # Build matching synthetic Linh stats CSV from operating_cells.csv
    op_df = pd.read_csv(off_out / "operating_cells.csv")
    # Default preregistered scope (PREREGISTRATION.md 7.1):
    # jpeg: 2 heads (orig_head, fourier) x 1 real_source x 4 folds x 4 cells = 32
    # size: 4 heads x 2 real_sources x 4 folds x 4 cells = 128
    # Total = 160 rows.
    assert len(op_df) == 2 * 1 * 4 * 4 + 4 * 2 * 4 * 4
    assert set(op_df.loc[op_df["factor"] == "jpeg", "head"]) == {"orig_head", "fourier"}
    assert set(op_df.loc[op_df["factor"] == "size", "head"]) == set(HEADS)
    shifts_df = pd.read_csv(off_out / "score_shifts.csv")
    assert len(shifts_df) == 2 * 2 * 4 + 4 * 3 * 4
    assert set(shifts_df.loc[shifts_df["factor"] == "jpeg", "head"]) == {"orig_head", "fourier"}
    assert off_summary["include_exploratory_jpeg_heads"] is False

    stats_path = tmp_path / "stats_cells.csv"
    op_df[list(OP.JOIN_KEYS) + ["n_real", "n_fake"]].assign(
        auroc=0.85, ci_low=0.80, ci_high=0.90
    ).to_csv(stats_path, index=False)

    merged_path = tmp_path / "swap_cells.csv"
    merge_report = tmp_path / "merge_report.json"
    proc_merge = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/operating_merge.py"),
            "--stats",
            str(stats_path),
            "--operating",
            str(off_out / "operating_cells.csv"),
            "--out",
            str(merged_path),
            "--report",
            str(merge_report),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    merge_summary = json.loads(proc_merge.stdout)
    assert merge_summary["rows"] == 160
    assert tuple(merge_summary["columns"]) == OP.SWAP_CELL_COLUMNS
    merged_df = pd.read_csv(merged_path)
    assert tuple(merged_df.columns) == OP.SWAP_CELL_COLUMNS
    assert len(merged_df) == 160
    assert merge_report.exists()

    # 2b) Exploratory opt-in flag includes link_head and balanced_head on jpeg (192 cells, 80 shifts)
    exp_out = tmp_path / "out_official_exploratory"
    proc_exp = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/operating_eval.py"),
            "--mode",
            "official",
            "--scores",
            str(off_scores_path),
            "--out-dir",
            str(exp_out),
            "--manifests-dir",
            str(mdir),
            "--prereg",
            str(_unlocked_prereg(tmp_path)),
            "--allow-unlocked-mock",
            "--include-exploratory-jpeg-heads",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    exp_summary = json.loads(proc_exp.stdout)
    assert exp_summary["include_exploratory_jpeg_heads"] is True
    exp_op_df = pd.read_csv(exp_out / "operating_cells.csv")
    assert len(exp_op_df) == 4 * 3 * 4 * 4
    assert set(exp_op_df.loc[exp_op_df["factor"] == "jpeg", "head"]) == set(HEADS)
    exp_shifts_df = pd.read_csv(exp_out / "score_shifts.csv")
    assert len(exp_shifts_df) == 4 * 5 * 4
    assert set(exp_shifts_df.loc[exp_shifts_df["factor"] == "jpeg", "head"]) == set(HEADS)

    # 3) Locked PREREGISTRATION.md allows official mode without --allow-unlocked-mock
    locked_prereg = tmp_path / "PREREGISTRATION.md"
    locked_prereg.write_text(
        "## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit | Người duyệt |\n"
        "| Hai | 12:00 ngày 05/12/2026 | `deadbeef` | Bảo |\n",
        encoding="utf-8",
    )
    proc_locked = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/operating_eval.py"),
            "--mode",
            "official",
            "--scores",
            str(off_scores_path),
            "--out-dir",
            str(tmp_path / "out_locked"),
            "--manifests-dir",
            str(mdir),
            "--prereg",
            str(locked_prereg),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    locked_summary = json.loads(proc_locked.stdout)
    assert locked_summary["step_two_locked"] is True
    assert locked_summary["unlocked_mock"] is False
