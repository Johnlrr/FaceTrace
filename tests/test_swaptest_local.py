from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.swaptest import heads as H
from src.swaptest import local as L
from src.swaptest import variants as V
from src.swaptest.scores import DEV_FOLD, annotate, check_scores, scoring_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_local_design(dim: int = 8, seed: int = 7, include_dev_trial: bool = True):
    """Six groups with native-244 clean fakes, non-244 fakes, and group-6 STARGAN (256 px)."""
    rows = []
    clean_by_group = {
        1: ("commercial_tools", 244),
        2: ("stylegan3", 244),
        3: ("StableDiffusion1.5", 244),
        4: ("StableDiffusion_Inpainting", 244),
        5: ("DCFace", 112),
        6: ("STARGAN", 256),
    }
    for group in range(1, 7):
        fake_gen, fake_size = clean_by_group[group]
        for i in range(6):
            rows.append({
                "image_id": f"real/{group}/{i}",
                "package": "raw",
                "path": f"r_{group}_{i}.jpg",
                "generator": "imdb_wiki",
                "label": 0,
                "width": 244,
                "height": 244,
                "fold_group": group,
                "person_cluster": f"p_{group}_{i // 2}",
            })
            rows.append({
                "image_id": f"fake/{group}/{i}",
                "package": "raw",
                "path": f"f_{group}_{i}.png",
                "generator": fake_gen,
                "label": 1,
                "width": fake_size,
                "height": fake_size,
                "fold_group": group,
                "person_cluster": f"fake/{group}/{i}",
            })
        if group == 6:
            for i in range(2):
                rows.append({
                    "image_id": f"palette/6/{i}",
                    "package": "raw",
                    "path": f"pal_6_{i}.png",
                    "generator": "Palette",
                    "label": 1,
                    "width": 256,
                    "height": 256,
                    "fold_group": 6,
                    "person_cluster": f"palette/6/{i}",
                })

    main = pd.DataFrame(rows)
    ffhq = {
        "prereg": pd.DataFrame({
            "image_id": [f"Real__FFHQ/prereg_{i}.png" for i in range(4)],
            "path": [f"images1024x1024/0000{i}.png" for i in range(4)],
        }),
        "dev": pd.DataFrame({
            "image_id": [f"Real__FFHQ/dev_{i}.png" for i in range(6)],
            "path": [f"images1024x1024/1000{i}.png" for i in range(6)],
        }),
    }
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    plan = V.extraction_plan(main, ffhq)
    jobs = V.extraction_jobs(plan)
    if include_dev_trial:
        jobs = pd.concat([jobs, V.dev_trial_jobs(main)], ignore_index=True)
    index = jobs.assign(row=np.arange(len(jobs)))

    rng = np.random.default_rng(seed)
    labels = index["label"].to_numpy()
    local = np.zeros((len(index), len(L.LOCAL_POOLINGS), dim), dtype=np.float16)
    for p_idx in range(len(L.LOCAL_POOLINGS)):
        signal = 0.5 + 0.3 * p_idx
        local[:, p_idx, :] = (rng.normal(scale=0.6, size=(len(index), dim)) + signal * labels[:, None]).astype(np.float16)

    store = L.LocalFeatureStore(local, index, main, ffhq)
    return main, ffhq, folds, local, index, store


def _write_mock_bundle(tmp_path: Path, main, ffhq, folds, local, index):
    manifests_dir = tmp_path / "manifests"
    features_dir = tmp_path / "features"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    features_dir.mkdir(parents=True, exist_ok=True)

    main.to_csv(manifests_dir / "aiface_main.csv", index=False)
    folds.to_csv(manifests_dir / "folds.csv", index=False)
    ffhq["prereg"].to_csv(manifests_dir / "ffhq_prereg.csv", index=False)
    ffhq["dev"].to_csv(manifests_dir / "ffhq_dev.csv", index=False)

    np.save(features_dir / "local.npy", local)
    index.to_csv(features_dir / "index.csv.gz", index=False)
    return manifests_dir, features_dir


# --------------------------------------------------------------------------- Parity with orig_head


def test_fit_local_head_matches_orig_head_exactly():
    main, ffhq, folds, local, index, local_store = _tiny_local_design(include_dev_trial=False)
    cls = local[:, 0, :].copy()
    fourier = np.zeros((len(index), 4), dtype=np.float16)
    cls_store = H.FeatureStore(cls, fourier, index, main, ffhq)

    for fold in (1, 5):
        orig_heads = H.fit_fold(fold, main, folds, cls_store)
        orig_head = orig_heads["orig_head"]
        local_head = L.fit_local_fold(fold, "mean", main, folds, local_store)

        assert local_head.name == L.LOCAL_HEAD_NAME
        assert np.array_equal(local_head.mean, orig_head.mean)
        assert np.array_equal(local_head.scale, orig_head.scale)
        assert np.allclose(local_head.model.coef_, orig_head.model.coef_, atol=0.0, rtol=0.0)
        assert np.allclose(local_head.model.intercept_, orig_head.model.intercept_, atol=0.0, rtol=0.0)

        sample_ids = main["image_id"].iloc[:10].tolist()
        sample_vars = ["orig"] * 10
        assert np.allclose(
            local_head.logit(local_store.features("mean", sample_ids, sample_vars)),
            orig_head.logit(cls_store.features("cls", sample_ids, sample_vars)),
            atol=0.0,
            rtol=0.0,
        )


# --------------------------------------------------------------------------- LocalFeatureStore


def test_local_feature_store_validations_and_fallback(tmp_path):
    main, ffhq, folds, local, index, store = _tiny_local_design()

    assert store.rows(["fake/2/0"], ["png244"])[0] == store.rows(["fake/2/0"], ["orig"])[0]
    assert store.rows(["fake/6/0"], ["png244"])[0] != store.rows(["fake/6/0"], ["orig"])[0]
    assert store.rows(["fake/6/0"], ["jpeg244"]).shape == (1,)

    for dt in (np.float16, np.float32, np.float64):
        s = L.LocalFeatureStore(local.astype(dt), index, main, ffhq)
        feats = s.features("topk8", ["fake/2/0"], ["orig"])
        assert feats.dtype == np.float64 and feats.shape == (1, local.shape[2])

    with pytest.raises(ValueError, match="3D"):
        L.LocalFeatureStore(local[:, 0, :], index, main, ffhq)
    with pytest.raises(ValueError, match="poolings"):
        L.LocalFeatureStore(local[:, :3, :], index, main, ffhq)
    bad_nan = local.astype(np.float32)
    bad_nan[0, 2, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        L.LocalFeatureStore(bad_nan, index, main, ffhq)
    bad_inf = local.astype(np.float32)
    bad_inf[1, 4, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        L.LocalFeatureStore(bad_inf, index, main, ffhq)
    with pytest.raises(ValueError, match="unknown pooling"):
        store.features("invalid_pool", ["fake/2/0"], ["orig"])

    # SHA-256 verification + cached single-pass digests (M8).
    _, features_dir = _write_mock_bundle(tmp_path, main, ffhq, folds, local, index)
    local_sha = L.sha256_file(features_dir / "local.npy")
    index_sha = L.sha256_file(features_dir / "index.csv.gz")
    loaded = L.LocalFeatureStore.from_dir(
        features_dir,
        main,
        ffhq,
        expected_local_sha256=local_sha,
        expected_index_sha256=index_sha,
    )
    assert loaded.local_sha256 == local_sha
    assert loaded.index_sha256 == index_sha
    assert loaded.features("cls_attention", ["fake/6/0"], ["jpeg244"]).shape == (1, local.shape[2])

    with pytest.raises(ValueError, match="local.npy sha256 mismatch"):
        L.LocalFeatureStore.from_dir(features_dir, main, ffhq, expected_local_sha256="0" * 64)
    with pytest.raises(ValueError, match="index.csv.gz sha256 mismatch"):
        L.LocalFeatureStore.from_dir(features_dir, main, ffhq, expected_index_sha256="f" * 64)


# --------------------------------------------------------------------------- Tie-break & dev selection


def test_tie_break_rule_and_no_chaining():
    assert L.choose_pooling_by_tie_break({
        "mean": 0.850,
        "max": 0.854,
        "topk8": 0.855,
        "topk32": 0.840,
        "cls_attention": 0.830,
    }) == "mean"

    assert L.choose_pooling_by_tie_break({
        "mean": 0.800,
        "max": 0.810,
        "topk8": 0.850,
        "topk32": 0.848,
        "cls_attention": 0.849,
    }) == "topk8"

    assert L.choose_pooling_by_tie_break({
        "mean": 0.800,
        "max": 0.804,
        "topk8": 0.808,
        "topk32": 0.790,
        "cls_attention": 0.780,
    }) == "max"


def test_select_local_pooling_dev_ignores_swap_gap_and_enforces_embargo():
    main, ffhq, folds, local, index, store = _tiny_local_design(dim=6, seed=11)
    table1 = L.select_local_pooling_dev(main, folds, ffhq["dev"], store)

    expected_cols = [
        "pooling",
        "simplicity_rank",
        "auroc_png244",
        "auroc_jpeg244",
        "auroc_png112",
        "mean_same_style_auroc",
        "delta_from_best",
        "selected",
        "n_real",
        "n_fake",
        "converged",
        "n_iter",
    ]
    assert list(table1.columns) == expected_cols
    assert list(table1["pooling"]) == list(L.LOCAL_POOLINGS)
    assert int(table1["selected"].sum()) == 1
    assert np.allclose(
        table1["mean_same_style_auroc"],
        (table1["auroc_png244"] + table1["auroc_jpeg244"] + table1["auroc_png112"]) / 3.0,
    )

    local_shifted = local.astype(np.float32).copy()
    is_dev_jpeg = (index["variant"] == "jpeg244") & (
        (index["ffhq_list"] == "dev") | (index["source"] == V.DEV_TRIAL_SOURCE)
    )
    local_shifted[is_dev_jpeg.to_numpy(), :, :] += 50.0
    store_shifted = L.LocalFeatureStore(local_shifted, index, main, ffhq)
    table2 = L.select_local_pooling_dev(main, folds, ffhq["dev"], store_shifted)

    assert np.allclose(table1["auroc_png244"], table2["auroc_png244"])
    assert np.allclose(table1["auroc_jpeg244"], table2["auroc_jpeg244"])
    assert np.allclose(table1["auroc_png112"], table2["auroc_png112"])
    assert list(table1["selected"]) == list(table2["selected"])

    with pytest.raises(ValueError, match="embargo"):
        L.select_local_pooling_dev(main, folds, ffhq["prereg"], store)
    bad_fakes_group = main[main["fold_group"] == 1].head(2)
    with pytest.raises(ValueError, match="embargo"):
        L.select_local_pooling_dev(main, folds, ffhq["dev"], store, eval_fakes=bad_fakes_group)
    bad_fakes_gen = main[(main["fold_group"] == 6) & (main["generator"] == "Palette")]
    with pytest.raises(ValueError, match="embargo"):
        L.select_local_pooling_dev(main, folds, ffhq["dev"], store, eval_fakes=bad_fakes_gen)


# --------------------------------------------------------------------------- Protocol lock guards


def _prereg_before_selection_text() -> str:
    """Fixed protocol fixture; it remains unlocked after the real document is frozen."""
    return (
        "## 1. Schedule\n| Bước | Thời điểm | Nội dung |\n"
        "| Hai | Trưa 05/12/2026 | Mục 9: implementation |\n"
        "## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit | Người duyệt |\n"
        "|---|---|---|---|\n| Hai | | | |\n"
        "## 12. Thay đổi sau khi khóa\n| Thời điểm | Thay đổi | Lý do | Phần khám phá |\n"
        "|---|---|---|---|\n| 09:56 | Local candidates: mean, max, topk8, topk32, cls_attention | dev | Local |\n")


def _unlocked_prereg(tmp_path: Path) -> Path:
    path = tmp_path / "PREREG_unlocked.md"
    path.write_text(_prereg_before_selection_text() + L.format_section12_record("topk32", .9) + "\n", encoding="utf-8")
    return path


def test_protocol_locks_on_fixed_preregistration_fixture(tmp_path):
    prereg = _unlocked_prereg(tmp_path)
    assert L.step_two_locked(prereg) is False
    assert L.recorded_local_pooling(prereg) == "topk32"
    with pytest.raises(L.ProtocolLockError, match="step two is not locked"):
        L.check_official_local_allowed(prereg, "topk32")

    # Regression: a pre-selection copy containing only the 09:56 row must still return None.
    pre_sel = tmp_path / "PREREG_pre_selection.md"
    pre_sel.write_text(_prereg_before_selection_text(), encoding="utf-8")
    assert L.recorded_local_pooling(pre_sel) is None


def test_protocol_locks_ignore_schedule_table_and_parse_section12(tmp_path):
    prereg_text = _prereg_before_selection_text()

    tricky = prereg_text.replace("Trưa 05/12/2026 | Mục 9:", "Trưa 05/12/2026 | `deadbeef` Mục 9:")
    tricky_path = tmp_path / "PREREG_tricky.md"
    tricky_path.write_text(tricky, encoding="utf-8")
    assert L.step_two_locked(tricky_path) is False

    locked_s11 = prereg_text.replace("| Hai | | | |", "| Hai | 12:30 ngày 05/12/2026 | `abc1234` | Bảo |")
    locked_s11_path = tmp_path / "PREREG_s11.md"
    locked_s11_path.write_text(locked_s11, encoding="utf-8")
    assert L.step_two_locked(locked_s11_path) is True
    assert L.recorded_local_pooling(locked_s11_path) is None
    with pytest.raises(L.ProtocolLockError, match="section 12"):
        L.check_official_local_allowed(locked_s11_path, "topk8")

    row = L.format_section12_record("topk8", 0.876, "12:15 ngày 05/12/2026")
    both_path = tmp_path / "PREREG_both.md"
    both_path.write_text(locked_s11.rstrip() + "\n" + row + "\n", encoding="utf-8")
    assert L.step_two_locked(both_path) is True
    assert L.recorded_local_pooling(both_path) == "topk8"
    L.check_official_local_allowed(both_path, "topk8")
    with pytest.raises(L.ProtocolLockError, match="does not match"):
        L.check_official_local_allowed(both_path, "mean")

    row2 = L.format_section12_record("max", 0.870, "12:20 ngày 05/12/2026")
    ambig_path = tmp_path / "PREREG_ambig.md"
    ambig_path.write_text(both_path.read_text(encoding="utf-8") + row2 + "\n", encoding="utf-8")
    with pytest.raises(L.ProtocolLockError, match="ambiguous"):
        L.recorded_local_pooling(ambig_path)


# --------------------------------------------------------------------------- End-to-end CLI & Safety Guards


def test_cli_local_select_and_local_score_end_to_end(tmp_path):
    main, ffhq, folds, local, index, store = _tiny_local_design(dim=768, seed=21)
    manifests_dir, features_dir = _write_mock_bundle(tmp_path, main, ffhq, folds, local, index)
    local_sha = L.sha256_file(features_dir / "local.npy")
    index_sha = L.sha256_file(features_dir / "index.csv.gz")

    # 1. local_select.py (default expected_dim=768)
    sel_csv = tmp_path / "out/pooling_selection.csv"
    sel_report = tmp_path / "out/pooling_selection_report.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/local_select.py"),
            "--features-dir", str(features_dir),
            "--manifests-dir", str(manifests_dir),
            "--out-csv", str(sel_csv),
            "--out-report", str(sel_report),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report_data = json.loads(sel_report.read_text(encoding="utf-8"))
    chosen = report_data["selected_pooling"]
    assert chosen in L.LOCAL_POOLINGS
    assert report_data["input_sha256"]["local.npy"] == local_sha
    assert report_data["input_sha256"]["index.csv.gz"] == index_sha
    assert sel_csv.is_file()
    sel_df = pd.read_csv(sel_csv)
    assert len(sel_df) == 5 and int(sel_df["selected"].sum()) == 1
    assert report_data["selected_pooling"] == json.loads(proc.stdout)["selected_pooling"]

    # 2. local_score.py --mode dev (allowed before Step 2 lock; records include_dev_trial_jpeg)
    dev_csv = tmp_path / "dev/scores_local.csv"
    dev_report = tmp_path / "dev/local_score_report.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/local_score.py"),
            "--mode", "dev",
            "--pooling", chosen,
            "--features-dir", str(features_dir),
            "--manifests-dir", str(manifests_dir),
            "--prereg", str(_unlocked_prereg(tmp_path)),
            "--out-csv", str(dev_csv),
            "--out-report", str(dev_report),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dev_scores = pd.read_csv(dev_csv)
    dev_rep = json.loads(dev_report.read_text(encoding="utf-8"))
    assert dev_rep["include_dev_trial_jpeg"] is True
    assert tuple(dev_scores.columns) == L.SCORE_COLUMNS
    assert set(dev_scores["head"]) == {L.LOCAL_HEAD_NAME}
    assert set(dev_scores["fold"]) == {DEV_FOLD}
    ann_dev = annotate(dev_scores, main, folds)
    assert set(ann_dev["role"]) == {"val", "ffhq"}
    assert set(ann_dev.loc[ann_dev["role"] == "val", "source"]) == {V.DEV_TRIAL_SOURCE, "imdb_wiki"}
    assert set(ann_dev.loc[ann_dev["role"] == "ffhq", "image_id"]) == set(ffhq["dev"]["image_id"])

    # 3. local_score.py --mode official MUST fail on unlocked real PREREGISTRATION.md
    off_csv = tmp_path / "official/scores_local.csv"
    blocked = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/local_score.py"),
            "--mode", "official",
            "--pooling", chosen,
            "--features-dir", str(features_dir),
            "--manifests-dir", str(manifests_dir),
            "--prereg", str(_unlocked_prereg(tmp_path)),
            "--expected-local-sha256", local_sha,
            "--expected-index-sha256", index_sha,
            "--out-csv", str(off_csv),
        ],
        capture_output=True,
        text=True,
    )
    assert blocked.returncode != 0
    assert not off_csv.exists()

    # 4. local_score.py --mode official --allow-unlocked-mock succeeds on synthetic manifests + tmp out
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/local_score.py"),
            "--mode", "official",
            "--pooling", chosen,
            "--features-dir", str(features_dir),
            "--manifests-dir", str(manifests_dir),
            "--prereg", str(_unlocked_prereg(tmp_path)),
            "--out-csv", str(off_csv),
            "--allow-unlocked-mock",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    off_scores = pd.read_csv(off_csv)
    assert tuple(off_scores.columns) == L.SCORE_COLUMNS
    assert set(off_scores["head"]) == {L.LOCAL_HEAD_NAME}
    orig_plan = scoring_plan(store.plan, main, folds)
    orig_plan = orig_plan[orig_plan["head"] == "orig_head"].copy()
    orig_plan["head"] = L.LOCAL_HEAD_NAME
    check_scores(off_scores, orig_plan)

    # 5. local_score.py --mode official succeeds WITHOUT --allow-unlocked-mock when locked + SHA pinned + selection CSV matches
    prereg_text = _prereg_before_selection_text()
    locked_prereg = tmp_path / "PREREG_locked.md"
    locked_prereg.write_text(
        prereg_text.replace("| Hai | | | |", "| Hai | 12:30 ngày 05/12/2026 | `abc1234` | Bảo |").rstrip()
        + "\n"
        + report_data["prereg_section12_suggestion"]
        + "\n",
        encoding="utf-8",
    )
    off_locked_csv = tmp_path / "official_locked/scores_local.csv"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/local_score.py"),
            "--mode", "official",
            "--pooling", chosen,
            "--features-dir", str(features_dir),
            "--manifests-dir", str(manifests_dir),
            "--prereg", str(locked_prereg),
            "--expected-local-sha256", local_sha,
            "--expected-index-sha256", index_sha,
            "--selection-csv", str(sel_csv),
            "--out-csv", str(off_locked_csv),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert off_locked_csv.is_file()


def test_b1_allow_unlocked_mock_safety_locks(tmp_path):
    mod = _load_script("scripts/local_score.py", "local_score_b1")
    main, ffhq, folds, local, index, _ = _tiny_local_design(dim=8, seed=31)
    manifests_dir, features_dir = _write_mock_bundle(tmp_path, main, ffhq, folds, local, index)

    # Default output path under --allow-unlocked-mock must be .work/local_mock/..., never results/local/
    assert mod._default_out_csv("official", allow_unlocked_mock=True) == Path(".work/local_mock/scores_local.csv")

    # 1. Refused when pointing at real repo manifests/
    with pytest.raises(SystemExit, match="manifests"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=REPO_ROOT / "manifests",
            out_csv=tmp_path / "out.csv",
            expected_dim=8,
            allow_unlocked_mock=True,
        )

    # 2. Refused when a copy of registered ffhq_prereg.csv (matching SHA-256) is inside manifests_dir
    copied_dir = tmp_path / "copied_manifests"
    shutil.copytree(manifests_dir, copied_dir)
    shutil.copyfile(REPO_ROOT / "manifests/ffhq_prereg.csv", copied_dir / "ffhq_prereg.csv")
    with pytest.raises(SystemExit, match="registered manifest ffhq_prereg.csv"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=copied_dir,
            out_csv=tmp_path / "out.csv",
            expected_dim=8,
            allow_unlocked_mock=True,
        )

    # 3. Refused when --out-csv or --out-report resolves inside REPO_ROOT/results
    with pytest.raises(SystemExit, match="results"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            out_csv=REPO_ROOT / "results/local/mock_leak.csv",
            expected_dim=8,
            allow_unlocked_mock=True,
        )
    with pytest.raises(SystemExit, match="results"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            out_csv=tmp_path / "ok.csv",
            out_report=REPO_ROOT / "results/local/mock_leak.json",
            expected_dim=8,
            allow_unlocked_mock=True,
        )


def test_b2_and_m1_m5_official_requires_sha_dim768_and_selection_match(tmp_path):
    mod = _load_script("scripts/local_score.py", "local_score_b2")
    main, ffhq, folds, local, index, _ = _tiny_local_design(dim=768, seed=41)
    manifests_dir, features_dir = _write_mock_bundle(tmp_path, main, ffhq, folds, local, index)
    local_sha = L.sha256_file(features_dir / "local.npy")
    index_sha = L.sha256_file(features_dir / "index.csv.gz")

    prereg_text = _prereg_before_selection_text()
    locked_prereg = tmp_path / "PREREG_locked.md"
    locked_prereg.write_text(
        prereg_text.replace("| Hai | | | |", "| Hai | 12:30 ngày 05/12/2026 | `abc1234` | Bảo |").rstrip()
        + "\n"
        + L.format_section12_record("mean", 0.900, "12:15 ngày 05/12/2026")
        + "\n",
        encoding="utf-8",
    )

    # B2: Missing expected-local-sha256 or expected-index-sha256 refused in official mode
    with pytest.raises(SystemExit, match="expected-local-sha256"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            prereg=locked_prereg,
            out_csv=tmp_path / "o1.csv",
            expected_local_sha256=None,
            expected_index_sha256=index_sha,
        )
    with pytest.raises(SystemExit, match="expected-index-sha256"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            prereg=locked_prereg,
            out_csv=tmp_path / "o2.csv",
            expected_local_sha256=local_sha,
            expected_index_sha256="",
        )

    # M1: Non-768 expected_dim refused in official non-mock mode
    with pytest.raises(SystemExit, match="expected-dim must be 768"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            prereg=locked_prereg,
            out_csv=tmp_path / "o3.csv",
            expected_local_sha256=local_sha,
            expected_index_sha256=index_sha,
            expected_dim=8,
        )

    # M5: Mismatched selection CSV refused
    bad_sel = tmp_path / "bad_selection.csv"
    pd.DataFrame([
        {"pooling": "mean", "selected": False},
        {"pooling": "max", "selected": True},
    ]).to_csv(bad_sel, index=False)
    with pytest.raises(SystemExit, match="pooling mismatch"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            prereg=locked_prereg,
            out_csv=tmp_path / "o4.csv",
            expected_local_sha256=local_sha,
            expected_index_sha256=index_sha,
            selection_csv=bad_sel,
        )


def test_m3_dev_mode_ignores_ambiguous_section12_and_m4_no_trial_jpeg(tmp_path):
    mod = _load_script("scripts/local_score.py", "local_score_m3")
    main, ffhq, folds, local, index, _ = _tiny_local_design(dim=8, seed=51, include_dev_trial=False)
    manifests_dir, features_dir = _write_mock_bundle(tmp_path, main, ffhq, folds, local, index)

    # Ambiguous Section 12 in prereg must NOT break --mode dev (M3)
    prereg_text = _prereg_before_selection_text()
    ambig_prereg = tmp_path / "PREREG_ambig.md"
    ambig_prereg.write_text(
        prereg_text.replace("| Hai | | | |", "| Hai | 12:30 ngày 05/12/2026 | `abc1234` | Bảo |").rstrip()
        + "\n"
        + L.format_section12_record("mean", 0.85, "12:15 ngày 05/12/2026")
        + "\n"
        + L.format_section12_record("max", 0.86, "12:20 ngày 05/12/2026")
        + "\n",
        encoding="utf-8",
    )

    rep = mod.run(
        mode="dev",
        pooling="mean",
        features_dir=features_dir,
        manifests_dir=manifests_dir,
        prereg=ambig_prereg,
        out_csv=tmp_path / "dev_no_trial.csv",
        expected_dim=8,
    )
    assert rep["include_dev_trial_jpeg"] is False

    # Meanwhile --mode official exits cleanly via SystemExit on ambiguous Section 12
    local_sha = L.sha256_file(features_dir / "local.npy")
    index_sha = L.sha256_file(features_dir / "index.csv.gz")
    with pytest.raises(SystemExit, match="ambiguous"):
        mod.run(
            mode="official",
            pooling="mean",
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            prereg=ambig_prereg,
            out_csv=tmp_path / "off_ambig.csv",
            expected_local_sha256=local_sha,
            expected_index_sha256=index_sha,
            expected_dim=768,
        )


def test_m11_local_select_fails_on_non_convergence(tmp_path, monkeypatch):
    mod = _load_script("scripts/local_select.py", "local_select_m11")
    main, ffhq, folds, local, index, _ = _tiny_local_design(dim=8, seed=61)
    manifests_dir, features_dir = _write_mock_bundle(tmp_path, main, ffhq, folds, local, index)

    orig_select = mod.select_local_pooling_dev

    def fake_select(*args, **kwargs):
        df = orig_select(*args, **kwargs)
        df.loc[df["pooling"] == "topk32", "converged"] = False
        return df

    monkeypatch.setattr(mod, "select_local_pooling_dev", fake_select)
    out_csv = tmp_path / "sel.csv"
    out_report = tmp_path / "sel_report.json"

    with pytest.raises(SystemExit, match="failed to converge"):
        mod.run(
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            out_csv=out_csv,
            out_report=out_report,
            expected_dim=8,
        )
    rep = json.loads(out_report.read_text(encoding="utf-8"))
    assert rep["all_converged"] is False
    assert "topk32" in rep["convergence_error"]
