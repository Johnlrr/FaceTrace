"""Render saved synthetic tables; never read or fit a detector."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def renderer():
    path = ROOT / "scripts/stats_render.py"
    assert path.is_file(), "saved-table renderer is missing"
    return load(path)


def inputs(tmp_path):
    fixture = load(ROOT / "tests/test_swaptest_operating.py")
    main, folds, ffhq = fixture._synthetic_manifests()
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    for name, table in {"aiface_main": main, "folds": folds,
                        **{f"ffhq_{k}": v for k, v in ffhq.items()},
                        "aiface_pilot_v1": pd.DataFrame({"image_id": ["fake/1/0"]})}.items():
        table.to_csv(manifests / f"{name}.csv", index=False)
    scores = tmp_path / "scores.csv"
    fixture._synthetic_scores(main, folds, ffhq).to_csv(scores, index=False)
    stats_dir, op_dir = tmp_path / "stats", tmp_path / "op"
    load(ROOT / "scripts/stats_swap.py").run(mode="mock", scores_path=scores, manifests_dir=manifests,
                                           out_dir=stats_dir, replicates=2)
    load(ROOT / "scripts/operating_eval.py").run(
        mode="official", allow_unlocked_mock=True, scores_path=scores,
        manifests_dir=manifests, out_dir=op_dir)
    return stats_dir, op_dir


def test_renderer_preserves_160_cells_and_precomputed_intervals(tmp_path):
    stats_dir, op_dir = inputs(tmp_path)
    result = renderer().run(stats_dir=stats_dir, operating_dir=op_dir, out_dir=tmp_path / "render")
    assert result["label"] == "SYNTHETIC TEST DATA"
    assert result["mode"] == "mock"
    output = tmp_path / "render"
    cells = pd.read_csv(output / "swap_cells.csv")
    assert cells.shape == (160, 14)
    table = pd.read_csv(output / "table2.csv")
    assert len(table) == 32
    assert not any("fourier" in c for c in table.columns)
    original = pd.read_csv(stats_dir / "swap_quantities.csv")
    exported = pd.read_csv(output / "figure2_effects.csv")
    selected = original[original["head"].isin(["orig_head", "fourier"]) &
                        original.quantity.isin(["swap_gap", "real_side"])]
    pd.testing.assert_frame_equal(exported.reset_index(drop=True), selected.reset_index(drop=True))
    assert set(exported.fold_group) == {0, 1, 2, 3, 4}
    for name in ("figure2_effects", "figure2_operating", "figure2_real_shifts"):
        assert (output / f"{name}.pdf").read_bytes().startswith(b"%PDF")
        assert (output / f"{name}.png").stat().st_size > 1000
    assert json.loads((output / "render_report.json").read_text(encoding="utf-8"))["label"] == result["label"]


@pytest.mark.parametrize("change", ["tamper_stats", "tamper_op", "different_scores", "official_without_lock", "local"])
def test_renderer_rejects_incompatible_or_modified_inputs(tmp_path, change):
    stats_dir, op_dir = inputs(tmp_path)
    stats = json.loads((stats_dir / "stats_report.json").read_text(encoding="utf-8"))
    op = json.loads((op_dir / "validation_report.json").read_text(encoding="utf-8"))
    if change == "tamper_stats":
        with (stats_dir / "swap_quantities.csv").open("a", encoding="utf-8") as handle:
            handle.write("\n")
    elif change == "tamper_op":
        with (op_dir / "operating_cells.csv").open("a", encoding="utf-8") as handle:
            handle.write("\n")
    elif change == "different_scores":
        op["scores_sha256"] = "0" * 64
    elif change == "official_without_lock":
        stats.update(mode="official", synthetic_only=False, step_two_locked=False)
        op.update(synthetic_only=False, step_two_locked=False)
    elif change == "local":
        stats["head_set"] = "local"
    (stats_dir / "stats_report.json").write_text(json.dumps(stats), encoding="utf-8")
    (op_dir / "validation_report.json").write_text(json.dumps(op), encoding="utf-8")
    unlocked = tmp_path / "unlocked.md"
    unlocked.write_text("## 11. Ghi nhận khóa\n| Hai | | | |\n", encoding="utf-8")
    with pytest.raises((ValueError, SystemExit), match="SHA|sha|scores|lock|Local|main"):
        renderer().run(stats_dir=stats_dir, operating_dir=op_dir, out_dir=tmp_path / "render", prereg_path=unlocked)
    assert not (tmp_path / "render").exists()


def test_renderer_refuses_existing_output_and_synthetic_results_directory(tmp_path):
    stats_dir, op_dir = inputs(tmp_path)
    out = tmp_path / "render"
    out.mkdir()
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit, match="empty|exist"):
        renderer().run(stats_dir=stats_dir, operating_dir=op_dir, out_dir=out)
    with pytest.raises(SystemExit, match="results"):
        renderer().run(stats_dir=stats_dir, operating_dir=op_dir,
                       out_dir=ROOT / "results/swap/must_not_exist")


def test_renderer_preserves_a_rival_run_started_during_input_validation(tmp_path, monkeypatch):
    stats_dir, op_dir = inputs(tmp_path)
    module = renderer()
    read = module.checked_csv
    out = tmp_path / "render"
    def read_with_rival(path, record):
        table = read(path, record)
        if not out.exists():
            out.mkdir()
            (out / "swap_cells.csv").write_text("rival output", encoding="utf-8")
        return table
    monkeypatch.setattr(module, "checked_csv", read_with_rival)
    with pytest.raises(SystemExit, match="exist|preserv|empty"):
        module.run(stats_dir=stats_dir, operating_dir=op_dir, out_dir=out)
    assert (out / "swap_cells.csv").read_text(encoding="utf-8") == "rival output"
