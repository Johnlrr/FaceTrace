"""Saved-table validation and reproducible rendering of the weight sweep."""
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

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/figure_weight_sweep.py"
BACKBONES = ("dinov3_vitb16_full", "dinov3_vitl16", "dinov2_vitl14", "clip_vitl14")


def module():
    assert SCRIPT.exists(), "weight-sweep renderer has not been implemented"
    spec = importlib.util.spec_from_file_location("figure_weight_sweep", SCRIPT)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture
def tables(tmp_path):
    for name in BACKBONES:
        source = ROOT / "results/explore" / name / "quantities.csv"
        target = tmp_path / "results/explore" / name / "quantities.csv"
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
    return tmp_path


def selected(frame):
    return ((frame["head"] == "w10") & (frame.factor == "size")
            & (frame.quantity == "swap_gap") & (frame.fake == "aiface4")
            & (frame.fold_group == 0) & (frame.real_source == "ffhq"))


def test_load_saved_tables_preserves_40_estimates_intervals_and_weight_order():
    data = module().load_data(ROOT)
    assert len(data) == 40
    assert set(data.backbone) == set(BACKBONES)
    assert set(data["pop"]) == {"ffhq", "imdb_wiki"}
    assert not data.duplicated(["backbone", "pop", "weight"]).any()
    for _, group in data.groupby(["backbone", "pop"], sort=False):
        assert group.weight.tolist() == [0.1, 0.3, 0.5, 0.7, 0.9]
        assert group.n_groups.tolist() == [4] * 5
    original = pd.read_csv(ROOT / "results/explore/dinov3_vitb16_full/quantities.csv")
    expected = original.loc[selected(original)].iloc[0]
    actual = data[(data.backbone == "dinov3_vitb16_full")
                  & (data["pop"] == "ffhq") & (data.weight == 0.1)].iloc[0]
    for field in ("estimate", "ci95_low", "ci95_high"):
        assert actual[field] == expected[field]


def test_ignores_non_exact_head_names(tables):
    path = tables / "results/explore/dinov3_vitb16_full/quantities.csv"
    frame = pd.read_csv(path)
    extra = frame.loc[selected(frame)].copy()
    extra["head"] = "orig_head@q90"
    extra["estimate"] = np.nan
    pd.concat([frame, extra]).to_csv(path, index=False)
    assert len(module().load_data(tables)) == 40


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "nonfinite", "reversed_ci", "wrong_groups"])
def test_rejects_invalid_selected_data(tables, mutation):
    path = tables / "results/explore/dinov3_vitb16_full/quantities.csv"
    frame = pd.read_csv(path)
    mask = selected(frame)
    if mutation == "missing":
        frame = frame.loc[~mask]
    elif mutation == "duplicate":
        frame = pd.concat([frame, frame.loc[mask]])
    elif mutation == "nonfinite":
        frame.loc[mask, "ci95_low"] = np.inf
    elif mutation == "reversed_ci":
        frame.loc[mask, "ci95_low"] = 2
        frame.loc[mask, "ci95_high"] = -2
    else:
        frame.loc[mask, "n_groups"] = 3
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        module().load_data(tables)


def cli(root, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), "--root", str(root),
                           "--out-dir", str(out), *extra], capture_output=True, text=True)


def test_render_allows_point_outside_ci_and_checks_hashes_without_writing(tables, tmp_path):
    path = tables / "results/explore/dinov3_vitb16_full/quantities.csv"
    frame = pd.read_csv(path)
    frame.loc[selected(frame), ["ci95_low", "ci95_high"]] = [0.3, 0.4]
    frame.to_csv(path, index=False)
    out = tmp_path / "figures"
    report = module().run(tables, out)
    pdf = out / "figure_weight_sweep.pdf"
    manifest = out / "figure_weight_sweep_manifest.json"
    assert report["status"] == "written"
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert (out / "figure_weight_sweep.png").exists()
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved["rows"] == 40
    assert len(saved["inputs_sha256"]) == 5
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    check = cli(tables, out, "--check")
    assert check.returncode == 0, check.stdout + check.stderr
    assert json.loads(check.stdout)["status"] == "ok"
    assert before == {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert cli(tables, out, "--check").returncode == 0
    pdf.write_bytes(pdf.read_bytes() + b"\nchanged")
    stale = cli(tables, out, "--check")
    assert stale.returncode == 1
    assert json.loads(stale.stdout)["status"] == "stale"
    frame.loc[selected(frame), "estimate"] = np.nan
    frame.to_csv(path, index=False)
    invalid = cli(tables, out, "--check")
    assert invalid.returncode == 2
    assert json.loads(invalid.stdout)["status"] == "invalid"


def test_compact_layout_preserves_readable_text_inside_canvas(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.text import Text
    mod = module()
    captured = []
    close = plt.close
    monkeypatch.setattr(mod.plt, "close", lambda fig: captured.append(fig))
    try:
        mod.draw(mod.load_data(), tmp_path)
        fig = captured[-1]
        assert fig.get_size_inches()[1] * 25.4 <= 32
        assert mod.FONT_PT >= 6.5
        fig.canvas.draw()
        bounds = fig.bbox
        for artist in fig.findobj(Text):
            if not artist.get_visible() or not artist.get_text():
                continue
            box = artist.get_window_extent(fig.canvas.get_renderer())
            assert box.x0 >= bounds.x0 and box.x1 <= bounds.x1
            assert box.y0 >= bounds.y0 and box.y1 <= bounds.y1
    finally:
        for fig in captured:
            close(fig)
