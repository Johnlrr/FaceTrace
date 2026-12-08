"""Guard the seven-system grid and fail closed on selected CSV corruption."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/figure_attack_heatmap.py"
SYSTEMS = ("dinov3_vitb16_full", "dinov3_vitl16", "dinov2_vitl14", "clip_vitl14",
           "npr", "univfd", "sp_dinov3lin")


def module():
    assert SCRIPT.exists(), "attack heatmap script has not been implemented"
    spec = importlib.util.spec_from_file_location("figure_attack_heatmap_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def source_root(tmp_path):
    for system in SYSTEMS:
        target = tmp_path / "results/explore" / system / "rates_mean.csv"
        target.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / target.relative_to(tmp_path), target)
    for name in ("scripts/figure_attack_heatmap.py", "scripts/paper_explore_numbers.py",
                 "src/swaptest/explore_variants.py"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / name).exists():
            shutil.copyfile(ROOT / name, target)
    return tmp_path


def mutate(root, fn):
    path = root / "results/explore/dinov3_vitb16_full/rates_mean.csv"
    fn(pd.read_csv(path)).to_csv(path, index=False)


def test_real_data_has_245_observed_cells_and_seven_structural_blanks():
    data = module().load_data(ROOT)
    assert len(data) == 252
    assert data.system.drop_duplicates().tolist() == list(SYSTEMS)
    assert np.isfinite(data.estimate).sum() == 245
    missing = data[data.estimate.isna()]
    assert len(missing) == 7
    assert set(zip(missing["pop"], missing.metric, missing.path)) == {
        ("imdb_wiki", "bpcer", "jpeg244")}
    assert data[data.metric == "apcer"].path.drop_duplicates().tolist() == [
        "png244", "jpeg244", "png112", "jpegq100", "jpegq90", "jpegq80", "jpegq70",
        "jpegq60", "jpegq50", "webpq90", "webpq75", "webpq50", "png64", "png96",
        "png160", "png200", "png112_jpegq75", "png160_jpegq85"]


def test_alternative_heads_and_aggregate_paths_are_ignored(source_root):
    mod = module()
    before = mod.load_data(source_root)
    def add_unselected(data):
        row = data[(data["head"] == "orig_head") & (data["pop"] == "aiface4") &
                   (data.metric == "apcer") & (data.path == "png244")].iloc[[0]].copy()
        return pd.concat([data, row.assign(head="orig_head@q90", estimate=np.nan),
                          row.assign(head="w50-w90", estimate=np.nan),
                          row.assign(path="order_2", estimate=np.nan),
                          row.assign(path="worst_mild", estimate=np.nan)], ignore_index=True)
    mutate(source_root, add_unselected)
    pd.testing.assert_frame_equal(mod.load_data(source_root), before)


def test_selected_duplicates_fail_even_when_values_match(source_root):
    def duplicate(data):
        row = data[(data["head"] == "orig_head") & (data["pop"] == "aiface4") &
                   (data.metric == "apcer") & (data.path == "png244")]
        return pd.concat([data, row], ignore_index=True)
    mutate(source_root, duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        module().load_data(source_root)


@pytest.mark.parametrize("corruption", ["delete", "nan", "infinite", "out_of_range"])
def test_unexpected_missing_or_invalid_observation_fails(source_root, corruption):
    def corrupt(data):
        selected = ((data["head"] == "orig_head") & (data["pop"] == "aiface4") &
                    (data.metric == "apcer") & (data.path == "png244"))
        if corruption == "delete":
            return data[~selected]
        data.loc[selected, "estimate"] = {"nan": np.nan, "infinite": np.inf,
                                           "out_of_range": 1.01}[corruption]
        return data
    mutate(source_root, corrupt)
    with pytest.raises(ValueError, match="missing|invalid"):
        module().load_data(source_root)


def test_render_and_check_track_sources_outputs_and_readonly_status(source_root, tmp_path):
    mod = module()
    out = tmp_path / "figures"
    report = mod.run(root=source_root, out_dir=out)
    assert report["finite_cells"] == 245
    assert report["missing_cells"] == 7
    # 08/12 final analyses: DINOv3 ViT-L/16 now also scores IMDB-WIKI at JPEG 95 (from its defense features);
    # like B/16 it is hidden as not applicable, so the figure is unchanged
    assert report["source_finite_cells"] == 247
    assert report["source_absent_cells"] == 5
    assert report["counts"]["apcer"]["above_5_percent"] == 87
    assert report["counts"]["bpcer"]["above_5_percent"] == 84
    omitted = report["omitted_redundant_source_observations"]
    assert [(o["system"], o["path"], o["pop"]) for o in omitted] == [
        ("dinov3_vitb16_full", "jpeg244", "imdb_wiki"), ("dinov3_vitl16", "jpeg244", "imdb_wiki")]
    assert omitted[0]["estimate"] == pytest.approx(0.0494428641726774)
    assert report["size_mm"] == [122, 40]
    manifest = out / "figure_attack_heatmap_manifest.json"
    assert (out / "figure_attack_heatmap.pdf").read_bytes().startswith(b"%PDF")
    assert (out / "figure_attack_heatmap.png").exists()
    def check():
        return subprocess.run([sys.executable, str(SCRIPT), "--root", str(source_root),
                               "--out-dir", str(out), "--check"], capture_output=True, text=True)
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    result = check()
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "ok"
    assert before == {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in out.iterdir()}
    pdf = out / "figure_attack_heatmap.pdf"
    pdf.write_bytes(pdf.read_bytes() + b"\nchanged")
    assert check().returncode == 1
    mutate(source_root, lambda data: data[~((data["head"] == "orig_head") &
            (data["pop"] == "aiface4") & (data.metric == "apcer") & (data.path == "png244"))])
    assert check().returncode == 2
    assert manifest.exists()


def test_duplicate_on_masked_structural_path_is_still_rejected(source_root):
    def duplicate(data):
        row = data[(data["head"] == "orig_head") & (data["pop"] == "imdb_wiki") &
                   (data.metric == "bpcer") & (data.path == "jpeg244")]
        return pd.concat([data, row], ignore_index=True)
    mutate(source_root, duplicate)
    with pytest.raises(ValueError, match="duplicate"):
        module().load_data(source_root)


def test_marker_count_uses_strictly_above_five_percent(source_root):
    # At the threshold no cell is marked; just above it one cell is marked.
    for system in SYSTEMS:
        path = source_root / f"results/explore/{system}/rates_mean.csv"
        data = pd.read_csv(path)
        head = "orig_head" if system in SYSTEMS[:4] else "detector"
        mask = ((data["head"] == head) & (data["pop"] == "aiface4") &
                (data.metric == "apcer"))
        data.loc[mask, "estimate"] = .05
        if system == "npr":
            data.loc[mask & (data.path == "png244"), "estimate"] = .050001
        data.to_csv(path, index=False)
    mod = module()
    report = mod.header(source_root, mod.load_data(source_root))
    assert report["counts"]["apcer"]["above_5_percent"] == 1
