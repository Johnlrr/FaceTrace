"""Figure 1 must display the registered assignments without using score data."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def renderer():
    path = ROOT / "scripts/swap_diagram.py"
    assert path.is_file(), "Figure 1 renderer is missing"
    spec = importlib.util.spec_from_file_location("swap_diagram", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_figure_assignments_match_registered_tables_and_runtime_contract():
    from src.swaptest.operating import CELL_VARIANTS
    spec = renderer().figure_spec()
    assert spec["width_mm"] == 122 and spec["height_mm"] <= 58
    assert spec["row_axis"] == "Real images" and spec["column_axis"] == "Fake images"
    expected = {
        "jpeg": {"same_R": ("jpeg244", "jpeg244"), "same_F": ("png244", "png244"),
                 "benchmark": ("jpeg244", "png244"), "reversed": ("png244", "jpeg244")},
        "size": {"same_R": ("png244", "png244"), "same_F": ("png112", "png112"),
                 "benchmark": ("png244", "png112"), "reversed": ("png112", "png244")}}
    for panel in spec["panels"]:
        factor = panel["factor"]
        assert {c["cell"]: tuple(c["variants"]) for c in panel["cells"]} == expected[factor] == CELL_VARIANTS[factor]
        assert {(c["row"], c["col"]): c["cell"] for c in panel["cells"]} == {
            (0, 0): "same_R", (0, 1): "benchmark", (1, 0): "reversed", (1, 1): "same_F"}
    jpeg, size = spec["panels"]
    assert jpeg["real_sources"] == ["ffhq"]
    assert jpeg["level_labels"] == ["JPEG 95", "PNG"]
    assert jpeg["fixed_size"] == 244 and jpeg["subsampling"] == "4:2:0"
    assert size["level_labels"] == ["244 px", "112 px"]
    assert size["real_sources"] == ["ffhq", "imdb_wiki"]
    assert "JPEG" in size["source_note"] and "IMDB-WIKI" in size["source_note"]


def test_renderer_produces_readable_assets_and_check_is_read_only(tmp_path):
    module = renderer()
    result = module.run(out_dir=tmp_path)
    assert result["status"] == "ok"
    assert (tmp_path / "figure1_swap_diagram.pdf").read_bytes().startswith(b"%PDF")
    assert "<svg" in (tmp_path / "figure1_swap_diagram.svg").read_text(encoding="utf-8")
    assert (tmp_path / "figure1_swap_diagram.png").stat().st_size > 1000
    proof = json.loads((tmp_path / "figure1_manifest.json").read_text(encoding="utf-8"))
    assert proof["spec"] == module.figure_spec()
    assert "PREREGISTRATION.md" in proof["inputs_sha256"]
    assert proof["uses_face_data"] is False and proof["uses_scores"] is False
    snapshots = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}
    assert module.check(tmp_path)["status"] == "ok"
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()} == snapshots
    target = tmp_path / "figure1_swap_diagram.pdf"
    target.write_bytes(b"tampered")
    assert module.check(tmp_path)["status"] == "stale"
    assert target.read_bytes() == b"tampered"


def test_all_diagram_labels_fit_inside_the_fixed_canvas():
    module = renderer()
    fig = module.draw(module.figure_spec())
    try:
        fig.canvas.draw()
        text_renderer = fig.canvas.get_renderer()
        for text in fig.axes[0].texts:
            bounds = text.get_window_extent(text_renderer)
            assert bounds.x0 >= 0 and bounds.x1 <= fig.bbox.width, text.get_text()
            assert bounds.y0 >= 0 and bounds.y1 <= fig.bbox.height, text.get_text()
    finally:
        module.plt.close(fig)


def test_svg_output_uses_canonical_lf_without_trailing_whitespace(tmp_path):
    import xml.etree.ElementTree as ET
    module = renderer()
    module.run(out_dir=tmp_path)
    data = (tmp_path / "figure1_swap_diagram.svg").read_bytes()
    assert b"\r" not in data
    assert all(line == line.rstrip() for line in data.splitlines())
    assert ET.fromstring(data).tag.endswith("svg")
    assert module.check(tmp_path)["status"] == "ok"


@pytest.mark.parametrize("change", ["missing", "invalid_json", "changed_spec", "old_code"])
def test_check_rejects_missing_or_modified_manifest(tmp_path, change):
    module = renderer()
    assert module.check(tmp_path)["status"] == "stale"
    module.run(out_dir=tmp_path)
    path = tmp_path / "figure1_manifest.json"
    if change == "missing":
        path.unlink()
    elif change == "invalid_json":
        path.write_text("[]", encoding="utf-8")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if change == "changed_spec":
            data["spec"]["row_axis"] = "Fake images"
        else:
            data["inputs_sha256"]["scripts/swap_diagram.py"] = "0" * 64
        path.write_text(json.dumps(data), encoding="utf-8")
    assert module.check(tmp_path)["status"] == "stale"
