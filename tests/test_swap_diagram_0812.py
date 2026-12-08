"""Issue 21: one row of four assignments, half-height, with no clipped labels."""
import importlib.util
from pathlib import Path

from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]


def renderer():
    path = ROOT / "scripts/swap_diagram.py"
    spec = importlib.util.spec_from_file_location("diagram0812", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_four_cells_share_one_row_and_fit_half_height():
    module = renderer()
    spec = module.figure_spec()
    assert spec["height_mm"] <= 24, "Figure 1 must be no more than half its old 48 mm height"
    assert spec["layout"] == "single_row"
    fig = module.draw(spec)
    try:
        boxes = [patch for patch in fig.axes[0].patches if isinstance(patch, Rectangle)]
        assert len(boxes) == 4 and len({box.get_y() for box in boxes}) == 1
        labels = {text.get_text() for text in fig.axes[0].texts}
        assert {"Matched R", "Benchmark", "Reversed", "Matched F"} <= labels
        assert any("JPEG" in text and "112" in text for text in labels)
        assert any("IMDB-WIKI" in text and "JPEG" in text for text in labels)
        for dpi in (72, 96, 100, 144, 240):
            fig.set_dpi(dpi)
            fig.canvas.draw()
            for text in fig.axes[0].texts:
                box = text.get_window_extent(fig.canvas.get_renderer())
                assert 0 <= box.x0 <= box.x1 <= fig.bbox.width, (dpi, text.get_text())
                assert 0 <= box.y0 <= box.y1 <= fig.bbox.height, (dpi, text.get_text())
    finally:
        module.plt.close(fig)
