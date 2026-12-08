"""Issue 21: separate original/Fourier figures preserve all saved effects and CIs."""
import csv
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from matplotlib.collections import LineCollection, PathCollection

ROOT = Path(__file__).resolve().parents[1]


def renderer():
    path = ROOT / "scripts/figure2_paper.py"
    spec = importlib.util.spec_from_file_location("effects0812", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "load_data"), "Separate-head Figure 2 loader is missing"
    return module


@pytest.fixture
def inputs(tmp_path):
    out = tmp_path / "results/swap/figures"
    out.mkdir(parents=True)
    for name in ("figure2_effects.csv", "render_report.json"):
        shutil.copyfile(ROOT / "results/swap/figures" / name, out / name)
    return tmp_path


@pytest.mark.parametrize("head", ["orig_head", "fourier"])
def test_two_panels_keep_all_thirty_saved_rows_and_true_interval_endpoints(inputs, head):
    module = renderer()
    rows = module.load_data(inputs, head)
    assert len(rows) == 30 and set(rows["head"]) == {head}
    assert set(rows.quantity) == {"swap_gap", "real_side"}
    assert set(rows.fold_group) == {0, 1, 2, 3, 4}
    fig = module.draw(rows, head)
    try:
        assert len(fig.axes) == 2
        assert fig.get_size_inches()[1] * 25.4 <= 75
        fig.canvas.draw()
        for ax, quantity in zip(fig.axes, ("swap_gap", "real_side")):
            points = [c for c in ax.collections if isinstance(c, PathCollection)]
            intervals = [c for c in ax.collections if isinstance(c, LineCollection)]
            assert sum(len(c.get_offsets()) for c in points) == 15
            endpoints = sorted(tuple(segment[:, 0]) for c in intervals for segment in c.get_segments())
            expected = sorted(tuple(pair) for pair in rows.loc[rows.quantity == quantity, ["ci95_low", "ci95_high"]].to_numpy())
            assert endpoints == expected
    finally:
        module.plt.close(fig)


@pytest.mark.parametrize("change", ["duplicate", "missing", "nan", "interval"])
def test_invalid_selected_grid_is_rejected_even_with_updated_checksum(inputs, change):
    module = renderer()
    path = inputs / "results/swap/figures/figure2_effects.csv"
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    if change == "duplicate":
        rows.append(rows[0].copy())
    elif change == "missing":
        rows.pop(0)
    elif change == "nan":
        rows[0]["estimate"] = "NaN"
    else:
        rows[0]["ci95_low"], rows[0]["ci95_high"] = "0.9", "-0.9"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    report_path = path.with_name("render_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["outputs"]["figure2_effects.csv"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        module.load_data(inputs, "orig_head")


def test_both_exports_and_read_only_manifest_check(inputs, tmp_path):
    module = renderer()
    out = tmp_path / "figures"
    assert module.run(inputs, out)["status"] == "ok"
    for name in ("figure2_paper.pdf", "figure_fourier_appendix.pdf"):
        assert (out / name).read_bytes().startswith(b"%PDF")
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
    assert module.check(inputs, out)["status"] == "ok"
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in out.iterdir()}
    (out / "figure2_paper.pdf").write_bytes(b"stale")
    assert module.check(inputs, out)["status"] == "stale"
