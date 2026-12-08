"""Render the registered Figure 1 assignments; no faces or scores are read."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.swaptest.operating import CELL_VARIANTS, FACTOR_LEVELS  # noqa: E402
from src.swaptest.variants import BASE_SIZE, SMALL_SIZE, JPEG_SETTINGS  # noqa: E402

OUTPUTS = tuple("figure1_swap_diagram." + ext for ext in ("pdf", "svg", "png"))
INPUTS = ("PREREGISTRATION.md", "src/swaptest/operating.py", "src/swaptest/variants.py", "scripts/swap_diagram.py")


def digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix in (".md", ".py", ".svg"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def figure_spec() -> dict:
    if (BASE_SIZE, SMALL_SIZE, JPEG_SETTINGS["quality"], JPEG_SETTINGS["subsampling"],
            JPEG_SETTINGS["progressive"]) != (244, 112, 95, 2, False):
        raise ValueError("image settings differ from the registered Figure 1 design")
    panels = []
    layout = (("same_R", 0, 0), ("benchmark", 0, 1), ("reversed", 1, 0), ("same_F", 1, 1))
    for factor in ("jpeg", "size"):
        if FACTOR_LEVELS[factor] != (("jpeg244", "png244") if factor == "jpeg" else ("png244", "png112")):
            raise ValueError("factor levels differ from the registered Figure 1 design")
        cells = []
        for cell, row, col in layout:
            levels = FACTOR_LEVELS[factor]
            pair = CELL_VARIANTS[factor][cell]
            if pair != (levels[row], levels[col]):
                raise ValueError("cell mapping differs from the registered Figure 1 design")
            cells.append({"cell": cell, "row": row, "col": col, "variants": list(pair)})
        panels.append({"factor": factor, "title": "JPEG" if factor == "jpeg" else "Resolution",
                       "level_labels": ["JPEG 95", "PNG"] if factor == "jpeg" else ["244 px", "112 px"],
                       "real_sources": ["ffhq"] if factor == "jpeg" else ["ffhq", "imdb_wiki"],
                       "fixed_size": 244 if factor == "jpeg" else None,
                       "subsampling": "4:2:0" if factor == "jpeg" else None,
                       "source_note": "FFHQ; 244 px; JPEG 95, 4:2:0" if factor == "jpeg" else
                           "IMDB-WIKI 244 px: original JPEG",
                       "cells": cells})
    return {"width_mm": 122, "height_mm": 24, "layout": "single_row", "row_axis": "Real images", "column_axis": "Fake images",
            "schematic_only": True, "panels": panels}


def manifest_header() -> dict:
    return {"schema_version": 1, "spec": figure_spec(), "uses_face_data": False, "uses_scores": False,
            "inputs_sha256": {name: digest(ROOT / name) for name in INPUTS},
            "matplotlib_version": matplotlib.__version__,
            "note": "Processing assignments from PREREGISTRATION.md section 6.1; the icon is schematic."}


def draw(spec: dict):
    fig = plt.figure(figsize=(spec["width_mm"] / 25.4, spec["height_mm"] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, spec["width_mm"]), ylim=(0, spec["height_mm"]))
    ax.set_axis_off()
    ink = "#25343b"
    ax.add_patch(Ellipse((3.4, 20.5), 2.5, 3.4, fill=False, edgecolor=ink, linewidth=.55))
    for x in (3.0, 3.8):
        ax.add_patch(Circle((x, 20.8), .10, facecolor=ink, linewidth=0))
    ax.add_patch(Arc((3.4, 20.2), 1.1, .7, theta1=195, theta2=345, color=ink, linewidth=.45))
    ax.text(6, 20.5, "Fixed images", fontsize=7, va="center", color=ink)
    ax.text(25.5, 14.2, "Real images", fontsize=6.8, ha="right", va="center", color=ink)
    ax.text(25.5, 10.6, "Fake images", fontsize=6.8, ha="right", va="center", color=ink)
    labels = {"same_R": "Matched R", "same_F": "Matched F", "benchmark": "Benchmark", "reversed": "Reversed"}
    for index, cell in enumerate(spec["panels"][0]["cells"]):
        x, width = 28 + index * 23.5, 21.5
        name = cell["cell"]
        fill = "#edf5f7" if name == "benchmark" else "#fbf2e8" if name == "reversed" else "#ffffff"
        ax.add_patch(Rectangle((x, 8.5), width, 14, facecolor=fill, edgecolor="#73828a", linewidth=.55))
        a, b = ("R", "F")[cell["row"]], ("R", "F")[cell["col"]]
        center = x + width / 2
        ax.text(center, 20.3, labels[name], fontsize=7, ha="center", va="center", color=ink)
        ax.text(center, 17.2, f"$A({a},{b})$", fontsize=7.2, ha="center", va="center", color=ink)
        ax.text(center, 14.2, a, fontsize=7.2, ha="center", va="center", color=ink)
        ax.text(center, 10.6, b, fontsize=7.2, ha="center", va="center", color=ink)
    ax.text(61, 5.1, "JPEG R/F: JPEG 95 (4:2:0) / PNG, 244 px; size R/F: 244 / 112 px.",
            fontsize=6.3, ha="center", va="center", color=ink)
    ax.text(61, 1.9, "IMDB-WIKI at 244 px retains its original JPEG.",
            fontsize=6.1, ha="center", va="center", color=ink)
    return fig

def run(*, out_dir: Path) -> dict:
    start = time.perf_counter()
    header = manifest_header()
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.hashsalt": "facetrace-figure1"}):
        fig = draw(header["spec"])
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            for name in OUTPUTS:
                ext = Path(name).suffix
                metadata = ({"Author": None, "Creator": None, "Producer": None, "CreationDate": None, "ModDate": None}
                            if ext == ".pdf" else {"Creator": None, "Date": None} if ext == ".svg" else {})
                fig.savefig(out_dir / name, dpi=240, metadata=metadata)
                if ext == ".svg":
                    # Matplotlib uses native text newlines on Windows. Keep the
                    # recorded bytes identical to Git's LF checkout and trim the
                    # renderer's trailing path whitespace (newlines remain separators).
                    path = out_dir / name
                    text = "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines()) + "\n"
                    path.write_text(text, encoding="utf-8", newline="\n")
        finally:
            plt.close(fig)
    report = {**header, "outputs_sha256": {name: digest(out_dir / name) for name in OUTPUTS}}
    (out_dir / "figure1_manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n",
                                                  encoding="utf-8", newline="\n")
    return {"status": "ok", "outputs": [*OUTPUTS, "figure1_manifest.json"], "seconds": round(time.perf_counter() - start, 3)}


def check(out_dir: Path) -> dict:
    try:
        report = json.loads((out_dir / "figure1_manifest.json").read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not isinstance(report.get("outputs_sha256"), dict):
            return {"status": "stale", "reason": "invalid manifest"}
        header = manifest_header()
        if {k: report.get(k) for k in header} != header or set(report["outputs_sha256"]) != set(OUTPUTS):
            return {"status": "stale", "reason": "specification, code or source changed"}
        stale = [name for name in OUTPUTS if digest(out_dir / name) != report["outputs_sha256"][name]]
        return {"status": "stale" if stale else "ok", "stale": stale}
    except (OSError, ValueError):
        return {"status": "stale", "reason": "missing or unreadable asset/manifest"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper/figures")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        result = check(args.out_dir) if args.check else run(out_dir=args.out_dir)
        print(json.dumps(result))
        return 1 if result["status"] == "stale" else 0
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
