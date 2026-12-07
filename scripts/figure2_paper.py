"""Redraw Figure 2 at LNCS text width from the saved effects table.

Reads results/swap/figures/figure2_effects.csv (written by stats_render.py),
checks its digest against render_report.json, and draws the same estimates and
saved 95% intervals at 122 mm wide so that no lettering is smaller than 6 pt.
No statistic is recomputed. --check verifies inputs, code and output digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results/swap/figures"
CSV = FIG_DIR / "figure2_effects.csv"
REPORT = FIG_DIR / "render_report.json"
OUT = FIG_DIR / "figure2_paper.pdf"
MANIFEST = FIG_DIR / "figure2_paper_manifest.json"

sys.path.insert(0, str(ROOT))
from scripts.stats_render import COLORS, HEAD_LABELS, PANEL_LABELS, PANELS, SOURCE_LABELS  # noqa: E402

WIDTH_MM, HEIGHT_MM = 122, 100
FONT_PT, TITLE_PT = 6.5, 7


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def header() -> dict:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    saved = report["outputs"]["figure2_effects.csv"]["sha256"]
    if digest(CSV) != saved:
        raise ValueError("figure2_effects.csv does not match render_report.json")
    return {"inputs_sha256": {"results/swap/figures/figure2_effects.csv": saved,
                              "scripts/figure2_paper.py": digest(Path(__file__)),
                              "scripts/stats_render.py": digest(ROOT / "scripts/stats_render.py")},
            "size_mm": [WIDTH_MM, HEIGHT_MM], "min_font_pt": FONT_PT,
            "matplotlib_version": matplotlib.__version__}


def draw() -> None:
    effects = pd.read_csv(CSV)
    groups = [1, 2, 3, 4, 0]
    rc = {"font.family": "DejaVu Sans", "font.size": FONT_PT, "axes.titlesize": TITLE_PT,
          "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
          "legend.fontsize": FONT_PT, "pdf.fonttype": 42, "axes.linewidth": .5,
          "xtick.major.width": .5, "ytick.major.width": .5}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(3, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), sharey="row")
        for i, (factor, real_source) in enumerate(PANELS):
            for j, quantity in enumerate(("swap_gap", "real_side")):
                ax = axes[i, j]
                for offset, head in ((-.15, "orig_head"), (.15, "fourier")):
                    rows = effects[(effects.factor == factor) & (effects.real_source == real_source) &
                                   (effects["head"] == head) & (effects.quantity == quantity)]
                    rows = rows.set_index("fold_group").loc[groups]
                    y = np.arange(len(groups)) + offset
                    ax.hlines(y, rows.ci95_low, rows.ci95_high, color=COLORS[head], lw=1)
                    ax.scatter(rows.estimate, y, c=COLORS[head], s=8, label=HEAD_LABELS[head], zorder=3)
                ax.axvline(0, color="#666666", lw=.5)
                ax.set_yticks(range(len(groups)), [SOURCE_LABELS[g] for g in groups])
                ax.set_ylim(len(groups) - .5, -.5)
                ax.set_title(f"{PANEL_LABELS[factor, real_source]}: "
                             f"{'swap gap' if j == 0 else 'real-side effect'}", loc="left", pad=2)
                ax.grid(axis="x", color="#dedede", linewidth=.4)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(length=2, pad=1.5)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   handletextpad=.3, columnspacing=1.5)
        fig.tight_layout(rect=(0, .035, 1, 1), h_pad=.6, w_pad=1)
        fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
        plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    head = header()
    if args.check:
        try:
            saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(json.dumps({"status": "stale", "reason": "missing manifest"}))
            return 1
        ok = ({k: saved.get(k) for k in head} == head and OUT.exists()
              and digest(OUT) == saved.get("output_sha256"))
        print(json.dumps({"status": "ok" if ok else "stale"}))
        return 0 if ok else 1
    draw()
    MANIFEST.write_text(json.dumps({**head, "output": "results/swap/figures/figure2_paper.pdf",
                                    "output_sha256": digest(OUT)}, indent=1, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(json.dumps({"status": "written", "output": str(OUT.relative_to(ROOT))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
