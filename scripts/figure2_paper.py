"""Draw separate CLS and Fourier two-panel figures from saved official effects.

Only presentation changes: all estimates and paired 95% endpoints are copied.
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
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.stats_render import COLORS, HEAD_LABELS, PANEL_LABELS, PANELS, SOURCE_LABELS  # noqa: E402

WIDTH_MM, HEIGHT_MM, FONT_PT = 122, 75, 6.5
FILES = {"orig_head": "figure2_paper.pdf", "fourier": "figure_fourier_appendix.pdf"}
MANIFEST = "figure2_paper_manifest.json"
GROUPS = (1, 2, 3, 4, 0)
QUANTITIES = ("swap_gap", "real_side")


def digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix in (".py", ".csv", ".json"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def header(root: Path = ROOT) -> dict:
    csv = root / "results/swap/figures/figure2_effects.csv"
    report_path = csv.with_name("render_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    saved = report["outputs"]["figure2_effects.csv"]["sha256"]
    if report.get("mode") != "official" or digest(csv) != saved:
        raise ValueError("expected official figure2_effects.csv matching render_report.json")
    return {"schema_version": 2, "size_mm": [WIDTH_MM, HEIGHT_MM], "min_font_pt": FONT_PT,
            "matplotlib_version": matplotlib.__version__, "rows_per_head": 30,
            "inputs_sha256": {"results/swap/figures/figure2_effects.csv": saved,
                              "results/swap/figures/render_report.json": digest(report_path),
                              "scripts/figure2_paper.py": digest(Path(__file__)),
                              "scripts/stats_render.py": digest(ROOT / "scripts/stats_render.py")}}


def load_data(root: Path = ROOT, head: str = "orig_head") -> pd.DataFrame:
    header(root)
    if head not in FILES:
        raise ValueError("head must be orig_head or fourier")
    effects = pd.read_csv(root / "results/swap/figures/figure2_effects.csv")
    fields = ["head", "factor", "real_source", "quantity", "fold_group", "estimate", "ci95_low", "ci95_high"]
    if not set(fields) <= set(effects):
        raise ValueError("effect table is missing required columns")
    rows = effects.loc[effects["head"] == head, fields].copy()
    rows["fold_group"] = pd.to_numeric(rows.fold_group, errors="raise")
    if not rows.fold_group.isin(GROUPS).all():
        raise ValueError("unexpected source group")
    rows["fold_group"] = rows.fold_group.astype(int)
    keys = ["factor", "real_source", "quantity", "fold_group"]
    actual = list(rows[keys].itertuples(index=False, name=None))
    expected = {(factor, real, quantity, group) for factor, real in PANELS for quantity in QUANTITIES for group in GROUPS}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("missing, duplicate or unexpected effect rows")
    for column in ("estimate", "ci95_low", "ci95_high"):
        rows[column] = pd.to_numeric(rows[column], errors="raise")
    values = rows[["estimate", "ci95_low", "ci95_high"]].to_numpy()
    if (not np.isfinite(values).all() or (np.abs(values) > 1).any()
            or (rows.ci95_low > rows.ci95_high).any()):
        raise ValueError("invalid saved effect or interval")
    return rows


def draw(rows: pd.DataFrame, head: str):
    rc = {"font.family": "DejaVu Sans", "font.size": FONT_PT, "axes.titlesize": 7,
          "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
          "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), sharey=True)
        ticks, labels = [], []
        for block, (factor, real) in enumerate(PANELS):
            ticks.append(block * 7)
            labels.append(PANEL_LABELS[factor, real])
            ticks.extend(block * 7 + np.arange(5) + 1)
            labels.extend(SOURCE_LABELS[g] for g in GROUPS)
        for ax, quantity in zip(axes, QUANTITIES):
            for block, (factor, real) in enumerate(PANELS):
                selected = rows.loc[(rows.factor == factor) & (rows.real_source == real) &
                                    (rows.quantity == quantity)].set_index("fold_group").loc[list(GROUPS)]
                y = block * 7 + np.arange(5) + 1
                for index, marker in ((slice(0, 4), "o"), (slice(4, 5), "D")):
                    part = selected.iloc[index]
                    ax.hlines(y[index], part.ci95_low, part.ci95_high, color=COLORS[head], linewidth=.8)
                    ax.scatter(part.estimate, y[index], color=COLORS[head], marker=marker, s=9, zorder=3)
            ax.axvline(0, color="#666666", linewidth=.5)
            ax.set_yticks(ticks, labels)
            ax.set_ylim(20.2, -1)
            ax.set_title("Swap gap G (AUROC)" if quantity == "swap_gap" else "Real-side effect E (AUROC)", pad=4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
            ax.grid(axis="x", color="#dedede", linewidth=.4)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2, pad=2)
        axes[1].tick_params(axis="y", labelleft=False)
        for index, label in enumerate(axes[0].get_yticklabels()):
            if index % 6 == 0:
                label.set_fontweight("bold")
        fig.subplots_adjust(left=.24, right=.985, top=.93, bottom=.11, wspace=.24)
    return fig


def run(root: Path = ROOT, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or root / "paper/figures"
    head = header(root)
    data = {name: load_data(root, name) for name in FILES}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, filename in FILES.items():
        fig = draw(data[name], name)
        try:
            with plt.rc_context({"pdf.fonttype": 42}):  # savefig runs outside draw()'s rc_context
                fig.savefig(out_dir / filename, metadata={"Author": None, "Creator": None, "Producer": None,
                                                          "CreationDate": None, "ModDate": None})
        finally:
            plt.close(fig)
    report = {**head, "heads": {name: HEAD_LABELS[name] for name in FILES},
              "outputs_sha256": {filename: digest(out_dir / filename) for filename in FILES.values()}}
    (out_dir / MANIFEST).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {"status": "ok", "rows_per_head": 30, "outputs": list(FILES.values())}


def check(root: Path = ROOT, out_dir: Path | None = None) -> dict:
    out_dir = out_dir or root / "paper/figures"
    try:
        report = json.loads((out_dir / MANIFEST).read_text(encoding="utf-8"))
        expected = header(root)
        valid = (isinstance(report, dict) and {k: report.get(k) for k in expected} == expected
                 and isinstance(report.get("outputs_sha256"), dict)
                 and set(report["outputs_sha256"]) == set(FILES.values()))
        valid = valid and all(digest(out_dir / name) == report["outputs_sha256"][name] for name in FILES.values())
        return {"status": "ok" if valid else "stale"}
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "stale"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        result = check(args.root, args.out_dir) if args.check else run(args.root, args.out_dir)
        print(json.dumps(result))
        return 1 if result["status"] == "stale" else 0
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
