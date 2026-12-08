"""Draw the saved attack rates; no detector scores or statistics are computed.

The JPEG 95 IMDB-WIKI cells are structural blanks. --check reads inputs and
verifies provenance without writing (0 current, 1 stale, 2 invalid input).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.paper_explore_numbers import PATH_LABELS  # noqa: E402
from src.swaptest.explore_variants import PATHS  # noqa: E402

SYSTEMS = (
    ("dinov3_vitb16_full", "orig_head", "DINOv3-B/16"),
    ("dinov3_vitl16", "orig_head", "DINOv3-L/16"),
    ("dinov2_vitl14", "orig_head", "DINOv2-L/14"),
    ("clip_vitl14", "orig_head", "CLIP-L/14"),
    ("npr", "detector", "NPR"),
    ("univfd", "detector", "UnivFD"),
    ("sp_dinov3lin", "detector", "DINOv3-Linear 7B"),
)
PANELS = (("aiface4", "apcer", "APCER · AI-Face"),
          ("imdb_wiki", "bpcer", "BPCER · IMDB-WIKI"))
WIDTH_MM, HEIGHT_MM = 122, 40
FONT_PT = 6
THRESHOLD = .05
STEM = "figure_attack_heatmap"
CODE_INPUTS = ("scripts/figure_attack_heatmap.py", "scripts/paper_explore_numbers.py",
               "src/swaptest/explore_variants.py")
MISSING_NOTE = ("Blank JPEG 95 cells on IMDB-WIKI: its original files are already JPEG 95; "
                "the redundant path is omitted from the figure.")


def digest(path: Path, *, text: bool = False) -> str:
    data = path.read_bytes()
    if text:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def load_data(root: Path = ROOT) -> pd.DataFrame:
    """Return the full ordered grid, with only seven structural NaNs allowed.

    Every selected observed key must occur exactly once. Alternative heads,
    thresholds, populations and aggregate paths do not enter this figure.
    """
    root = Path(root)
    output = []
    required = {"head", "pop", "metric", "path", "estimate"}
    for system, head, _ in SYSTEMS:
        path = root / "results/explore" / system / "rates_mean.csv"
        raw = pd.read_csv(path)
        if not required.issubset(raw.columns):
            raise ValueError(f"invalid columns in {path}")
        for pop, metric, _ in PANELS:
            selected = raw[(raw["head"] == head) & (raw["pop"] == pop) &
                           (raw.metric == metric) & raw.path.isin(PATHS)]
            if selected.path.duplicated().any():
                raise ValueError(f"duplicate selected path in {system}/{pop}/{metric}")
            indexed = selected.set_index("path")
            for variant in PATHS:
                allowed_blank = pop == "imdb_wiki" and metric == "bpcer" and variant == "jpeg244"
                if variant not in indexed.index:
                    if not allowed_blank:
                        raise ValueError(f"missing selected cell: {system}/{pop}/{metric}/{variant}")
                    value = np.nan
                else:
                    value = float(indexed.loc[variant, "estimate"])
                    if not np.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError(f"invalid selected rate: {system}/{pop}/{metric}/{variant}")
                    if allowed_blank:
                        value = np.nan
                output.append(dict(system=system, head=head, pop=pop, metric=metric,
                                   path=variant, estimate=value))
    return pd.DataFrame(output)


def header(root: Path, data: pd.DataFrame) -> dict:
    inputs = [*CODE_INPUTS, *(f"results/explore/{s}/rates_mean.csv" for s, _, _ in SYSTEMS)]
    counts = {}
    for _, metric, _ in PANELS:
        values = data.loc[data.metric == metric, "estimate"]
        counts[metric] = {"finite": int(values.notna().sum()), "missing": int(values.isna().sum()),
                          "above_5_percent": int((values > THRESHOLD).sum())}
    omitted = []
    for system, head, _ in SYSTEMS:
        raw = pd.read_csv(root / f"results/explore/{system}/rates_mean.csv")
        redundant = raw[(raw["head"] == head) & (raw["pop"] == "imdb_wiki") &
                        (raw.metric == "bpcer") & (raw.path == "jpeg244")]
        for row in redundant.itertuples(index=False):
            omitted.append({"system": system, "head": head, "pop": "imdb_wiki",
                            "metric": "bpcer", "path": "jpeg244", "estimate": float(row.estimate)})
    return {"inputs_sha256": {p: digest(root / p, text=True) for p in inputs},
            "text_hash_normalization": "CRLF to LF", "size_mm": [WIDTH_MM, HEIGHT_MM],
            "min_font_pt": FONT_PT, "matplotlib_version": matplotlib.__version__,
            "systems": [{"directory": s, "head": h, "label": label} for s, h, label in SYSTEMS],
            "paths": list(PATHS), "path_labels": {p: PATH_LABELS[p] for p in PATHS},
            "panels": [{"pop": p, "metric": m} for p, m, _ in PANELS],
            "finite_cells": int(data.estimate.notna().sum()),
            "missing_cells": int(data.estimate.isna().sum()), "counts": counts,
            "source_finite_cells": int(data.estimate.notna().sum()) + len(omitted),
            "source_absent_cells": int(data.estimate.isna().sum()) - len(omitted),
            "color_scale": [0, 1], "marker_rule": "estimate > 0.05 (not significance)",
            "omitted_redundant_source_observations": omitted,
            "missing_note": MISSING_NOTE}


def draw(data: pd.DataFrame, out_dir: Path) -> None:
    rc = {"font.family": "DejaVu Sans", "font.size": FONT_PT,
          "axes.titlesize": 6.5, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
          "pdf.fonttype": 42, "axes.linewidth": .4}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
        axes = [fig.add_axes([left, .49, .355, .40]) for left in (.235, .615)]
        cmap = plt.get_cmap("YlOrRd").copy()
        cmap.set_bad("white")
        norm = Normalize(0, 1)
        for j, ((_, metric, title), ax) in enumerate(zip(PANELS, axes)):
            panel = data[data.metric == metric].pivot(index="system", columns="path", values="estimate")
            values = panel.reindex(index=[s for s, _, _ in SYSTEMS], columns=PATHS).to_numpy()
            picture = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, norm=norm, aspect="auto",
                                interpolation="nearest")
            y, x = np.where(values > THRESHOLD)
            colors = ["white" if values[row, col] > .55 else "#222222" for row, col in zip(y, x)]
            ax.scatter(x, y, c=colors, marker="o", s=2.2, linewidths=0)
            labels = [PATH_LABELS[p].replace(r"\,", " ") for p in PATHS]
            ax.set_xticks(range(len(PATHS)), labels, rotation=65, ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(SYSTEMS)), [label for _, _, label in SYSTEMS] if j == 0 else [])
            ax.tick_params(axis="both", length=0, pad=2)
            ax.set_xticks(np.arange(-.5, len(PATHS), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(SYSTEMS), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=.25)
            ax.tick_params(which="minor", length=0)
            ax.set_title(title, loc="left", pad=3)
            for spine in ax.spines.values():
                spine.set_visible(False)
        bar_ax = fig.add_axes([.025, .28, .17, .035])
        colorbar = fig.colorbar(picture, cax=bar_ax, orientation="horizontal", ticks=[0, .5, 1],
                                format=PercentFormatter(1, decimals=0))
        colorbar.ax.tick_params(length=1, pad=1)
        colorbar.outline.set_linewidth(.3)
        fig.text(.025, .37, "Error rate", fontsize=FONT_PT, va="center")
        fig.text(.025, .09, "● above 5%", fontsize=FONT_PT, va="center")
        fig.savefig(out_dir / f"{STEM}.pdf", metadata={"Author": None, "Creator": None,
                    "Producer": None, "CreationDate": None, "ModDate": None})
        fig.savefig(out_dir / f"{STEM}.png", dpi=300, metadata={"Software": None})
        plt.close(fig)


def run(root: Path = ROOT, out_dir: Path | None = None) -> dict:
    root = Path(root)
    out_dir = Path(out_dir) if out_dir is not None else root / "paper/figures"
    data = load_data(root)
    report = header(root, data)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(data, out_dir)
    report["outputs_sha256"] = {f"{STEM}.{ext}": digest(out_dir / f"{STEM}.{ext}")
                                for ext in ("pdf", "png")}
    (out_dir / f"{STEM}_manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8", newline="\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir if args.out_dir is not None else args.root / "paper/figures"
    try:
        if args.check:
            current = header(args.root, load_data(args.root))
            try:
                saved = json.loads((out_dir / f"{STEM}_manifest.json").read_text(encoding="utf-8"))
                matches = all(saved.get(key) == value for key, value in current.items())
                matches = matches and all(digest(out_dir / f"{STEM}.{ext}") ==
                          saved.get("outputs_sha256", {}).get(f"{STEM}.{ext}") for ext in ("pdf", "png"))
            except (OSError, ValueError, TypeError, AttributeError):
                matches = False
            print(json.dumps({"status": "ok" if matches else "stale"}))
            return 0 if matches else 1
        report = run(args.root, out_dir)
        print(json.dumps({"status": "written", "finite_cells": report["finite_cells"],
                          "missing_cells": report["missing_cells"], "counts": report["counts"]}))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
