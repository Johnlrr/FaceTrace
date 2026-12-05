"""Render saved main-analysis tables without fitting, scoring or interpreting results.

Consumes stats_report.json and validation_report.json, verifies every consumed CSV
and the common score digest, and preserves the paired bootstrap intervals as saved.
Local results belong in a separate report. Mock and dev outputs carry visible labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.model_score import sha256  # noqa: E402
from src.swaptest.operating import merge_swap_tables  # noqa: E402
from src.swaptest.protocol import claim_output_directory, step_two_locked  # noqa: E402
from src.swaptest.stats import CELLS  # noqa: E402

HEAD_LABELS = {"orig_head": "Original CLS", "fourier": "Radial Fourier"}
COLORS = {"orig_head": "#16658a", "fourier": "#bb5735"}
PANELS = (("jpeg", "ffhq"), ("size", "ffhq"), ("size", "imdb_wiki"))
PANEL_LABELS = {("jpeg", "ffhq"): "JPEG / FFHQ", ("size", "ffhq"): "Size / FFHQ",
                ("size", "imdb_wiki"): "Size / IMDB-WIKI"}
SOURCE_LABELS = {1: "Commercial tools", 2: "StyleGAN3", 3: "Stable Diffusion 1.5",
                 4: "SD Inpainting", 6: "STARGAN", 0: "Equal group mean"}


def checked_csv(path: Path, record: dict) -> pd.DataFrame:
    if sha256(path) != record["sha256"]:
        raise ValueError(f"saved CSV SHA-256 mismatch: {path.name}")
    table = pd.read_csv(path)
    if len(table) != record["rows"]:
        raise ValueError(f"saved CSV row count mismatch: {path.name}")
    return table


def finish_figure(fig, path: Path, label: str) -> None:
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    if label:
        fig.suptitle(label, fontsize=12, color="#8c3434")
    fig.tight_layout(rect=(0, .035, 1, .965 if label else 1))
    for suffix in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=180)
    plt.close(fig)


def prepare_axis(ax, labels, xlabel, title):
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="x", color="#dedede", linewidth=.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_effects(effects: pd.DataFrame, groups: list[int], out: Path, label: str) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10, 8))
    shown = [*groups, 0]
    for i, (factor, real_source) in enumerate(PANELS):
        for j, quantity in enumerate(("swap_gap", "real_side")):
            ax = axes[i, j]
            for offset, head in ((-.12, "orig_head"), (.12, "fourier")):
                rows = effects[(effects.factor == factor) & (effects.real_source == real_source) &
                               (effects["head"] == head) & (effects.quantity == quantity)].set_index("fold_group").loc[shown]
                y = np.arange(len(shown)) + offset
                # Percentile CIs need not contain the point estimate; draw their actual endpoints.
                ax.hlines(y, rows.ci95_low, rows.ci95_high, color=COLORS[head], lw=1.4)
                ax.scatter(rows.estimate, y, c=COLORS[head], s=20, label=HEAD_LABELS[head], zorder=3)
            ax.axvline(0, color="#666666", lw=.7)
            prepare_axis(ax, [SOURCE_LABELS[g] for g in shown],
                         "Swap gap (AUROC)" if j == 0 else "Real-side effect (AUROC)", PANEL_LABELS[factor, real_source])
    finish_figure(fig, out / "figure2_effects", label)


def plot_operating(cells: pd.DataFrame, groups: list[int], out: Path, label: str) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(10, max(8, len(groups) * 3.5)))
    cell_labels = {"same_R": "Same R", "same_F": "Same F", "benchmark": "Benchmark", "reversed": "Reversed"}
    keys = pd.MultiIndex.from_product([groups, list(CELLS)], names=["fold_group", "cell"])
    labels = [f"{SOURCE_LABELS[g]} / {cell_labels[c]}" for g, c in keys]
    for i, (factor, real_source) in enumerate(PANELS):
        for j, metric in enumerate(("apcer", "bpcer")):
            ax = axes[i, j]
            for offset, head in ((-.12, "orig_head"), (.12, "fourier")):
                rows = cells[(cells.factor == factor) & (cells.real_source == real_source) &
                             (cells["head"] == head)].set_index(["fold_group", "cell"]).loc[keys]
                ax.scatter(rows[metric], np.arange(len(keys)) + offset, c=COLORS[head], s=18, label=HEAD_LABELS[head])
            prepare_axis(ax, labels, metric.upper(), PANEL_LABELS[factor, real_source])
            ax.tick_params(axis="y", labelsize=7)
            ax.set_xlim(-.02, 1.02)
    finish_figure(fig, out / "figure2_operating", label)


def plot_shifts(shifts: pd.DataFrame, groups: list[int], out: Path, label: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (factor, source) in zip(axes, PANELS, strict=True):
        for offset, head in ((-.12, "orig_head"), (.12, "fourier")):
            rows = shifts[(shifts.factor == factor) & (shifts.source == source) &
                          (shifts["head"] == head)].set_index("fold_group").loc[groups]
            ax.scatter(rows.mean_shift, np.arange(len(groups)) + offset, c=COLORS[head], s=20, label=HEAD_LABELS[head])
        ax.axvline(0, color="#666666", lw=.7)
        prepare_axis(ax, [SOURCE_LABELS[g] for g in groups], "Mean real logit(F) - logit(R)", PANEL_LABELS[factor, source])
    finish_figure(fig, out / "figure2_real_shifts", label)


def run(*, stats_dir: Path, operating_dir: Path, out_dir: Path,
        prereg_path: Path = REPO_ROOT / "PREREGISTRATION.md") -> dict:
    stats_path, op_path = stats_dir / "stats_report.json", operating_dir / "validation_report.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    op = json.loads(op_path.read_text(encoding="utf-8"))
    mode = stats["mode"]
    if stats.get("head_set") != "main":
        raise ValueError("renderer requires main statistics; keep Local in its separate analysis")
    if mode not in ("dev", "mock", "official"):
        raise ValueError("unknown statistics mode")
    if mode == "mock":
        if not stats.get("synthetic_only") or not op.get("synthetic_only") or op.get("mode") != "official":
            raise ValueError("mock rendering requires two explicitly synthetic reports")
        if out_dir.resolve().is_relative_to((REPO_ROOT / "results").resolve()):
            raise SystemExit("synthetic figures cannot be written inside results/")
    elif op.get("mode") != mode or stats.get("synthetic_only") or op.get("synthetic_only"):
        raise ValueError("statistics and operating reports have different modes")
    if mode == "official" and not (stats.get("step_two_locked") and op.get("step_two_locked")
                                     and step_two_locked(prereg_path)):
        raise SystemExit("official rendering refused: step two is not locked")
    if stats["inputs"]["scores.csv"]["sha256"] != op["scores_sha256"]:
        raise ValueError("statistics and operating reports use different scores")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("render output directory must be empty; preserve existing files")
    cells = checked_csv(stats_dir / "stats_cells.csv", stats["outputs"]["stats_cells.csv"])
    quantities = checked_csv(stats_dir / "swap_quantities.csv", stats["outputs"]["swap_quantities.csv"])
    operating = checked_csv(operating_dir / "operating_cells.csv", op["outputs"]["operating_cells"])
    shifts = checked_csv(operating_dir / "score_shifts.csv", op["outputs"]["score_shifts"])
    merged = merge_swap_tables(cells, operating)
    groups = [6] if mode == "dev" else [1, 2, 3, 4]
    if len(merged) != 40 * len(groups) or set(merged.fold_group) != set(groups):
        raise ValueError("main table must contain 40 dev or 160 official/mock cells")
    effects = quantities[quantities["head"].isin(HEAD_LABELS) & quantities.quantity.isin(("swap_gap", "real_side"))]
    expected_effects = {(head, factor, real, q, group) for head in HEAD_LABELS for factor, real in PANELS
                        for q in ("swap_gap", "real_side") for group in [*groups, 0]}
    actual = list(effects[["head", "factor", "real_source", "quantity", "fold_group"]].itertuples(index=False, name=None))
    if len(actual) != len(expected_effects) or set(actual) != expected_effects:
        raise ValueError("incomplete or duplicate precomputed effects")
    numeric = effects[["estimate", "ci95_low", "ci95_high"]].to_numpy(float)
    if not np.isfinite(numeric).all() or (effects.ci95_low > effects.ci95_high).any():
        raise ValueError("invalid saved effect intervals")
    real_shifts = shifts[(shifts.side == "real") & shifts["head"].isin(HEAD_LABELS)].copy()
    table2 = merged[(merged.factor == "size") & merged["head"].isin(("orig_head", "link_head", "balanced_head"))]
    wide = table2.pivot(index=["fake_source", "real_source", "fold_group", "cell"], columns="head",
                        values=["auroc", "ci_low", "ci_high", "apcer", "bpcer", "threshold", "n_real", "n_fake"])
    wide.columns = [f"{head}_{metric}" for metric, head in wide.columns]
    label = {"dev": "DEVELOPMENT ONLY - fold 5", "mock": "SYNTHETIC TEST DATA", "official": ""}[mode]
    # All checks above precede creation of output files.
    claim_output_directory(out_dir)
    for name, table in (("swap_cells.csv", merged), ("figure2_effects.csv", effects),
                        ("figure2_real_shifts.csv", real_shifts), ("table2.csv", wide.reset_index())):
        table.to_csv(out_dir / name, index=False)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}):
        plot_effects(effects, groups, out_dir, label)
        plot_operating(merged, groups, out_dir, label)
        plot_shifts(real_shifts, groups, out_dir, label)
    result = {"mode": mode, "label": label, "cells": len(merged), "table2_rows": len(wide),
              "intervals": "Saved paired 95% bootstrap intervals; group 0 is the saved equal group mean",
              "inputs": {str(p): sha256(p) for p in (stats_path, op_path)},
              "code_sha256": sha256(Path(__file__)), "matplotlib_version": matplotlib.__version__,
              "outputs": {p.name: {"sha256": sha256(p)} for p in sorted(out_dir.iterdir())
                          if p.is_file() and not p.name.startswith(".")}}
    (out_dir / "render_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats-dir", type=Path, required=True)
    parser.add_argument("--operating-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, default=REPO_ROOT / "PREREGISTRATION.md")
    args = parser.parse_args()
    print(json.dumps(run(stats_dir=args.stats_dir, operating_dir=args.operating_dir,
                         out_dir=args.out_dir, prereg_path=args.prereg), indent=2))


if __name__ == "__main__":
    main()
