"""Draw the resolution weight sweep from committed aggregate CSVs.

No scores or intervals are computed. ``--check`` is read-only and exits with
0 for current artifacts, 1 for stale/missing artifacts, or 2 for invalid data.
Text inputs use canonical LF SHA-256 hashes so Git's Windows line endings do
not invalidate an otherwise identical figure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ("dinov3_vitb16_full", "dinov3_vitl16", "dinov2_vitl14", "clip_vitl14")
LABELS = ("DINOv3 ViT-B/16", "DINOv3 ViT-L/16", "DINOv2 ViT-L/14", "CLIP ViT-L/14")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")
POPS = ("ffhq", "imdb_wiki")
HEAD_WEIGHTS = {"w10": 0.1, "w30": 0.3, "w50": 0.5, "w70": 0.7, "w90": 0.9}
WIDTH_MM, HEIGHT_MM, FONT_PT = 122, 28, 6.5
STEM = "figure_weight_sweep"


def digest(path: Path, *, text: bool = False) -> str:
    content = path.read_bytes()
    if text:
        content = content.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def load_data(root: Path = ROOT) -> pd.DataFrame:
    """Return exactly 4 backbones x 5 weights x 2 real sources, in plot order."""
    frames = []
    required = {"head", "factor", "real_source", "fake", "quantity", "fold_group",
                "estimate", "ci95_low", "ci95_high", "n_groups"}
    for backbone in BACKBONES:
        path = root / "results/explore" / backbone / "quantities.csv"
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = frame.loc[frame["head"].isin(HEAD_WEIGHTS)
                         & frame.factor.eq("size") & frame.quantity.eq("swap_gap")
                         & frame.fake.eq("aiface4") & frame.fold_group.eq(0)
                         & frame.real_source.isin(POPS)].copy()
        if len(rows) != 10 or rows.duplicated(["head", "real_source"]).any():
            raise ValueError(f"{backbone}: expected exactly one row for each of 5 weights x 2 sources")
        for column in ("estimate", "ci95_low", "ci95_high", "n_groups"):
            rows[column] = pd.to_numeric(rows[column], errors="raise")
            if not np.isfinite(rows[column]).all():
                raise ValueError(f"{backbone}: nonfinite {column}")
        if not rows.n_groups.eq(4).all():
            raise ValueError(f"{backbone}: every selected mean must have n_groups=4")
        if (rows.ci95_low > rows.ci95_high).any():
            raise ValueError(f"{backbone}: reversed 95% interval")
        rows["backbone"] = backbone
        rows["pop"] = rows.real_source
        rows["weight"] = rows["head"].map(HEAD_WEIGHTS)
        rows = rows.set_index(["pop", "weight"]).loc[
            pd.MultiIndex.from_product([POPS, sorted(HEAD_WEIGHTS.values())])].reset_index()
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def header(root: Path) -> dict:
    inputs = {f"results/explore/{name}/quantities.csv":
              digest(root / "results/explore" / name / "quantities.csv", text=True)
              for name in BACKBONES}
    inputs["scripts/figure_weight_sweep.py"] = digest(Path(__file__), text=True)
    return {"inputs_sha256": inputs, "text_hash_mode": "canonical_lf",
            "rows": 40, "size_mm": [WIDTH_MM, HEIGHT_MM], "min_font_pt": FONT_PT,
            "matplotlib_version": matplotlib.__version__}


def draw(data: pd.DataFrame, out_dir: Path) -> None:
    rc = {"font.family": "DejaVu Sans", "font.size": FONT_PT,
          "axes.titlesize": 7, "axes.labelsize": FONT_PT,
          "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
          "legend.fontsize": FONT_PT, "pdf.fonttype": 42,
          "axes.linewidth": 0.5, "xtick.major.width": 0.5,
          "ytick.major.width": 0.5, "mathtext.default": "regular"}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), sharey=True)
        for ax, pop, title in zip(axes, POPS, ("FFHQ", "IMDB-WIKI")):
            for backbone, label, color, marker in zip(BACKBONES, LABELS, COLORS, MARKERS):
                rows = data[(data.backbone == backbone) & (data["pop"] == pop)]
                x = rows.weight.to_numpy()
                # Absolute endpoints preserve percentile intervals even when the
                # saved point estimate falls outside the interval.
                ax.fill_between(x, rows.ci95_low.to_numpy(), rows.ci95_high.to_numpy(),
                                color=color, alpha=0.13, linewidth=0)
                ax.vlines(x, rows.ci95_low, rows.ci95_high, color=color, linewidth=0.65)
                ax.plot(x, rows.estimate, color=color, marker=marker, markersize=2.5,
                        linewidth=0.85, label=label, zorder=3)
            ax.axhline(0, color="#555555", linewidth=0.6)
            ax.set_title(title, loc="left", pad=3)
            ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
            ax.set_xlim(0.07, 0.93)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            ax.set_xlabel("Training weight $w$", labelpad=2)
            ax.tick_params(length=2, pad=2)
            ax.grid(axis="y", color="#dedede", linewidth=0.4)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Swap gap $G(w)$", labelpad=3)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False,
                   bbox_to_anchor=(0.54, 0.005), handlelength=1.6, handletextpad=0.5,
                   columnspacing=1.4, labelspacing=0.4)
        fig.subplots_adjust(left=0.12, right=0.99, top=0.88, bottom=0.42, wspace=0.13)
        fig.savefig(out_dir / f"{STEM}.pdf", metadata={"Author": None, "CreationDate": None,
                    "ModDate": None, "Creator": None, "Producer": None})
        fig.savefig(out_dir / f"{STEM}.png", dpi=200, metadata={"Software": None})
        plt.close(fig)


def run(root: Path = ROOT, out_dir: Path = ROOT / "paper/figures") -> dict:
    data = load_data(root)
    provenance = header(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(data, out_dir)
    outputs = {f"{STEM}.{ext}": digest(out_dir / f"{STEM}.{ext}") for ext in ("pdf", "png")}
    saved = {**provenance, "outputs_sha256": outputs}
    (out_dir / f"{STEM}_manifest.json").write_text(
        json.dumps(saved, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return {"status": "written", "output": str(out_dir / f"{STEM}.pdf"), "rows": len(data)}


def check(root: Path, out_dir: Path) -> dict:
    load_data(root)
    expected = header(root)
    try:
        saved = json.loads((out_dir / f"{STEM}_manifest.json").read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in expected.items()):
            return {"status": "stale", "reason": "inputs or rendering configuration changed"}
        for ext in ("pdf", "png"):
            name = f"{STEM}.{ext}"
            if digest(out_dir / name) != saved.get("outputs_sha256", {}).get(name):
                return {"status": "stale", "reason": f"{name} digest changed"}
    except (OSError, ValueError, AttributeError):
        return {"status": "stale", "reason": "missing or invalid output manifest/artifact"}
    return {"status": "ok", "rows": 40}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="root of saved input tables")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper/figures")
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()
    try:
        report = check(args.root, args.out_dir) if args.check else run(args.root, args.out_dir)
    except (OSError, ValueError, KeyError) as exc:
        report = {"status": "invalid", "reason": str(exc)}
    print(json.dumps(report, sort_keys=True))
    return {"ok": 0, "written": 0, "stale": 1, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
