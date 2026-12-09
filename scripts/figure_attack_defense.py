"""Figure: laundering success by number of submissions, and the defense trade-off (addendum 08/12, post hoc).

(a) Share of AI-Face fakes accepted within the first q submissions, q = 1..18, in the target-blind order of
    docs/ADDENDUM_20261208.md section 3 (rows path=order_q of rates_mean.csv), for the seven systems.
(b) Each defense head (and, once run, the path-augmented head of addendum 09/12) of DINOv3 ViT-B/16 (filled) and ViT-L/16 (open, when available): worst shared-path
    BPCER on IMDB-WIKI (discrediting) against 18-path success on AI-Face fakes (laundering), with 95% intervals.

  .venv/bin/python scripts/figure_attack_defense.py            # writes paper/figures/figure_attack_defense.pdf
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXPLORE = ROOT / "results/explore"
OUT = ROOT / ("paper/figures/figure_defense.pdf" if "--only-b" in sys.argv else "paper/figures/figure_attack_defense.pdf")
WIDTH_MM, HEIGHT_MM, FONT_PT = 122, 50, 6.5
ONLY_B = "--only-b" in sys.argv  # 10/12: panel (a) moved out of the main text; panel (b) alone, shorter
SYSTEMS = {"dinov3_vitb16_full": ("orig_head", "DINOv3 B/16"), "dinov3_vitl16": ("orig_head", "DINOv3 L/16"),
           "dinov2_vitl14": ("orig_head", "DINOv2 L/14"), "clip_vitl14": ("orig_head", "CLIP L/14"),
           "npr": ("detector", "NPR"), "univfd": ("detector", "UnivFD"), "sp_dinov3lin": ("detector", "DINOv3-Lin. 7B")}
COLORS = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#000000"]
DEFENSES = {"orig_head": "Original", "w90": "Linked", "w50": "Balanced", "joint_balanced": "Four-var.",
            "canon_orig": "Canon. 112", "canon_joint": "Canon. 112+4v", "canon224_orig": "Canon. 224",
            "canon224_joint": "Canon. 224+4v", "aug18": "Path aug."}
DEFENSE_COLORS = ["#bcbd22", "#7f7f7f", "#6a3d9a", "#b15928", "#1f78b4", "#17becf", "#e31a1c", "#e377c2", "#33a02c"]
AUG_RUNS = {"dinov3_vitb16_full": "dinov3_vitb16_aug", "dinov3_vitl16": "dinov3_vitl16_aug"}  # addendum 09/12
LABEL_OFFSETS = {"Canon. 112+4v": (5, -3), "Canon. 224+4v": (-12, -11), "Canon. 112": (5, -1), "Path aug.": (5, 0)}
BACKBONES = {"dinov3_vitb16_full": ("B/16", "o", True), "dinov3_vitl16": ("L/16", "s", False)}


def rates(system: str) -> pd.DataFrame:
    return pd.read_csv(EXPLORE / system / "rates_mean.csv")


def curve(r: pd.DataFrame, head: str) -> tuple[pd.Series, str]:
    sub = r[(r["head"] == head) & (r["pop"] == "aiface4") & (r.metric == "any_accept")]
    for prefix in ("order_", "any_first_"):
        part = sub[sub.path.str.startswith(prefix)]
        if len(part) == 18:
            part = part.assign(q=part.path.str[len(prefix):].astype(int)).sort_values("q")
            return part.set_index("q").estimate * 100, prefix
    raise ValueError(f"no cumulative curve for {head}")


def point(r: pd.DataFrame, head: str):
    def one(pop, metric, path):
        row = r[(r["head"] == head) & (r["pop"] == pop) & (r.metric == metric) & (r.path == path)]
        return None if row.empty else row.iloc[0]
    x, y = one("imdb_wiki", "bpcer", "worst"), one("aiface4", "any_accept", "any_first_18")
    return None if x is None or y is None else (x, y)


def draw() -> dict:
    rc = {"font.family": "DejaVu Sans", "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
          "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT - .5, "pdf.fonttype": 42, "axes.linewidth": .5,
          "xtick.major.width": .5, "ytick.major.width": .5}
    used = {}
    with plt.rc_context(rc):
        if ONLY_B:
            fig, bx = plt.subplots(1, 1, figsize=(WIDTH_MM / 25.4, 38 / 25.4))
            ax = plt.figure().add_subplot()  # unused stand-in for panel (a)
        else:
            fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4),
                                         gridspec_kw={"width_ratios": [1, 1.15]})
        for color, (system, (head, label)) in zip(COLORS, SYSTEMS.items()):
            c, kind = curve(rates(system), head)
            used[system] = kind
            ax.plot(c.index, c.values, color=color, lw=1, marker="o", ms=1.8, label=label)
        ax.set_xlabel("Submissions per fake (target-blind order)")
        ax.set_ylabel("Fakes accepted (%)")
        ax.set_xticks([1, 2, 6, 10, 14, 18])
        ax.set_ylim(0, 101)
        ax.grid(lw=.3, alpha=.4)
        ax.set_title("(a) Laundering with repeated submissions", fontsize=FONT_PT, loc="left")
        for system, (bb, marker, filled) in BACKBONES.items():
            r = rates(system)
            aug = EXPLORE / AUG_RUNS[system] / "rates_mean.csv"
            r_aug = pd.read_csv(aug) if aug.exists() else r.iloc[:0]
            for i, (head, label) in enumerate(DEFENSES.items()):
                p = point(r_aug if head == "aug18" else r, head)
                if p is None:
                    continue
                x, y = p
                col = DEFENSE_COLORS[i % len(DEFENSE_COLORS)]
                bx.errorbar(x.estimate * 100, y.estimate * 100,
                            xerr=[[100 * (x.estimate - x.ci95_low)], [100 * (x.ci95_high - x.estimate)]],
                            yerr=[[100 * (y.estimate - y.ci95_low)], [100 * (y.ci95_high - y.estimate)]],
                            fmt=marker, ms=3.2, mfc=col if filled else "white", mec=col, ecolor=col, elinewidth=.4,
                            label=f"{label}" if filled else None)
                if filled:
                    offset = LABEL_OFFSETS.get(label, (3, 2))  # keep neighbouring labels apart
                    bx.annotate(label, (x.estimate * 100, y.estimate * 100), xytext=offset,
                                textcoords="offset points",
                                fontsize=FONT_PT - .5, color="#222222")
        bx.set_xlim(right=bx.get_xlim()[1] + 4)
        bx.set_xlabel("Genuine faces rejected, worst path (%)")
        bx.set_ylabel("Fakes accepted,\n18 paths (%)" if ONLY_B else "Fakes accepted, 18 paths (%)")
        bx.grid(lw=.3, alpha=.4)
        if ONLY_B:
            fig.tight_layout(pad=.3)
        else:
            bx.set_title("(b) Defenses (filled B/16, open L/16)", fontsize=FONT_PT, loc="left")
            handles, labels = ax.get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, handlelength=1.2,
                       columnspacing=.9, bbox_to_anchor=(.5, 1.0))
            fig.tight_layout(pad=.3, w_pad=.8, rect=(0, 0, 1, .9))
        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT)
        if "--png" in sys.argv:
            fig.savefig(sys.argv[sys.argv.index("--png") + 1], dpi=300)
        plt.close(fig)
    return used


if __name__ == "__main__":
    kinds = draw()
    if any(k != "order_" for k in kinds.values()):
        print("WARNING: target-blind order missing for", [s for s, k in kinds.items() if k != "order_"],
              "- fell back to the fixed PATHS order", file=sys.stderr)
    print(json.dumps({"out": str(OUT.relative_to(ROOT)), "curve_rows": kinds}))
