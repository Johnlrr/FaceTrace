"""One table across backbones and detectors from results/explore/<name>/ (explore_analysis.py).

Per name: swap gap of the original head (size on FFHQ and imdb_wiki, JPEG on FFHQ), the
weight-sweep contrast D and the end points G(w90), G(w10) with the number of sources whose
gap changes sign, matched AUROC at both ends, and the worst-path APCER / BPCER of every head.

  .venv/bin/python scripts/explore_summary.py dinov3_vitb16_full clip_vitl14 ... > results/explore/summary.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results/explore"


def fmt(row) -> str:
    return f"{row.estimate:.3f} [{row.ci95_low:.3f}, {row.ci95_high:.3f}]"


def main(names: list[str]) -> None:
    swap, rates = [], []
    for name in names:
        q = pd.read_csv(ROOT / name / "quantities.csv")
        q = q[q.fake == "aiface4"] if "fake" in q else q
        mean = q[q.fold_group == 0].set_index(["head", "factor", "real_source", "quantity"])
        per = q[q.fold_group != 0]
        row = {"name": name}
        for head in ("orig_head", "detector"):
            for factor, rs in (("size", "ffhq"), ("size", "imdb_wiki"), ("jpeg", "ffhq")):
                if (head, factor, rs, "swap_gap") in mean.index:
                    row[f"G {factor} {rs}"] = fmt(mean.loc[head, factor, rs, "swap_gap"])
                    row[f"matched {factor} {rs}"] = f"{mean.loc[head, factor, rs, 'matched_mean'].estimate:.3f}"
        for rs in ("ffhq", "imdb_wiki"):
            if ("w90-w10", "size", rs, "D") in mean.index:
                row[f"D {rs}"] = fmt(mean.loc["w90-w10", "size", rs, "D"])
                for h in ("w90", "w10"):
                    row[f"G {h} {rs}"] = fmt(mean.loc[h, "size", rs, "swap_gap"])
                    row[f"matched {h} {rs}"] = f"{mean.loc[h, 'size', rs, 'matched_mean'].estimate:.3f}"
                g = per[(per["head"] == "w10") & (per.factor == "size") & (per.real_source == rs)
                        & (per.quantity == "swap_gap")]
                row[f"w10 sources < 0 {rs}"] = f"{int((g.ci95_high < 0).sum())}/{len(g)} (CI), {int((g.estimate < 0).sum())}/{len(g)} (point)"
        swap.append(row)
        path = ROOT / name / "rates_mean.csv"
        if path.exists():
            r = pd.read_csv(path)
            r = r[(r.path == "worst") & r.metric.isin(["apcer", "bpcer"])]
            for x in r.itertuples(index=False):
                rates.append(dict(name=name, head=x.head, pop=x.pop, metric=x.metric, worst=fmt(x),
                                  worst_path=getattr(x, "worst_path", "")))
    print("## Swap gap and weight sweep\n")
    print(pd.DataFrame(swap).set_index("name").T.to_string())
    if rates:
        print("\n## Worst-path error rates (mean over sources; differences are paired)\n")
        print(pd.DataFrame(rates).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
