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
    swap, rates, evade = [], [], []
    for name in names:
        q = pd.read_csv(ROOT / name / "quantities.csv").drop_duplicates()  # detector runs repeat fold 0
        sdxl = q[(q.fake == "sdxl_turbo") & (q.fold_group == 0)].set_index(
            ["head", "factor", "real_source", "quantity"]) if "fake" in q else None
        q = q[q.fake == "aiface4"] if "fake" in q else q
        mean = q[q.fold_group == 0].set_index(["head", "factor", "real_source", "quantity"])
        per = q[q.fold_group != 0]
        row = {"name": name}
        for head in ("orig_head", "detector"):
            for factor, rs in (("size", "ffhq"), ("size", "imdb_wiki"), ("jpeg", "ffhq")):
                if (head, factor, rs, "swap_gap") in mean.index:
                    row[f"G {factor} {rs}"] = fmt(mean.loc[head, factor, rs, "swap_gap"])
                    row[f"matched {factor} {rs}"] = f"{mean.loc[head, factor, rs, 'matched_mean'].estimate:.3f}"
        for head in ("orig_head", "detector") if sdxl is not None else ():
            for factor in ("size", "jpeg"):  # SDXL-Turbo fakes against FFHQ reals
                if (head, factor, "ffhq", "swap_gap") in sdxl.index:
                    row[f"SDXL G {factor} ffhq"] = fmt(sdxl.loc[head, factor, "ffhq", "swap_gap"])
                    row[f"SDXL matched {factor} ffhq"] = f"{sdxl.loc[head, factor, 'ffhq', 'matched_mean'].estimate:.3f}"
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
            w = r[r.path.isin(["worst", "worst_per_source"]) & r.metric.isin(["apcer", "bpcer"])]
            for (head, pop, metric), g in w.groupby(["head", "pop", "metric"], sort=False):
                one = g.set_index("path")
                row = dict(name=name, head=head, pop=pop, metric=metric, worst=fmt(one.loc["worst"]),
                           worst_path=one.loc["worst"].get("worst_path", ""))
                if "worst_per_source" in one.index:
                    row["worst_per_source"] = fmt(one.loc["worst_per_source"])
                rates.append(row)
            e = r[r.metric == "evade_given_both_detected"]
            for x in e.itertuples(index=False):
                evade.append(dict(name=name, head=x.head, pop=x.pop, evade=fmt(x)))
            a = r[(r.metric == "any_accept") & (r.path == "any_first_18")]
            for x in a.itertuples(index=False):
                evade.append(dict(name=name, head=x.head, pop=x.pop, any_first_18=fmt(x)))
    print("## Swap gap and weight sweep\n")
    print(pd.DataFrame(swap).set_index("name").T.to_string())
    if rates:
        print("\n## Worst-path error rates (mean over sources; differences are paired)\n")
        print("worst: one path shared by all sources; worst_per_source: each source's own worst path\n")
        print(pd.DataFrame(rates).fillna("").to_string(index=False))
    if evade:
        print("\n## Evasion over the 18 paths (per image)\n")
        print("evade: share of fakes caught at png244 by both this head and the original head that some path"
              " lets through; any_first_18: unconditional\n")
        print(pd.DataFrame(evade).fillna("").to_string(index=False))
    pa = []
    for name in names:
        path = ROOT / name / "path_auroc.csv"
        if path.exists():
            t = pd.read_csv(path)
            for x in t.itertuples(index=False):
                pa.append(dict(name=name, head=x.head, path=x.path, real=x.real_source, auroc=fmt(
                    pd.Series(dict(estimate=x.auroc, ci95_low=x.ci95_low, ci95_high=x.ci95_high))),
                    diff_vs_orig="" if pd.isna(getattr(x, "diff_vs_orig", float("nan"))) else
                    f"{x.diff_vs_orig:+.3f} [{x.diff_ci95_low:+.3f}, {x.diff_ci95_high:+.3f}]"))
    if pa:
        print("\n## AUROC with fakes and reals on the same path (mean over sources)\n")
        print(pd.DataFrame(pa).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])
