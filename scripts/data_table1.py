"""Collect Table 1 inputs: metadata-only baselines per dataset and sampling design.

For every results file given, picks the best baseline by median validation AUROC over
generators (preregistration, comparison 1); ties go to the higher mean validation AUROC,
then to the simpler baseline (order in SIMPLICITY) and reports, on test generators, the median
and minimum AUROC and Balanced Accuracy of that baseline. Numbers only; no prose.

    python scripts/data_table1.py \
        --result "AI-Face, imdb_wiki real=results/audit/metadata_baselines_main.csv" \
        --result "ArtiFact=results/audit/artifact/artifact_baselines.csv" \
        --out results/audit/table1_metadata_baselines.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SIMPLICITY = ["extension", "file_size", "size_tree", "metadata_tree"]


def best_baseline(results: pd.DataFrame) -> pd.DataFrame:
    per_generator = results[results["generator"] != "ALL"]
    by_val = per_generator[per_generator["split"] == "val"].groupby("baseline")["auroc"]
    val = by_val.median()
    ranking = pd.DataFrame({"median": val, "mean": by_val.mean(),
                            "simple": [-SIMPLICITY.index(b) for b in val.index]})
    best = ranking.sort_values(["median", "mean", "simple"], ascending=False).index[0]
    test = per_generator[(per_generator["split"] == "test") & (per_generator["baseline"] == best)]
    rows = []
    for baseline, frame in per_generator[per_generator["split"] == "test"].groupby("baseline"):
        rows.append({
            "baseline": baseline,
            "chosen_on_val": baseline == best,
            "val_median_auroc": round(float(val.get(baseline, float("nan"))), 3),
            "test_generators": int(frame["generator"].nunique()),
            "test_median_auroc": round(float(frame["auroc"].median()), 3),
            "test_min_auroc": round(float(frame["auroc"].min()), 3),
            "test_median_bacc": round(float(frame["bacc"].median()), 3),
            "test_min_bacc": round(float(frame["bacc"].min()), 3),
        })
    assert not test.empty
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result", action="append", required=True, metavar="LABEL=CSV")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = []
    for spec in args.result:
        label, path = spec.rsplit("=", 1)
        tables.append(best_baseline(pd.read_csv(path)).assign(setting=label))
    table = pd.concat(tables, ignore_index=True)
    table = table[["setting"] + [c for c in table.columns if c != "setting"]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
