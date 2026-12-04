"""Write a MOCK scores.csv with the exact rows of the official run and random logits.

For building and testing stats.py and operating.py before step two is locked. The logits
are synthetic (label effect plus small variant shifts, fixed seed) and say nothing about
any detector. Never commit the output; it goes to .work/ by default.

  .venv/bin/python scripts/model_mock_scores.py [--out .work/mock/scores.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.scores import annotate, check_scores, scoring_plan  # noqa: E402
from src.swaptest.variants import extraction_plan  # noqa: E402

# Synthetic shifts of the "fake" logit per variant; arbitrary, only so cells differ.
MOCK_SHIFT = {"orig": 0.0, "png244": 0.0, "jpeg244": -0.4, "png112": 0.6}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=".work/mock/scores.csv")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    main_manifest = pd.read_csv("manifests/aiface_main.csv")
    folds = pd.read_csv("manifests/folds.csv")
    ffhq = {"prereg": pd.read_csv("manifests/ffhq_prereg.csv"), "dev": pd.read_csv("manifests/ffhq_dev.csv")}
    rows = scoring_plan(extraction_plan(main_manifest, ffhq), main_manifest, folds)

    rng = np.random.default_rng(args.seed)
    labels = annotate(rows.assign(logit=0.0), main_manifest, folds)["label"].to_numpy()
    shift = rows["variant"].map(MOCK_SHIFT).to_numpy()
    rows["logit"] = np.round(rng.normal(0.0, 1.0, len(rows)) + 2.0 * labels + shift, 6)
    print(check_scores(rows, rows.drop(columns="logit")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out, index=False)
    print(f"MOCK scores: {len(rows):,} rows -> {out}")


if __name__ == "__main__":
    main()
