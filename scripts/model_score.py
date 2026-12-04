"""Fit the four heads of every fold and write per-image scores (PREREGISTRATION.md section 5).

Two modes:
  dev       fits all 24 heads (convergence report) but scores ONLY the development rows:
            fold 5 validation (group 6) and the development FFHQ list. Allowed before the
            second freeze.
  official  scores every row of scores.scoring_plan. Refuses to run unless the second
            freeze is recorded in PREREGISTRATION.md (section 11, row "Hai").

Inputs: the extraction output (cls.npy, fourier.npy, index.csv.gz), checked against the
sha256 values passed with --expect (from the extraction run's result.json).

  .venv/bin/python scripts/model_score.py --mode dev \
      --features runs/experiments/exp_0007/artifacts --out .work/score_dev
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.heads import FeatureStore, fit_fold, score_rows  # noqa: E402
from src.swaptest.scores import DEV_FOLD, FOLDS, annotate, check_scores, scoring_plan  # noqa: E402

FEATURE_FILES = ("cls.npy", "fourier.npy", "index.csv.gz")
# sha256 of the official extraction output (runs/experiments/exp_0007, kernel
# dinhbaobao/facetrace-extract version 1).
EXPECTED_SHA256 = {
    "cls.npy": "4b2486fc865183a39f4a450db21fe36b9384122bdc4db800a492a5b28febfdab",
    "fourier.npy": "96ffd64030e5057679b731c4148632e4e6e85214f7db428cb19374780643accc",
    "index.csv.gz": "cfb10275964bb780edf5dab36cc582f83adf58c29a65e251d51d90a649a7a033",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def step_two_locked(prereg: Path) -> bool:
    """True when the "Hai" row of the lock table has a commit id."""
    for line in prereg.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] == "Hai":
            return bool(re.search(r"[0-9a-f]{7,40}", cells[2]))
    return False


def development_rows(rows: pd.DataFrame, main: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Fold 5 validation images and the development FFHQ list; nothing else."""
    annotated = annotate(rows.assign(logit=0.0), main, folds)
    keep = (annotated["fold"] == DEV_FOLD) & annotated["role"].isin(["val", "ffhq"])
    return rows[keep.to_numpy()]


def run(mode: str, features_dir: Path, out_dir: Path, repo: Path = REPO_ROOT,
        expected: dict[str, str] | None = EXPECTED_SHA256) -> dict:
    result: dict = {"mode": mode}
    if mode == "official" and not step_two_locked(repo / "PREREGISTRATION.md"):
        raise SystemExit("official scoring refused: step two is not recorded in PREREGISTRATION.md")
    hashes = {name: sha256(features_dir / name) for name in FEATURE_FILES}
    result["input_sha256"] = hashes
    if expected is not None and hashes != expected:
        raise SystemExit(f"feature files differ from the official extraction: {hashes}")

    main = pd.read_csv(repo / "manifests/aiface_main.csv")
    folds = pd.read_csv(repo / "manifests/folds.csv")
    ffhq = {name: pd.read_csv(repo / f"manifests/ffhq_{name}.csv") for name in ("prereg", "dev")}
    store = FeatureStore(np.load(features_dir / "cls.npy"), np.load(features_dir / "fourier.npy"),
                         pd.read_csv(features_dir / "index.csv.gz", dtype={"ffhq_list": "string"}, keep_default_na=False), main, ffhq)

    start = time.time()
    heads = {fold: fit_fold(fold, main, folds, store) for fold in FOLDS}
    result["fit_seconds"] = round(time.time() - start, 1)
    fits = pd.DataFrame([h.info for fold_heads in heads.values() for h in fold_heads.values()])
    result["fits"] = len(fits)
    result["all_converged"] = bool(fits["converged"].all())
    result["max_n_iter"] = int(fits["n_iter"].max())

    expected_rows = scoring_plan(store.plan, main, folds)
    if mode == "dev":
        expected_rows = development_rows(expected_rows, main, folds)
    start = time.time()
    scores = score_rows(expected_rows, heads, store)
    result["score_seconds"] = round(time.time() - start, 1)
    result["score_check"] = check_scores(scores, expected_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    fits.to_csv(out_dir / "fits.csv", index=False)
    scores.to_csv(out_dir / "scores.csv", index=False)
    result["output_sha256"] = {name: sha256(out_dir / name) for name in ("fits.csv", "scores.csv")}
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dev", "official"], required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.mode, args.features, args.out), indent=1))


if __name__ == "__main__":
    main()
