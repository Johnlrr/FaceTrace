"""Validate `scores.csv` and compute operating-point metrics, thresholds, and score shifts.

Usage:
  python scripts/operating_eval.py --mode dev --scores .work/score_dev/scores.csv --out-dir .work/operating_dev
  python scripts/operating_eval.py --mode official --scores .work/scores/scores.csv --out-dir results/operating

Pre-step-2-lock embargo:
  - `--mode dev` strictly enforces that only fold 5 validation (group 6) and `ffhq_dev.csv`
    rows are present, and refuses any row from test, folds 1-4/6, or `ffhq_prereg.csv`.
  - `--mode official` refuses to run until step two is recorded in `PREREGISTRATION.md`,
    unless `--allow-unlocked-mock` is explicitly passed for synthetic/mock score testing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.operating import (  # noqa: E402
    EXPLORATORY_HEADS_BY_FACTOR,
    compute_score_shifts,
    compute_swap_operating,
    compute_thresholds,
    step_two_locked,
    validate_scores,
)
from src.swaptest.scores import annotate  # noqa: E402
from src.swaptest.protocol import enforce_mock_inputs, validate_development_inputs  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(
    *,
    mode: str,
    scores_path: Path,
    out_dir: Path,
    manifests_dir: Path = REPO_ROOT / "manifests",
    prereg_path: Path = REPO_ROOT / "PREREGISTRATION.md",
    allow_unlocked_mock: bool = False,
    include_exploratory_jpeg_heads: bool = False,
) -> dict:
    if allow_unlocked_mock:
        enforce_mock_inputs(manifests_dir, [out_dir], REPO_ROOT)
    elif mode == "dev":
        validate_development_inputs(manifests_dir, [out_dir], REPO_ROOT)
    locked = step_two_locked(prereg_path) if prereg_path.exists() else False
    if mode == "official" and not locked and not allow_unlocked_mock:
        raise SystemExit(
            "official operating evaluation refused: step two is not recorded in PREREGISTRATION.md "
            "(pass --allow-unlocked-mock only for synthetic/mock score files)"
        )

    main = pd.read_csv(manifests_dir / "aiface_main.csv")
    folds = pd.read_csv(manifests_dir / "folds.csv")
    ffhq = {
        "prereg": pd.read_csv(manifests_dir / "ffhq_prereg.csv"),
        "dev": pd.read_csv(manifests_dir / "ffhq_dev.csv"),
    }
    scores = pd.read_csv(scores_path)

    validation = validate_scores(scores, main, folds, ffhq, mode=mode, raise_on_error=True)
    annotated = annotate(scores, main, folds)

    heads_by_factor = EXPLORATORY_HEADS_BY_FACTOR if include_exploratory_jpeg_heads else None
    thresholds = compute_thresholds(annotated, folds)
    operating_cells = compute_swap_operating(annotated, thresholds, mode=mode, heads_by_factor=heads_by_factor)
    score_shifts = compute_score_shifts(annotated, thresholds, mode=mode, heads_by_factor=heads_by_factor)

    out_dir.mkdir(parents=True, exist_ok=True)
    thresholds_path = out_dir / "thresholds.csv"
    operating_path = out_dir / "operating_cells.csv"
    shifts_path = out_dir / "score_shifts.csv"
    report_path = out_dir / "validation_report.json"

    thresholds.to_csv(thresholds_path, index=False)
    operating_cells.to_csv(operating_path, index=False)
    score_shifts.to_csv(shifts_path, index=False)

    summary = {
        "mode": mode,
        "step_two_locked": locked,
        "unlocked_mock": bool(mode == "official" and not locked and allow_unlocked_mock),
        "synthetic_only": bool(allow_unlocked_mock),
        "include_exploratory_jpeg_heads": bool(include_exploratory_jpeg_heads),
        "scores_path": str(scores_path),
        "scores_sha256": _sha256(scores_path),
        "validation": validation,
        "outputs": {
            "thresholds": {"path": str(thresholds_path), "rows": int(len(thresholds)), "sha256": _sha256(thresholds_path)},
            "operating_cells": {"path": str(operating_path), "rows": int(len(operating_cells)), "sha256": _sha256(operating_path)},
            "score_shifts": {"path": str(shifts_path), "rows": int(len(score_shifts)), "sha256": _sha256(shifts_path)},
        },
    }
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate scores.csv and compute operating-point tables.")
    parser.add_argument("--mode", choices=["dev", "official"], required=True)
    parser.add_argument("--scores", type=Path, required=True, help="Path to per-image scores.csv")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for operating tables")
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "manifests")
    parser.add_argument("--prereg", type=Path, default=REPO_ROOT / "PREREGISTRATION.md")
    parser.add_argument(
        "--allow-unlocked-mock",
        action="store_true",
        help="Allow --mode official before step two is locked (ONLY for synthetic/mock scores).",
    )
    parser.add_argument(
        "--include-exploratory-jpeg-heads",
        action="store_true",
        help="Include exploratory intervention heads (link_head, balanced_head) on the jpeg factor.",
    )
    args = parser.parse_args()
    summary = run(
        mode=args.mode,
        scores_path=args.scores,
        out_dir=args.out_dir,
        manifests_dir=args.manifests_dir,
        prereg_path=args.prereg,
        allow_unlocked_mock=args.allow_unlocked_mock,
        include_exploratory_jpeg_heads=args.include_exploratory_jpeg_heads,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
