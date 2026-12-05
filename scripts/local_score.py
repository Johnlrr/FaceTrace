"""Fit and score the exploratory Local head (`local_head`, PREREGISTRATION.md section 12).

Two modes:
  dev       Fits fold 5 only and scores strictly fold 5 dev rows (group-6 STARGAN,
            group-6 imdb_wiki, and `ffhq_dev`). Allowed before step two is locked.
  official  Fits all 6 folds and scores the exact `(image_id, variant, fold)` rows of
            `orig_head` in `scores.csv` with `head = "local_head"`. Refuses to run unless:
              1. Step two is locked in `PREREGISTRATION.md` section 11,
              2. Section 12 records a matching pooling,
              3. Both `--expected-local-sha256` and `--expected-index-sha256` are provided,
              4. `--expected-dim` is 768, and
              5. Any `--selection-csv` (or default `results/local/pooling_selection.csv`)
                 matches `--pooling`.
            `--allow-unlocked-mock` bypasses the preregistration lock ONLY for synthetic
            mock manifests outside `manifests/` and outputs outside `results/`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.local import (  # noqa: E402
    DEFAULT_EXPECTED_DIM,
    DEV_GROUP,
    LOCAL_HEAD_NAME,
    LOCAL_POOLINGS,
    REGISTERED_MANIFEST_SHA256,
    LocalFeatureStore,
    ProtocolLockError,
    _extract_section_lines,
    check_official_local_allowed,
    dev_local_score_plan,
    fit_local_fold,
    official_local_score_plan,
    recorded_local_pooling,
    score_local_rows,
    sha256_file,
    step_two_locked,
)
from src.swaptest.scores import DEV_FOLD, FOLDS, check_scores  # noqa: E402
from src.swaptest.variants import DEV_TRIAL_SOURCE  # noqa: E402
from src.swaptest.protocol import enforce_mock_inputs, validate_development_inputs  # noqa: E402

_SHA256_RE = re.compile(r"\b[0-9a-f]{64}\b")


def _default_out_csv(mode: str, allow_unlocked_mock: bool) -> Path:
    if allow_unlocked_mock:
        return Path(".work/local_mock/scores_local.csv")
    if mode == "official":
        return Path("results/local/scores_local.csv")
    return Path(".work/local_dev/scores_local.csv")


def _registered_manifest_hashes(prereg_path: Path) -> set[str]:
    """Registered SHA-256 digests of `aiface_main.csv` and `ffhq_prereg.csv`."""
    hashes = set(REGISTERED_MANIFEST_SHA256.values())
    for candidate in (REPO_ROOT / "PREREGISTRATION.md", prereg_path):
        if not candidate.is_file():
            continue
        sec2 = _extract_section_lines(candidate.read_text(encoding="utf-8"), 2)
        for line in sec2:
            if "aiface_main.csv" in line or "ffhq_prereg.csv" in line:
                hashes.update(m.lower() for m in _SHA256_RE.findall(line))
    return hashes


def _enforce_mock_safety(
    manifests_dir: Path,
    out_csv: Path,
    out_report: Path,
    prereg: Path,
) -> None:
    """Prevent `--allow-unlocked-mock` from ever touching real manifests or `results/`."""
    enforce_mock_inputs(manifests_dir, [out_csv, out_report], REPO_ROOT)
    repo_manifests = (REPO_ROOT / "manifests").resolve()
    if manifests_dir.resolve() == repo_manifests:
        raise SystemExit(
            "refused: --allow-unlocked-mock cannot run against the repository manifests/ directory"
        )

    registered_hashes = _registered_manifest_hashes(prereg)
    for filename in ("aiface_main.csv", "ffhq_prereg.csv"):
        candidate = manifests_dir / filename
        if candidate.is_file():
            actual = sha256_file(candidate)
            if actual in registered_hashes:
                raise SystemExit(
                    f"refused: --allow-unlocked-mock detected registered manifest {filename} "
                    f"(sha256 {actual})"
                )

    results_dir = (REPO_ROOT / "results").resolve()
    for label, path in (("--out-csv", out_csv), ("--out-report", out_report)):
        resolved = path.resolve()
        if resolved == results_dir or resolved.is_relative_to(results_dir):
            raise SystemExit(
                f"refused: --allow-unlocked-mock cannot write {label} inside {results_dir}"
            )


def _validate_selection_csv(selection_csv: Path, pooling: str) -> str:
    """Verify `selection_csv` has exactly one selected pooling matching `pooling`."""
    if not selection_csv.is_file():
        raise SystemExit(f"selection CSV not found: {selection_csv}")
    df = pd.read_csv(selection_csv)
    if "pooling" not in df.columns or "selected" not in df.columns:
        raise SystemExit(f"selection CSV missing required columns 'pooling'/'selected': {selection_csv}")
    selected_mask = df["selected"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    selected_rows = df.loc[selected_mask]
    if len(selected_rows) != 1:
        raise SystemExit(
            f"selection CSV must have exactly 1 selected row, found {len(selected_rows)}: {selection_csv}"
        )
    selected_pooling = str(selected_rows.iloc[0]["pooling"]).strip()
    if selected_pooling != pooling:
        raise SystemExit(
            f"pooling mismatch: --pooling {pooling!r} does not match selection CSV "
            f"{selected_pooling!r} ({selection_csv})"
        )
    return selected_pooling


def run(
    mode: str,
    pooling: str,
    features_dir: Path,
    manifests_dir: Path = REPO_ROOT / "manifests",
    prereg: Path = REPO_ROOT / "PREREGISTRATION.md",
    out_csv: Path | None = None,
    out_report: Path | None = None,
    expected_local_sha256: str | None = None,
    expected_index_sha256: str | None = None,
    expected_dim: int = DEFAULT_EXPECTED_DIM,
    selection_csv: Path | None = None,
    allow_unlocked_mock: bool = False,
) -> dict:
    if mode not in ("dev", "official"):
        raise ValueError(f"unsupported mode {mode!r}")
    if pooling not in LOCAL_POOLINGS:
        raise ValueError(f"unknown pooling {pooling!r}; expected one of {LOCAL_POOLINGS}")

    resolved_out_csv = out_csv if out_csv is not None else _default_out_csv(mode, allow_unlocked_mock)
    resolved_out_report = (
        out_report if out_report is not None else resolved_out_csv.with_name("local_score_report.json")
    )

    if allow_unlocked_mock:
        _enforce_mock_safety(manifests_dir, resolved_out_csv, resolved_out_report, prereg)
    elif mode == "dev":
        validate_development_inputs(manifests_dir, [resolved_out_csv, resolved_out_report], REPO_ROOT)

    locked = step_two_locked(prereg) if prereg.is_file() else False
    recorded: str | None = None
    checked_selection_csv: str | None = None

    if mode == "official":
        if not allow_unlocked_mock:
            if expected_dim != DEFAULT_EXPECTED_DIM:
                raise SystemExit(
                    f"official Local scoring refused: --expected-dim must be {DEFAULT_EXPECTED_DIM}, "
                    f"got {expected_dim}"
                )
            if not (expected_local_sha256 and expected_local_sha256.strip()) or not (
                expected_index_sha256 and expected_index_sha256.strip()
            ):
                raise SystemExit(
                    "official Local scoring refused: --expected-local-sha256 and "
                    "--expected-index-sha256 are required (from facetrace-extract-local result.json['files'])"
                )
            try:
                check_official_local_allowed(prereg, pooling)
                recorded = recorded_local_pooling(prereg)
            except ProtocolLockError as exc:
                raise SystemExit(str(exc)) from exc
            default_sel = REPO_ROOT / "results/local/pooling_selection.csv"
            sel_to_check = selection_csv if selection_csv is not None else (default_sel if default_sel.is_file() else None)
            if sel_to_check is not None:
                _validate_selection_csv(sel_to_check, pooling)
                checked_selection_csv = str(sel_to_check)
        else:
            if selection_csv is not None:
                _validate_selection_csv(selection_csv, pooling)
                checked_selection_csv = str(selection_csv)
    elif selection_csv is not None:
        _validate_selection_csv(selection_csv, pooling)
        checked_selection_csv = str(selection_csv)

    main = pd.read_csv(manifests_dir / "aiface_main.csv")
    folds = pd.read_csv(manifests_dir / "folds.csv")
    ffhq = {name: pd.read_csv(manifests_dir / f"ffhq_{name}.csv") for name in ("prereg", "dev")}

    store = LocalFeatureStore.from_dir(
        features_dir,
        main,
        ffhq,
        expected_local_sha256=expected_local_sha256,
        expected_index_sha256=expected_index_sha256,
        expected_dim=expected_dim,
    )
    input_sha256 = {
        "local.npy": store.local_sha256,
        "index.csv.gz": store.index_sha256,
    }

    target_folds = (DEV_FOLD,) if mode == "dev" else FOLDS
    fit_start = time.time()
    heads = {fold: fit_local_fold(fold, pooling, main, folds, store) for fold in target_folds}
    fit_seconds = round(time.time() - fit_start, 2)
    fits = [heads[fold].info for fold in target_folds]

    has_trial_jpeg: bool | None = None
    if mode == "dev":
        stargan_ids = main.loc[
            (main["fold_group"] == DEV_GROUP) & (main["generator"] == DEV_TRIAL_SOURCE),
            "image_id",
        ].tolist()
        has_trial_jpeg = bool(stargan_ids) and store.has_pairs(stargan_ids, ["jpeg244"] * len(stargan_ids))
        expected_rows = dev_local_score_plan(store.plan, main, folds, include_dev_trial_jpeg=has_trial_jpeg)
    else:
        expected_rows = official_local_score_plan(store.plan, main, folds)

    score_start = time.time()
    scores = score_local_rows(expected_rows, heads, pooling, store)
    score_seconds = round(time.time() - score_start, 2)
    score_check = check_scores(scores, expected_rows)

    resolved_out_csv.parent.mkdir(parents=True, exist_ok=True)
    resolved_out_report.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(resolved_out_csv, index=False)

    report = {
        "mode": mode,
        "head": LOCAL_HEAD_NAME,
        "pooling": pooling,
        "expected_dim": int(expected_dim),
        "allow_unlocked_mock": bool(allow_unlocked_mock),
        "prereg_step_two_locked": bool(locked),
        "prereg_recorded_pooling": recorded,
        "selection_csv_checked": checked_selection_csv,
        "folds_fit": list(target_folds),
        "fits": fits,
        "all_converged": bool(all(f["converged"] for f in fits)),
        "max_n_iter": int(max(f["n_iter"] for f in fits)),
        "fit_seconds": fit_seconds,
        "score_seconds": score_seconds,
        "score_check": score_check,
        "input_sha256": input_sha256,
        "output_csv": str(resolved_out_csv),
        "output_sha256": {resolved_out_csv.name: sha256_file(resolved_out_csv)},
    }
    if mode == "dev":
        report["include_dev_trial_jpeg"] = bool(has_trial_jpeg)
    resolved_out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and score the exploratory Local head.")
    parser.add_argument("--mode", choices=["dev", "official"], required=True)
    parser.add_argument("--pooling", choices=list(LOCAL_POOLINGS), required=True)
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "manifests")
    parser.add_argument("--prereg", type=Path, default=REPO_ROOT / "PREREGISTRATION.md")
    parser.add_argument("--out-csv", type=Path, default=None)
    parser.add_argument("--out-report", type=Path, default=None)
    parser.add_argument("--expected-local-sha256", type=str, default=None)
    parser.add_argument("--expected-index-sha256", type=str, default=None)
    parser.add_argument("--expected-dim", type=int, default=DEFAULT_EXPECTED_DIM)
    parser.add_argument("--selection-csv", type=Path, default=None)
    parser.add_argument("--allow-unlocked-mock", action="store_true", default=False)
    args = parser.parse_args()

    report = run(
        mode=args.mode,
        pooling=args.pooling,
        features_dir=args.features_dir,
        manifests_dir=args.manifests_dir,
        prereg=args.prereg,
        out_csv=args.out_csv,
        out_report=args.out_report,
        expected_local_sha256=args.expected_local_sha256,
        expected_index_sha256=args.expected_index_sha256,
        expected_dim=args.expected_dim,
        selection_csv=args.selection_csv,
        allow_unlocked_mock=args.allow_unlocked_mock,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
