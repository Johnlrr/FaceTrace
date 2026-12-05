"""Export fold-5 development logits, including the separately extracted STARGAN JPEG.

Uses frozen features and fits only the four fold-5 heads. No official scoring mode.
Real feature fitting belongs on Kaggle; local verification uses tiny synthetic inputs.
See docs/development_analysis.md for input pins and consumer commands.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.model_score import EXPECTED_SHA256, FEATURE_FILES, sha256  # noqa: E402
from scripts.stats_swap import manifest_record  # noqa: E402
from src.swaptest.heads import FEATURE_OF_HEAD, FeatureStore, fit_fold, score_rows  # noqa: E402
from src.swaptest.operating import expected_scores_plan, validate_scores  # noqa: E402
from src.swaptest.protocol import (  # noqa: E402
    REGISTERED_MANIFEST_SHA256, claim_output_directory, enforce_mock_inputs,
)
from src.swaptest.scores import DEV_FOLD, HEADS, fold_roles  # noqa: E402
from src.swaptest.variants import DEV_TRIAL_SOURCE  # noqa: E402

# runs/experiments/exp_0008; results/dev/step_two_checks.json, extraction_dev_trial.
TRIAL_SHA256 = {
    "cls.npy": "b04ca55e903eac62fd8bb1a75ad6a7ea4d0e37e7334aa811beff56618074073e",
    "fourier.npy": "440fadc03a2887d9f13748a574a6959f031dbe8f26210a2e421a07072c8dc86e",
    "index.csv.gz": "2fd7bb92467142a990c5de2b94402e7e289d0ef31f781047bec83895cd15da91",
}


def bundle(directory: Path, expected: dict[str, str] | None) -> tuple[dict, pd.DataFrame, dict]:
    records = {}
    for name in FEATURE_FILES:
        path = directory / name
        digest = sha256(path)
        if expected is not None and digest != expected[name]:
            raise SystemExit(f"feature SHA-256 mismatch: {directory.name}/{name}")
        records[name] = {"path": str(path), "sha256": digest}
    index = pd.read_csv(directory / "index.csv.gz", keep_default_na=False)
    if "row" not in index or not np.array_equal(index.row.to_numpy(), np.arange(len(index))):
        raise ValueError(f"invalid feature index row order: {directory}")
    arrays = {name: np.load(directory / f"{name}.npy", mmap_mode="r") for name in ("cls", "fourier")}
    for name, array in arrays.items():
        if array.ndim != 2 or len(array) != len(index) or array.shape[1] == 0:
            raise ValueError(f"feature/index shape mismatch: {directory.name}/{name}")
    return arrays, index, records


def run(*, features_dir: Path, trial_dir: Path, out_dir: Path,
        manifests_dir: Path = REPO_ROOT / "manifests", synthetic: bool = False) -> dict:
    started = time.perf_counter()
    if synthetic:
        enforce_mock_inputs(manifests_dir, [out_dir], REPO_ROOT)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit("development output directory must be empty; preserve existing files")
    inputs: dict = {"manifests": {}}
    for name in ("aiface_main.csv", "folds.csv", "ffhq_dev.csv", "ffhq_prereg.csv"):
        inputs["manifests"][name] = manifest_record(
            manifests_dir / name, None if synthetic else REGISTERED_MANIFEST_SHA256[name])
    main = pd.read_csv(manifests_dir / "aiface_main.csv", keep_default_na=False)
    folds = pd.read_csv(manifests_dir / "folds.csv")
    ffhq = {k: pd.read_csv(manifests_dir / f"ffhq_{k}.csv", keep_default_na=False) for k in ("dev", "prereg")}
    roles = fold_roles(folds)[DEV_FOLD]
    if {g for g, role in roles.items() if role == "val"} != {6}:
        raise ValueError("development fold 5 must validate group 6")
    trial_population = main[(main.generator == DEV_TRIAL_SOURCE) & (main.fold_group == 6)]
    if trial_population.empty or not trial_population.label.eq(1).all():
        raise ValueError("trial requires the group-6 STARGAN fake population")
    arrays, index, inputs["features"] = bundle(features_dir, None if synthetic else EXPECTED_SHA256)
    trial_arrays, trial, inputs["trial"] = bundle(trial_dir, None if synthetic else TRIAL_SHA256)
    # Validate the complete supplement before fitting anything, independent of its order.
    required = {"image_id", "variant", "source", "label", "ffhq_list"}
    if not required.issubset(trial.columns):
        raise ValueError("trial index is missing required columns")
    if (trial.image_id.duplicated().any() or set(trial.image_id) != set(trial_population.image_id)
            or not trial.variant.eq("jpeg244").all() or not trial.source.eq(DEV_TRIAL_SOURCE).all()
            or not trial.label.eq(1).all() or not trial.ffhq_list.eq("").all()):
        raise ValueError("trial index must contain exactly one jpeg244 per group-6 STARGAN image")
    for name, values in trial_arrays.items():
        if values.shape[1] != arrays[name].shape[1] or not np.isfinite(values).all():
            raise ValueError(f"trial {name} features must be finite and match the main feature dimension")
    store = FeatureStore(arrays["cls"], arrays["fourier"], index, main, ffhq)
    timing = {"validate_seconds": time.perf_counter() - started}
    print(json.dumps({"stage": "fit", "fold": DEV_FOLD, "heads": len(HEADS)}), file=sys.stderr)
    then = time.perf_counter()
    heads = fit_fold(DEV_FOLD, main, folds, store)
    timing["fit_seconds"] = time.perf_counter() - then
    fits = pd.DataFrame([head.info for head in heads.values()])
    if not fits.converged.all():
        raise ValueError("development heads did not all converge; refusing to export scores")
    rows = expected_scores_plan(main, folds, ffhq, mode="dev")
    then = time.perf_counter()
    base = score_rows(rows, {DEV_FOLD: heads}, store)
    extra = []
    for name in HEADS:
        values = trial_arrays[FEATURE_OF_HEAD[name]].astype(np.float64)
        extra.append(trial[["image_id", "variant"]].assign(
            head=name, fold=DEV_FOLD, logit=heads[name].logit(values)))
    scores = pd.concat([base, *extra], ignore_index=True)
    validation = validate_scores(scores, main, folds, ffhq, mode="dev")
    timing["score_seconds"] = time.perf_counter() - then
    result = {
        "mode": "dev", "synthetic_only": synthetic, "fold": DEV_FOLD,
        "fits": len(fits), "all_converged": bool(fits.converged.all()), "trial_rows": len(trial),
        "test_images_scored": 0, "ffhq_prereg_scored": 0, "score_check": validation,
        "inputs": inputs,
        "code_sha256": {name: sha256(REPO_ROOT / name) for name in (
            "scripts/stats_dev_scores.py", "src/swaptest/heads.py", "src/swaptest/scores.py",
            "src/swaptest/variants.py", "src/swaptest/operating.py", "src/swaptest/protocol.py")},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    claim_output_directory(out_dir)
    result["outputs"] = {}
    for name, table in (("scores.csv", scores), ("fits.csv", fits)):
        table.to_csv(out_dir / name, index=False)
        result["outputs"][name] = {"rows": len(table), "sha256": sha256(out_dir / name)}
    timing["total_seconds"] = time.perf_counter() - started
    result["timing"] = timing
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "done", "rows": len(scores), "seconds": timing["total_seconds"]}), file=sys.stderr)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "manifests")
    parser.add_argument("--synthetic", action="store_true", help="Invented, disjoint IDs only; output outside results/")
    args = parser.parse_args()
    print(json.dumps(run(features_dir=args.features, trial_dir=args.trial, out_dir=args.out_dir,
                         manifests_dir=args.manifests_dir, synthetic=args.synthetic), indent=2))


if __name__ == "__main__":
    main()
