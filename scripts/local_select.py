"""Select the exploratory Local head pooling strictly on development data (fold 5).

Evaluates all five poolings in `local.npy` (mean, max, topk8, topk32, cls_attention) on
fold 5 validation STARGAN vs `ffhq_dev` across the three same-style cells (png244, jpeg244,
png112), applying the preregistered 0.005 AUROC simplicity tie-break (PREREGISTRATION.md
section 12). Never touches test folds, folds 1-4/6 validation, `ffhq_prereg`, or `swap_gap`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.local import (  # noqa: E402
    DEFAULT_EXPECTED_DIM,
    DEV_SAME_STYLE_VARIANTS,
    LOCAL_POOLINGS,
    TIE_BREAK_DELTA,
    LocalFeatureStore,
    format_section12_record,
    select_local_pooling_dev,
    sha256_file,
)
from src.swaptest.scores import DEV_FOLD  # noqa: E402
from src.swaptest.variants import DEV_TRIAL_SOURCE  # noqa: E402
from src.swaptest.protocol import validate_development_inputs  # noqa: E402


def run(
    features_dir: Path,
    manifests_dir: Path = REPO_ROOT / "manifests",
    out_csv: Path = Path("results/local/pooling_selection.csv"),
    out_report: Path = Path("results/local/pooling_selection_report.json"),
    expected_local_sha256: str | None = None,
    expected_index_sha256: str | None = None,
    expected_dim: int = DEFAULT_EXPECTED_DIM,
) -> dict:
    validate_development_inputs(manifests_dir, [out_csv, out_report], REPO_ROOT)
    start = time.time()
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

    table = select_local_pooling_dev(main, folds, ffhq["dev"], store)
    selected_row = table.loc[table["selected"]].iloc[0]
    selected_pooling = str(selected_row["pooling"])
    selected_auroc = float(selected_row["mean_same_style_auroc"])
    all_converged = bool(table["converged"].all())

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)

    report = {
        "fold": DEV_FOLD,
        "fake_source": DEV_TRIAL_SOURCE,
        "real_source": "ffhq_dev",
        "same_style_variants": list(DEV_SAME_STYLE_VARIANTS),
        "poolings_order": list(LOCAL_POOLINGS),
        "tie_break_delta": TIE_BREAK_DELTA,
        "expected_dim": int(expected_dim),
        "selected_pooling": selected_pooling,
        "selected_mean_same_style_auroc": selected_auroc,
        "best_mean_same_style_auroc": float(table["mean_same_style_auroc"].max()),
        "n_real": int(selected_row["n_real"]),
        "n_fake": int(selected_row["n_fake"]),
        "all_converged": all_converged,
        "max_n_iter": int(table["n_iter"].max()),
        "input_sha256": input_sha256,
        "output_csv": str(out_csv),
        "output_sha256": {out_csv.name: sha256_file(out_csv)},
        "prereg_section12_suggestion": format_section12_record(selected_pooling, selected_auroc),
        "elapsed_seconds": round(time.time() - start, 2),
    }
    if not all_converged:
        failed_poolings = table.loc[~table["converged"], "pooling"].tolist()
        report["convergence_error"] = f"non-converged poolings: {failed_poolings}"
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not all_converged:
        raise SystemExit(
            f"pooling selection refused: failed to converge for {report['convergence_error']}; "
            f"report written to {out_report}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Select Local head pooling on fold 5 dev data.")
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, default=REPO_ROOT / "manifests")
    parser.add_argument("--expected-local-sha256", type=str, default=None)
    parser.add_argument("--expected-index-sha256", type=str, default=None)
    parser.add_argument("--expected-dim", type=int, default=DEFAULT_EXPECTED_DIM)
    parser.add_argument("--out-csv", type=Path, default=Path("results/local/pooling_selection.csv"))
    parser.add_argument("--out-report", type=Path, default=Path("results/local/pooling_selection_report.json"))
    args = parser.parse_args()

    report = run(
        features_dir=args.features_dir,
        manifests_dir=args.manifests_dir,
        out_csv=args.out_csv,
        out_report=args.out_report,
        expected_local_sha256=args.expected_local_sha256,
        expected_index_sha256=args.expected_index_sha256,
        expected_dim=args.expected_dim,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
