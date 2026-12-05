"""Kaggle CPU wrapper of scripts/local_select.py: select Local pooling on fold 5 dev data.

Reads `local.npy` and `index.csv.gz` from kernel source `dinhbaobao/facetrace-extract-local`
and code + manifests from private dataset `nguyentrann0703/facetrace-local-code`.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
ROW_COLUMNS = (
    "pooling",
    "auroc_png244",
    "auroc_jpeg244",
    "auroc_png112",
    "mean_same_style_auroc",
    "delta_from_best",
    "selected",
    "converged",
    "n_iter",
)


def one_match(pattern: str) -> Path:
    hits = sorted({h for depth in range(6) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern)})
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


def main() -> dict:
    start = time.time()
    repo = one_match("src/swaptest/local.py").parents[2]
    features_dir = one_match("local.npy").parent
    sys.path.insert(0, str(repo))

    import pandas as pd

    from scripts.local_select import run

    input_result_path = features_dir / "result.json"
    input_result_found = input_result_path.is_file()
    expected_local_sha256: str | None = None
    expected_index_sha256: str | None = None
    if input_result_found:
        input_result = json.loads(input_result_path.read_text(encoding="utf-8"))
        files = input_result.get("files") if isinstance(input_result, dict) else None
        if isinstance(files, dict):
            if isinstance(files.get("local.npy"), str):
                expected_local_sha256 = files["local.npy"]
            if isinstance(files.get("index.csv.gz"), str):
                expected_index_sha256 = files["index.csv.gz"]

    out_csv = OUT / "pooling_selection.csv"
    out_report = OUT / "pooling_selection_report.json"

    print(
        f"[local_select] repo={repo} features_dir={features_dir} "
        f"input_result_found={input_result_found}",
        flush=True,
    )
    report = run(
        features_dir=features_dir,
        manifests_dir=repo / "manifests",
        out_csv=out_csv,
        out_report=out_report,
        expected_local_sha256=expected_local_sha256,
        expected_index_sha256=expected_index_sha256,
    )

    table = pd.read_csv(out_csv)
    rows = [
        {
            "pooling": str(r["pooling"]),
            "auroc_png244": float(r["auroc_png244"]),
            "auroc_jpeg244": float(r["auroc_jpeg244"]),
            "auroc_png112": float(r["auroc_png112"]),
            "mean_same_style_auroc": float(r["mean_same_style_auroc"]),
            "delta_from_best": float(r["delta_from_best"]),
            "selected": bool(r["selected"]),
            "converged": bool(r["converged"]),
            "n_iter": int(r["n_iter"]),
        }
        for _, r in table[list(ROW_COLUMNS)].iterrows()
    ]

    return {
        "status": "ok",
        "elapsed_sec": round(time.time() - start, 2),
        "selected_pooling": str(report["selected_pooling"]),
        "all_converged": bool(report["all_converged"]),
        "n_poolings": len(rows),
        "local_sha256": str(report["input_sha256"]["local.npy"]),
        "index_sha256": str(report["input_sha256"]["index.csv.gz"]),
        "input_result_found": input_result_found,
        "input_expected_local_sha256": expected_local_sha256,
        "input_expected_index_sha256": expected_index_sha256,
        "rows": rows,
        "prereg_section12_suggestion": str(report["prereg_section12_suggestion"]),
    }


if __name__ == "__main__":
    t0 = time.time()
    try:
        result = main()
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        (OUT / "error.txt").write_text(tb, encoding="utf-8")
        traceback.print_exc()
        result = {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": tb.splitlines()[-1] if tb.splitlines() else "unknown error",
        }
    result["cpu_count"] = os.cpu_count()
    (OUT / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
