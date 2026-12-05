"""Offline CPU development export -> paired statistics -> operating tables -> figures."""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def find_bundle(input_root: Path, expected: dict[str, str]) -> Path:
    hits = []
    for path in input_root.rglob("result.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if all(data.get("files", {}).get(name) == digest for name, digest in expected.items()):
            hits.append(path.parent)
    if len(hits) != 1:
        raise ValueError(f"expected exactly one pinned extraction bundle, found {len(hits)}: {hits}")
    return hits[0]


def run_job(*, input_root: Path = Path("/kaggle/input"), out_dir: Path = Path("/kaggle/working"),
            parameters: dict | None = None) -> dict:
    start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    owned = ("scores", "calibration", "stats", "operating", "figures", "swap_cells.csv",
             "merge_report.json", "result.json", "traceback.txt", ".stats-dev.lock")
    if any((out_dir / name).exists() for name in owned):
        raise SystemExit("job output already exists; preserve it and use a new working directory")
    # Outside the failure handler: a rejected rerun must not replace result.json.
    try:
        with (out_dir / ".stats-dev.lock").open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        raise SystemExit("job output is already reserved; preserve the existing run") from None
    try:
        matches = list(input_root.rglob("scripts/stats_dev_scores.py"))
        if len(matches) != 1:
            raise ValueError(f"expected one committed code input with stats_dev_scores.py, found {len(matches)}")
        repo = matches[0].parents[1]
        sys.path.insert(0, str(repo))
        from scripts.stats_dev_scores import EXPECTED_SHA256, TRIAL_SHA256, run as export
        from scripts.stats_swap import run as stats
        from scripts.operating_eval import run as operating
        from scripts.operating_merge import run as merge
        from scripts.stats_render import run as render

        replicates = (parameters or {}).get("replicates", 2000)
        if type(replicates) is not int or replicates < 20:
            raise ValueError("development bootstrap replicates must be an integer >= 20")
        main_features = find_bundle(input_root, EXPECTED_SHA256)
        trial_features = find_bundle(input_root, TRIAL_SHA256)
        manifests = repo / "manifests"
        export_report = export(features_dir=main_features, trial_dir=trial_features,
                               out_dir=out_dir / "scores", manifests_dir=manifests)
        # 20 of the planned 2000 draws (1%) provide a measured CPU estimate first.
        calibration = stats(mode="dev", scores_path=out_dir / "scores/scores.csv", manifests_dir=manifests,
                            out_dir=out_dir / "calibration", replicates=20)
        estimate = calibration["seconds"] * replicates / 20
        print(json.dumps({"stage": "statistics", "replicates": replicates,
                          "estimated_seconds": round(estimate, 1)}), flush=True)
        stats_report = stats(mode="dev", scores_path=out_dir / "scores/scores.csv", manifests_dir=manifests,
                             out_dir=out_dir / "stats", replicates=replicates)
        op_report = operating(mode="dev", scores_path=out_dir / "scores/scores.csv", manifests_dir=manifests,
                              out_dir=out_dir / "operating")
        merged = merge(stats_path=out_dir / "stats/stats_cells.csv",
                       operating_path=out_dir / "operating/operating_cells.csv",
                       out_path=out_dir / "swap_cells.csv", report_path=out_dir / "merge_report.json")
        render_report = render(stats_dir=out_dir / "stats", operating_dir=out_dir / "operating",
                               out_dir=out_dir / "figures", prereg_path=repo / "PREREGISTRATION.md")
        result = {"stage": "done", "mode": "dev", "synthetic_only": False,
                  "fits": export_report["fits"], "all_converged": export_report["all_converged"],
                  "score_rows": export_report["outputs"]["scores.csv"]["rows"],
                  "test_images_scored": export_report["test_images_scored"],
                  "ffhq_prereg_scored": export_report["ffhq_prereg_scored"],
                  "cells": merged["rows"], "replicates": stats_report["replicates"],
                  "operating_valid": op_report["validation"]["valid"], "figure_label": render_report["label"],
                  "estimated_bootstrap_seconds": estimate}
    except BaseException:
        detail = traceback.format_exc()
        (out_dir / "traceback.txt").write_text(detail, encoding="utf-8")
        traceback.print_exc()
        result = {"stage": "failed", "error": detail.splitlines()[-1]}
    result.update(seconds=time.perf_counter() - start, cpu_count=os.cpu_count())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run_job(parameters=json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}")))
