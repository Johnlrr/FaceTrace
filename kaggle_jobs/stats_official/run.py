"""Analyze the pinned official score output on CPU; never fit or score a detector."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import sys
import time
import traceback
from pathlib import Path

SCORE_SHA = "019645d7f2fadb9f5f531324a7c9a18806794126bdaecd7ba7ae4a9a6243539e"
SOURCE_MANIFEST_SHA = "bda694265bc41a79bdff678f2e3e3e818216d99b0f8e3626f55e7eedaef10a6e"
LOCK_COMMIT = "ddbcd7cb4980b40179de7ab9ce7752d56f04b481"
LOCK_RECORD_COMMIT = "224ae6fcca79dc4bd60663562db4b573dfc2d12d"
CODE_COMMIT = "08a658917084e10982810fd49de8e9d26644dbd5"
LOCKED_CODE = {
    "src/swaptest/stats.py": "7eb5663fad3626081c0e34777a4c9bf04edd2fea35b3f1361e9b0fc37a610018",
    "scripts/stats_swap.py": "e4679ca1959659ac2bbfa80ed901e924167504122808388478cc60dc554dfa5e",
    "src/swaptest/operating.py": "1d207a6710fda9b362a52d24a372a9d9aa3a80e7c8046c8537a25f5541ccb0e6",
    "scripts/operating_eval.py": "12734dce9f84697c5c4ae299c16ab17aa4b3cd6d44baf99163a9131701ad8f49",
    "scripts/operating_merge.py": "08f84d27eee94b5d525bc8b76e506c891a07c74f9afeb3915625f5a2a36142ef",
    "src/swaptest/scores.py": "981a858d2f9027f35a6ff066ead58b45f70a5ed6bd53cc00a39fc909d7b748f6",
    "src/swaptest/variants.py": "b5ba45087ec99f2ff279ab0f946c2736e0fb7fa69ac6eff8c0ad7d680ecf778e",
}
APPROVED_CODE = {
    "src/swaptest/protocol.py": "f404a63be44ae7748a6869512bcfd3a76c1fbf99667aa32303d43810a7d88e0a",
    "scripts/stats_render.py": "9b7a4a19aeb3c23f4c8560afa909d16df5fde41a58f73aad0d58c47cb4c40f83",
    "scripts/model_score.py": "25cb4d95e5b56b54b9dfd93e8502e5f15b2d1c91d87fa81c7ed97de6f9fa76e9",
    "src/swaptest/heads.py": "38aaf08ab79d07ae6dddadec3b6cf834ef3f1047d1fc9ef26871f64461637fa0",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# PREREGISTRATION.md: only the locked part (sections 1-11) is pinned. Section 12, "Thay đổi sau khi khóa", is the
# change log that the preregistration itself says to append to after the lock; the pinned prefix equals the one of
# commit 7024fdc, whose whole-file hash (dfc395a9...) was pinned when the official statistics ran.
LOCKED_PREFIX = {"PREREGISTRATION.md": ("\n## 12.", "aaacdc705506ca6dc53c500cc03424ad51aab1ba3ca9c74c957be72debb8864d")}


def verify_frozen_code(repo: Path) -> None:
    for name, expected in {**LOCKED_CODE, **APPROVED_CODE}.items():
        digest = hashlib.sha256((repo / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != expected:
            raise ValueError(f"frozen analysis SHA-256 mismatch: {name}")
    for name, (marker, expected) in LOCKED_PREFIX.items():
        text = (repo / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        if marker not in text:
            raise ValueError(f"frozen analysis section marker missing: {name}")
        if hashlib.sha256(text[: text.index(marker)].encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"frozen analysis SHA-256 mismatch: {name}")


def validate_source(directory: Path, report: dict, *, expected_score_sha: str = SCORE_SHA) -> None:
    if report.get("mode") != "official" or report.get("stage") != "done":
        raise ValueError("input must be a completed official scoring run")
    if report.get("fits") != 24 or report.get("all_converged") is not True:
        raise ValueError("official input requires all 24 fits converged")
    check = report.get("score_check", {})
    if check.get("rows") != 1241568:
        raise ValueError("official score rows differ from the registered complete score plan")
    if any(check.get(name) != 0 for name in ("duplicates", "missing", "extra", "non_finite")):
        raise ValueError("official source score completeness check failed")
    hashes = report.get("output_sha256", {})
    if hashes.get("scores.csv") != expected_score_sha:
        raise ValueError("source score hash differs from the pinned official run")
    for name in ("scores.csv", "fits.csv"):
        if sha256(directory / name) != hashes.get(name):
            raise ValueError(f"source artifact SHA-256 mismatch: {name}")


def one(paths, description: str) -> Path:
    matches = list(paths)
    if len(matches) != 1:
        raise ValueError(f"expected one {description}, found {len(matches)}")
    return matches[0]


def run_job(*, input_root: Path = Path("/kaggle/input"), out_dir: Path = Path("/kaggle/working")) -> dict:
    started = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    owned = ("stats", "operating", "figures", "swap_cells.csv", "merge_report.json",
             "input_provenance.json", "result.json", "traceback.txt", ".official-analysis.lock")
    if any((out_dir / name).exists() for name in owned):
        raise SystemExit("official output already exists; preserve it and use a new directory")
    try:
        with (out_dir / ".official-analysis.lock").open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        raise SystemExit("official output already reserved; preserve existing evidence") from None
    stage = "preflight"
    try:
        repo = one(input_root.rglob("scripts/stats_swap.py"), "code input").parents[1]
        scores = one(input_root.rglob("scores.csv"), "official scores.csv")
        source_manifest = scores.parent / "result.json"
        if sha256(source_manifest) != SOURCE_MANIFEST_SHA:
            raise ValueError("source result.json differs from the pinned official manifest")
        source = json.loads(source_manifest.read_text(encoding="utf-8"))
        validate_source(scores.parent, source)
        verify_frozen_code(repo)
        snapshot = json.loads((repo / "code_snapshot.json").read_text(encoding="utf-8"))
        if snapshot.get("commit") != CODE_COMMIT:
            raise ValueError("code dataset differs from the approved snapshot commit")
        sys.path.insert(0, str(repo))
        import pandas as pd
        from scripts.stats_swap import run as stats
        from scripts.operating_eval import run as operating
        from scripts.operating_merge import run as merge
        from scripts.stats_render import run as render
        from src.swaptest.protocol import step_two_locked

        prereg = repo / "PREREGISTRATION.md"
        if not step_two_locked(prereg):
            raise ValueError("official analysis requires the recorded step-two lock")
        # Time I/O on 2% before the full analysis. This probe computes no metrics.
        then = time.perf_counter()
        probe = pd.read_csv(scores, nrows=24832)
        probe_seconds = time.perf_counter() - then
        estimated_read = probe_seconds * source["score_check"]["rows"] / len(probe)
        del probe
        provenance = {"source_kernel": "dinhbaobao/facetrace-score", "source_manifest_sha256": SOURCE_MANIFEST_SHA,
                      "scores_sha256": SCORE_SHA, "source_report": source, "lock_commit": LOCK_COMMIT,
                      "lock_record_commit": LOCK_RECORD_COMMIT, "code_snapshot_commit": CODE_COMMIT,
                      "locked_code_sha256": LOCKED_CODE, "approved_code_sha256": APPROVED_CODE,
                      "prereg_sha256": sha256(prereg),
                      "io_probe_rows": 24832, "io_probe_seconds": probe_seconds,
                      "estimated_full_csv_read_seconds": estimated_read,
                      "prior_cpu_estimate_seconds": {"statistics": 35, "sensitivity": 25, "operating": 120},
                      "prior_estimate_source": "PREREGISTRATION.md section 9",
                      "wrapper_provenance": "submitted source hash recorded by tools.kaggle harness"}
        (out_dir / "input_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        print(json.dumps({"stage": "statistics", "replicates": 2000, "seed": 2026,
                          "estimated_csv_read_seconds": estimated_read, "prior_cpu_estimate_seconds": 180}), flush=True)
        stage = "statistics"
        stats_report = stats(mode="official", scores_path=scores, manifests_dir=repo / "manifests",
                             out_dir=out_dir / "stats", replicates=2000, seed=2026, prereg_path=prereg)
        stage = "operating"
        print(json.dumps({"stage": stage, "eta_seconds": 120}), flush=True)
        op_report = operating(mode="official", scores_path=scores, manifests_dir=repo / "manifests",
                              out_dir=out_dir / "operating", prereg_path=prereg)
        stage = "merge"
        merged = merge(stats_path=out_dir / "stats/stats_cells.csv",
                       operating_path=out_dir / "operating/operating_cells.csv",
                       out_path=out_dir / "swap_cells.csv", report_path=out_dir / "merge_report.json")
        stage = "render"
        print(json.dumps({"stage": stage}), flush=True)
        figures = render(stats_dir=out_dir / "stats", operating_dir=out_dir / "operating",
                         out_dir=out_dir / "figures", prereg_path=prereg)
        result = {"stage": "done", "mode": "official", "scores_sha256": SCORE_SHA,
                  "score_rows": source["score_check"]["rows"], "replicates": stats_report["replicates"],
                  "seed": stats_report["seed"], "cells": merged["rows"],
                  "sensitivity_cells": stats_report["outputs"]["stats_cells_sensitivity.csv"]["rows"],
                  "operating_valid": op_report["validation"]["valid"], "table2_rows": figures["table2_rows"],
                  "detector_fits": 0, "detector_scoring_calls": 0,
                  "lock_commit": LOCK_COMMIT, "versions": {name: importlib.metadata.version(name)
                      for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")}}
    except BaseException:
        detail = traceback.format_exc()
        (out_dir / "traceback.txt").write_text(detail, encoding="utf-8")
        traceback.print_exc()
        result = {"stage": "failed", "failed_stage": stage, "error": detail.splitlines()[-1]}
    result.update(seconds=time.perf_counter() - started, cpu_count=os.cpu_count())
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    run_job()
