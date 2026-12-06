"""Offline Kaggle CPU wrapper for scripts/local_score.py (exploratory Local head).

Reads `local.npy` and `index.csv.gz` from kernel source `dinhbaobao/facetrace-extract-local`
and code, manifests, `PREREGISTRATION.md`, and `results/local/pooling_selection.csv` from
private dataset `nguyentrann0703/facetrace-local-code`. Any archive unpacking or temporary
staging happens strictly under `/kaggle/temp`, never `/kaggle/working`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import platform
import shutil
import sys
import tarfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

OUT = Path("/kaggle/working")
TEMP_DIR = Path("/kaggle/temp")
INPUT_DIR = Path("/kaggle/input")

OFFICIAL_EXPECTED_ROWS = 310_392
PINNED_LOCAL_SHA256 = "ac2de92f9b7506e29d6f748f121a5039d6ca7f6426036a2125e190b086ed8180"
PINNED_INDEX_SHA256 = "ca807dff0d9dfc6767866e128830786618427b26e39b83f8b013d9f02cce7fbb"

REQUIRED_REPO_DIRS = ("src", "scripts", "manifests")
REQUIRED_REPO_FILES = (
    "scripts/local_score.py",
    "PREREGISTRATION.md",
    "results/local/pooling_selection.csv",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_library_versions() -> dict[str, str]:
    """Collect runtime library versions matching scripts/model_score.py."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for key, module_name in (
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
    ):
        try:
            mod = __import__(module_name)
            versions[key] = str(getattr(mod, "__version__", "unknown"))
        except Exception:  # noqa: BLE001
            versions[key] = "unavailable"
    return versions


def _depth_glob(root: Path, pattern: str, max_depth: int = 6) -> list[Path]:
    """Depth-limited search under `root` to avoid walking large nested trees."""
    root_str = str(root.resolve())
    hits = sorted(
        {
            Path(match).resolve()
            for depth in range(max_depth)
            for match in glob.glob(os.path.join(root_str, *("*" for _ in range(depth)), pattern))
        }
    )
    return hits


def locate_features_dir(input_root: Path) -> Path:
    """Deterministically locate the unique directory containing both `local.npy` and `index.csv.gz`."""
    candidates = [
        path.parent
        for path in _depth_glob(input_root, "local.npy")
        if path.is_file() and (path.parent / "index.csv.gz").is_file()
    ]
    unique = sorted(set(candidates))
    if len(unique) != 1:
        raise FileNotFoundError(
            f"expected exactly one feature directory with local.npy and index.csv.gz under "
            f"{input_root}, found {len(unique)}: {[str(p) for p in unique[:10]]}"
        )
    return unique[0]


def _validate_repo_root(repo: Path) -> Path:
    missing: list[str] = []
    for rel_dir in REQUIRED_REPO_DIRS:
        if not (repo / rel_dir).is_dir():
            missing.append(f"{rel_dir}/")
    for rel_file in REQUIRED_REPO_FILES:
        if not (repo / rel_file).is_file():
            missing.append(rel_file)
    if missing:
        raise FileNotFoundError(
            f"repo root {repo} is missing required paths: {', '.join(missing)}"
        )
    return repo


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with zipfile.ZipFile(archive, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if target != dest_resolved and not target.is_relative_to(dest_resolved):
                raise ValueError(f"unsafe path in zip archive {archive.name}: {member.filename}")
        zf.extractall(dest_resolved)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if target != dest_resolved and not target.is_relative_to(dest_resolved):
                raise ValueError(f"unsafe path in tar archive {archive.name}: {member.name}")
        if sys.version_info >= (3, 12):
            tf.extractall(dest_resolved, filter="data")
        else:
            tf.extractall(dest_resolved)


def _archive_contains_local_score(archive: Path) -> bool:
    name = archive.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive, "r") as zf:
                return any(
                    entry.replace("\\", "/").endswith("scripts/local_score.py")
                    for entry in zf.namelist()
                )
        if name.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(archive, "r:*") as tf:
                return any(
                    entry.name.replace("\\", "/").endswith("scripts/local_score.py")
                    for entry in tf.getmembers()
                )
    except (zipfile.BadZipFile, tarfile.TarError, OSError):
        return False
    return False


def stage_or_locate_repo(input_root: Path, temp_root: Path) -> Path:
    """Locate the repo root under `input_root`, unpacking any code archive into `temp_root`."""
    temp_root.mkdir(parents=True, exist_ok=True)

    direct_hits = sorted(
        {
            path.parents[1]
            for path in _depth_glob(input_root, "scripts/local_score.py")
            if path.is_file()
        }
    )
    if len(direct_hits) > 1:
        raise ValueError(
            f"ambiguous code inputs containing scripts/local_score.py under {input_root}: "
            f"{[str(p) for p in direct_hits[:10]]}"
        )
    if len(direct_hits) == 1:
        return _validate_repo_root(direct_hits[0])

    archive_candidates: list[Path] = []
    for ext in ("*.zip", "*.tar.gz", "*.tgz", "*.tar"):
        for candidate in _depth_glob(input_root, ext, max_depth=4):
            if candidate.is_file() and _archive_contains_local_score(candidate):
                archive_candidates.append(candidate)
    archive_candidates = sorted(set(archive_candidates))

    if len(archive_candidates) != 1:
        raise FileNotFoundError(
            f"expected exactly one unpacked repo or code archive with scripts/local_score.py "
            f"under {input_root}, found {len(archive_candidates)}: "
            f"{[str(p) for p in archive_candidates[:10]]}"
        )

    stage_dir = temp_root / "repo"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    archive = archive_candidates[0]
    if archive.name.lower().endswith(".zip"):
        _safe_extract_zip(archive, stage_dir)
    else:
        _safe_extract_tar(archive, stage_dir)

    staged_hits = sorted(
        {
            path.parents[1]
            for path in _depth_glob(stage_dir, "scripts/local_score.py", max_depth=3)
            if path.is_file()
        }
    )
    if len(staged_hits) != 1:
        raise ValueError(
            f"expected exactly one repo root after unpacking {archive.name} into {stage_dir}, "
            f"found {len(staged_hits)}"
        )
    return _validate_repo_root(staged_hits[0])


def _count_csv_data_rows(path: Path) -> int:
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline()
        if not header:
            return 0
        return sum(1 for line in handle if line.strip())


def run_job(
    *,
    input_root: Path = INPUT_DIR,
    out_dir: Path = OUT,
    temp_root: Path = TEMP_DIR,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute official or dev Local head scoring and write machine-readable evidence."""
    start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_root.mkdir(parents=True, exist_ok=True)
    params = dict(parameters) if parameters is not None else {}

    try:
        mode = str(params.get("mode", "official"))
        pooling = str(params.get("pooling", "topk32"))
        expected_dim = int(params.get("expected_dim", 768))
        expected_local_sha256 = (
            params["expected_local_sha256"]
            if "expected_local_sha256" in params
            else PINNED_LOCAL_SHA256
        )
        expected_index_sha256 = (
            params["expected_index_sha256"]
            if "expected_index_sha256" in params
            else PINNED_INDEX_SHA256
        )

        features_dir = locate_features_dir(input_root)
        repo = stage_or_locate_repo(input_root, temp_root)

        repo_str = str(repo)
        if not sys.path or sys.path[0] != repo_str:
            sys.path.insert(0, repo_str)

        from scripts.local_score import run as local_score_run

        out_csv = out_dir / "scores_local.csv"
        out_report = out_dir / "local_score_report.json"
        manifests_dir = repo / "manifests"
        prereg_path = repo / "PREREGISTRATION.md"
        selection_csv = repo / "results/local/pooling_selection.csv"

        print(
            f"[local_score] mode={mode} pooling={pooling} repo={repo} "
            f"features_dir={features_dir} temp_root={temp_root}",
            flush=True,
        )

        report = local_score_run(
            mode=mode,
            pooling=pooling,
            features_dir=features_dir,
            manifests_dir=manifests_dir,
            prereg=prereg_path,
            out_csv=out_csv,
            out_report=out_report,
            expected_local_sha256=expected_local_sha256,
            expected_index_sha256=expected_index_sha256,
            expected_dim=expected_dim,
            selection_csv=selection_csv,
        )

        if not out_csv.is_file():
            raise FileNotFoundError(f"expected output CSV was not written: {out_csv}")
        if not out_report.is_file():
            raise FileNotFoundError(f"expected output report was not written: {out_report}")

        score_check = dict(report["score_check"])
        n_rows = int(score_check["rows"])
        csv_rows = _count_csv_data_rows(out_csv)
        if csv_rows != n_rows:
            raise ValueError(
                f"row count mismatch between local_score_report ({n_rows}) and {out_csv.name} ({csv_rows})"
            )
        if mode == "official" and n_rows != OFFICIAL_EXPECTED_ROWS:
            raise ValueError(
                f"official Local scoring expected {OFFICIAL_EXPECTED_ROWS} rows, got {n_rows}"
            )
        if any(
            int(score_check.get(field, -1)) != 0
            for field in ("missing", "duplicates", "extra", "non_finite")
        ):
            raise ValueError(f"score_check failed: {score_check}")

        all_converged = bool(report["all_converged"])
        if not all_converged:
            raise RuntimeError("one or more Local head logistic regression folds did not converge")

        scores_sha256 = sha256_file(out_csv)
        report_sha256 = sha256_file(out_report)
        if not scores_sha256:
            raise ValueError("computed empty SHA-256 for scores_local.csv")
        reported_output_sha = (report.get("output_sha256") or {}).get(out_csv.name)
        if reported_output_sha and str(reported_output_sha) != scores_sha256:
            raise ValueError(
                f"scores_local.csv SHA-256 mismatch: computed {scores_sha256}, "
                f"report recorded {reported_output_sha}"
            )

        input_sha = report.get("input_sha256") or {}
        local_sha256 = str(input_sha.get("local.npy", ""))
        index_sha256 = str(input_sha.get("index.csv.gz", ""))

        result: dict[str, Any] = {
            "status": "ok",
            "mode": str(report.get("mode", mode)),
            "head": str(report.get("head", "local_head")),
            "pooling": str(report.get("pooling", pooling)),
            "expected_dim": int(report.get("expected_dim", expected_dim)),
            "n_rows": n_rows,
            "all_converged": all_converged,
            "max_n_iter": int(report.get("max_n_iter", 0)),
            "folds_fit": list(report.get("folds_fit", [])),
            "fit_seconds": float(report.get("fit_seconds", 0.0)),
            "score_seconds": float(report.get("score_seconds", 0.0)),
            "score_check": score_check,
            "local_sha256": local_sha256,
            "index_sha256": index_sha256,
            "scores_sha256": scores_sha256,
            "report_sha256": report_sha256,
            "library_versions": collect_library_versions(),
            "elapsed_sec": round(time.time() - start, 2),
            "cpu_count": os.cpu_count(),
        }
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return result
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        (out_dir / "traceback.txt").write_text(tb, encoding="utf-8")
        traceback.print_exc()
        error_lines = [line for line in tb.splitlines() if line.strip()]
        error_result = {
            "status": "error",
            "error": error_lines[-1] if error_lines else "unknown error",
            "library_versions": collect_library_versions(),
            "elapsed_sec": round(time.time() - start, 2),
            "cpu_count": os.cpu_count(),
        }
        (out_dir / "result.json").write_text(
            json.dumps(error_result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(error_result, indent=2, ensure_ascii=False), flush=True)
        return error_result


def main(
    *,
    input_root: Path | None = None,
    out_dir: Path | None = None,
    temp_root: Path | None = None,
) -> dict[str, Any]:
    raw_params = os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}")
    return run_job(
        input_root=INPUT_DIR if input_root is None else input_root,
        out_dir=OUT if out_dir is None else out_dir,
        temp_root=TEMP_DIR if temp_root is None else temp_root,
        parameters=json.loads(raw_params),
    )


if __name__ == "__main__":
    main()
