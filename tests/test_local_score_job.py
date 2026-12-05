"""Synthetic unit tests for kaggle_jobs/local_score/{kernel.yaml, run.py}."""

from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

import scripts.local_score as local_score_mod
from tools.kaggle.config import load_kernel_config
from tools.kaggle.validation import validate_outputs
from tools.kaggle.workflow import stage_kernel, validate_title_slug

REPO_ROOT = Path(__file__).resolve().parents[1]
JOB_DIR = REPO_ROOT / "kaggle_jobs" / "local_score"
KERNEL_YAML = JOB_DIR / "kernel.yaml"
RUN_PY = JOB_DIR / "run.py"

PINNED_LOCAL_SHA256 = "ac2de92f9b7506e29d6f748f121a5039d6ca7f6426036a2125e190b086ed8180"
PINNED_INDEX_SHA256 = "ca807dff0d9dfc6767866e128830786618427b26e39b83f8b013d9f02cce7fbb"
OFFICIAL_ROWS = 310_392


def _load_job_module():
    spec = importlib.util.spec_from_file_location("local_score_kaggle_job", RUN_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create_dummy_repo_tree(root: Path) -> Path:
    """Create a minimal synthetic repo tree with all required paths."""
    (root / "src" / "swaptest").mkdir(parents=True, exist_ok=True)
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "results" / "local").mkdir(parents=True, exist_ok=True)

    (root / "src" / "swaptest" / "__init__.py").write_text("", encoding="utf-8")
    (root / "scripts" / "local_score.py").write_text("# synthetic placeholder\n", encoding="utf-8")
    (root / "PREREGISTRATION.md").write_text("# Synthetic prereg\n", encoding="utf-8")
    (root / "results" / "local" / "pooling_selection.csv").write_text(
        "pooling,selected\ntopk32,True\n",
        encoding="utf-8",
    )
    return root


def _create_dummy_repo_zip(zip_path: Path, prefix: str = "") -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = {
        f"{prefix}src/swaptest/__init__.py": "",
        f"{prefix}scripts/local_score.py": "# synthetic placeholder\n",
        f"{prefix}manifests/.keep": "",
        f"{prefix}PREREGISTRATION.md": "# Synthetic prereg\n",
        f"{prefix}results/local/pooling_selection.csv": "pooling,selected\ntopk32,True\n",
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        for arcname, content in files.items():
            zf.writestr(arcname, content)
    return zip_path


def _create_dummy_features_dir(features_dir: Path) -> Path:
    features_dir.mkdir(parents=True, exist_ok=True)
    (features_dir / "local.npy").write_bytes(b"synthetic-local-bytes")
    (features_dir / "index.csv.gz").write_bytes(b"synthetic-index-bytes")
    return features_dir


def test_kernel_yaml_loads_and_enforces_protocol_invariants(tmp_path: Path) -> None:
    cfg = load_kernel_config(KERNEL_YAML)
    validate_title_slug(cfg)

    assert cfg.id == "nguyentrann0703/facetrace-local-score"
    assert cfg.title == "FaceTrace Local Score"
    assert cfg.code_file == "run.py"
    assert cfg.language == "python"
    assert cfg.kernel_type == "script"
    assert cfg.is_private is True
    assert cfg.enable_gpu is False
    assert cfg.enable_internet is False

    assert cfg.dataset_sources == ("nguyentrann0703/facetrace-local-code",)
    assert cfg.kernel_sources == ("dinhbaobao/facetrace-extract-local",)

    assert cfg.parameters == {
        "mode": "official",
        "pooling": "topk32",
        "expected_dim": 768,
        "expected_local_sha256": PINNED_LOCAL_SHA256,
        "expected_index_sha256": PINNED_INDEX_SHA256,
    }

    assert set(cfg.required_outputs) == {
        "scores_local.csv",
        "local_score_report.json",
        "result.json",
    }
    assert cfg.metrics_file == "result.json"

    checks_by_path = {(c["path"], c.get("op", "eq")): c["value"] for c in cfg.json_checks}
    assert checks_by_path[("status", "eq")] == "ok"
    assert checks_by_path[("mode", "eq")] == "official"
    assert checks_by_path[("pooling", "eq")] == "topk32"
    assert checks_by_path[("n_rows", "eq")] == OFFICIAL_ROWS
    assert checks_by_path[("all_converged", "eq")] is True
    assert checks_by_path[("score_check.missing", "eq")] == 0
    assert checks_by_path[("score_check.duplicates", "eq")] == 0
    assert checks_by_path[("score_check.extra", "eq")] == 0
    assert checks_by_path[("score_check.non_finite", "eq")] == 0
    assert checks_by_path[("local_sha256", "eq")] == PINNED_LOCAL_SHA256
    assert checks_by_path[("index_sha256", "eq")] == PINNED_INDEX_SHA256
    assert checks_by_path[("scores_sha256", "ne")] == ""

    build_dir = stage_kernel(JOB_DIR, tmp_path / "build", cfg)
    metadata = json.loads((build_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_private"] is True
    assert metadata["enable_gpu"] is False
    assert metadata["enable_internet"] is False
    assert metadata["id"] == "nguyentrann0703/facetrace-local-score"


def test_locate_features_dir_success_and_rejects_missing_or_ambiguous(tmp_path: Path) -> None:
    job = _load_job_module()

    with pytest.raises(FileNotFoundError, match="expected exactly one"):
        job.locate_features_dir(tmp_path)

    only_local = tmp_path / "incomplete"
    only_local.mkdir()
    (only_local / "local.npy").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="expected exactly one"):
        job.locate_features_dir(tmp_path)

    feat_a = _create_dummy_features_dir(tmp_path / "facetrace-extract-local")
    assert job.locate_features_dir(tmp_path) == feat_a.resolve()

    _create_dummy_features_dir(tmp_path / "duplicate-extract")
    with pytest.raises(FileNotFoundError, match="found 2"):
        job.locate_features_dir(tmp_path)


def test_stage_or_locate_repo_unpacked_and_zip_under_temp_only(tmp_path: Path) -> None:
    job = _load_job_module()

    # Unpacked repo missing a required file must fail.
    inp_incomplete = tmp_path / "inp_incomplete"
    repo_incomplete = _create_dummy_repo_tree(inp_incomplete / "code")
    (repo_incomplete / "results" / "local" / "pooling_selection.csv").unlink()
    with pytest.raises(FileNotFoundError, match="pooling_selection.csv"):
        job.stage_or_locate_repo(inp_incomplete, tmp_path / "temp_a")

    # Complete unpacked repo succeeds.
    inp_unpacked = tmp_path / "inp_unpacked"
    repo_ok = _create_dummy_repo_tree(inp_unpacked / "facetrace-local-code")
    located = job.stage_or_locate_repo(inp_unpacked, tmp_path / "temp_b")
    assert located == repo_ok.resolve()

    # Duplicate unpacked repos must be rejected.
    _create_dummy_repo_tree(inp_unpacked / "facetrace-local-code-dup")
    with pytest.raises(ValueError, match="ambiguous"):
        job.stage_or_locate_repo(inp_unpacked, tmp_path / "temp_b")

    # Zipped code bundle unpacks strictly under temp_root.
    inp_zip = tmp_path / "inp_zip"
    _create_dummy_repo_zip(inp_zip / "facetrace-local-code" / "bundle.zip", prefix="repo_root/")
    temp_zip = tmp_path / "temp_zip"
    staged = job.stage_or_locate_repo(inp_zip, temp_zip)
    assert staged.is_relative_to(temp_zip.resolve())
    assert (staged / "scripts" / "local_score.py").is_file()
    assert (staged / "results" / "local" / "pooling_selection.csv").is_file()


def test_safe_extract_zip_rejects_path_traversal(tmp_path: Path) -> None:
    job = _load_job_module()
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(ValueError, match="unsafe path"):
        job._safe_extract_zip(bad_zip, tmp_path / "dest")


def test_run_job_official_forwarding_outputs_and_validate_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    cfg = load_kernel_config(KERNEL_YAML)

    input_root = tmp_path / "input"
    temp_root = tmp_path / "temp"
    out_dir = tmp_path / "working"
    features_dir = _create_dummy_features_dir(input_root / "dinhbaobao-facetrace-extract-local")
    _create_dummy_repo_zip(input_root / "facetrace-local-code" / "code.zip")

    captured: dict = {}

    def fake_local_score_run(**kwargs):
        captured.update(kwargs)
        out_csv: Path = kwargs["out_csv"]
        out_report: Path = kwargs["out_report"]
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        header = "image_id,variant,head,fold,logit\n"
        body = "synth_img,orig,local_head,1,0.123\n" * OFFICIAL_ROWS
        out_csv.write_text(header + body, encoding="utf-8")
        csv_sha = job.sha256_file(out_csv)
        report = {
            "mode": kwargs["mode"],
            "head": "local_head",
            "pooling": kwargs["pooling"],
            "expected_dim": kwargs["expected_dim"],
            "folds_fit": [1, 2, 3, 4, 5, 6],
            "all_converged": True,
            "max_n_iter": 412,
            "fit_seconds": 12.5,
            "score_seconds": 4.2,
            "score_check": {
                "rows": OFFICIAL_ROWS,
                "duplicates": 0,
                "missing": 0,
                "extra": 0,
                "non_finite": 0,
            },
            "input_sha256": {
                "local.npy": kwargs["expected_local_sha256"],
                "index.csv.gz": kwargs["expected_index_sha256"],
            },
            "output_csv": str(out_csv),
            "output_sha256": {out_csv.name: csv_sha},
        }
        out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    monkeypatch.setattr(local_score_mod, "run", fake_local_score_run)

    result = job.run_job(
        input_root=input_root,
        out_dir=out_dir,
        temp_root=temp_root,
        parameters=cfg.parameters,
    )

    # Verify exact argument forwarding to scripts.local_score.run.
    expected_repo = (temp_root / "repo").resolve()
    assert captured["mode"] == "official"
    assert captured["pooling"] == "topk32"
    assert captured["features_dir"] == features_dir.resolve()
    assert captured["manifests_dir"] == expected_repo / "manifests"
    assert captured["prereg"] == expected_repo / "PREREGISTRATION.md"
    assert captured["selection_csv"] == expected_repo / "results/local/pooling_selection.csv"
    assert captured["out_csv"] == out_dir / "scores_local.csv"
    assert captured["out_report"] == out_dir / "local_score_report.json"
    assert captured["expected_local_sha256"] == PINNED_LOCAL_SHA256
    assert captured["expected_index_sha256"] == PINNED_INDEX_SHA256
    assert captured["expected_dim"] == 768

    # Verify /kaggle/working is never cluttered with unpacked code.
    assert {p.name for p in out_dir.iterdir()} == {
        "scores_local.csv",
        "local_score_report.json",
        "result.json",
    }
    assert (temp_root / "repo" / "scripts" / "local_score.py").is_file()

    # Verify result.json schema and computed SHA-256.
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["status"] == "ok"
    assert saved["n_rows"] == OFFICIAL_ROWS
    assert saved["all_converged"] is True
    assert saved["scores_sha256"] == job.sha256_file(out_dir / "scores_local.csv")
    assert len(saved["scores_sha256"]) == 64
    for pkg in ("python", "numpy", "pandas", "scipy", "scikit-learn"):
        assert pkg in saved["library_versions"]
        assert saved["library_versions"][pkg]

    # Verify tools.kaggle output validation passes all kernel.yaml checks.
    run_record_dir = tmp_path / "run_record"
    run_record_dir.mkdir()
    validated = validate_outputs(out_dir, cfg, run_record_dir)
    assert validated is not None
    assert validated["status"] == "ok"
    assert (run_record_dir / "metrics.json").is_file()


def test_run_job_rejects_wrong_official_row_count_and_writes_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    input_root = tmp_path / "input"
    temp_root = tmp_path / "temp"
    out_dir = tmp_path / "working"
    _create_dummy_features_dir(input_root / "features")
    _create_dummy_repo_tree(input_root / "code")

    def fake_short_run(**kwargs):
        out_csv: Path = kwargs["out_csv"]
        out_report: Path = kwargs["out_report"]
        out_csv.write_text(
            "image_id,variant,head,fold,logit\n" + "synth_img,orig,local_head,1,0.1\n" * 10,
            encoding="utf-8",
        )
        report = {
            "mode": "official",
            "head": "local_head",
            "pooling": "topk32",
            "expected_dim": 768,
            "all_converged": True,
            "score_check": {"rows": 10, "duplicates": 0, "missing": 0, "extra": 0, "non_finite": 0},
            "input_sha256": {"local.npy": PINNED_LOCAL_SHA256, "index.csv.gz": PINNED_INDEX_SHA256},
        }
        out_report.write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(local_score_mod, "run", fake_short_run)

    result = job.run_job(input_root=input_root, out_dir=out_dir, temp_root=temp_root)

    assert result["status"] == "error"
    assert "310392" in result["error"]
    assert (out_dir / "traceback.txt").is_file()
    assert "ValueError" in (out_dir / "traceback.txt").read_text(encoding="utf-8")
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["status"] == "error"
    assert "310392" in saved["error"]


@pytest.mark.parametrize("bad_field", ["extra", "non_finite"])
def test_run_job_rejects_score_check_extra_and_non_finite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_field: str,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    input_root = tmp_path / "input"
    temp_root = tmp_path / "temp"
    out_dir = tmp_path / "working"
    _create_dummy_features_dir(input_root / "features")
    _create_dummy_repo_tree(input_root / "code")

    def fake_bad_score_check_run(**kwargs):
        out_csv: Path = kwargs["out_csv"]
        out_report: Path = kwargs["out_report"]
        out_csv.write_text(
            "image_id,variant,head,fold,logit\n" + "synth_img,orig,local_head,1,0.1\n" * 5,
            encoding="utf-8",
        )
        score_check = {"rows": 5, "duplicates": 0, "missing": 0, "extra": 0, "non_finite": 0}
        score_check[bad_field] = 1
        report = {
            "mode": "dev",
            "head": "local_head",
            "pooling": "topk32",
            "expected_dim": 768,
            "all_converged": True,
            "score_check": score_check,
            "input_sha256": {"local.npy": PINNED_LOCAL_SHA256, "index.csv.gz": PINNED_INDEX_SHA256},
        }
        out_report.write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(local_score_mod, "run", fake_bad_score_check_run)

    result = job.run_job(
        input_root=input_root,
        out_dir=out_dir,
        temp_root=temp_root,
        parameters={"mode": "dev", "pooling": "topk32"},
    )

    assert result["status"] == "error"
    assert "score_check failed" in result["error"]
    assert (out_dir / "traceback.txt").is_file()
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["status"] == "error"


def test_run_job_rejects_non_converged_and_writes_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    input_root = tmp_path / "input"
    temp_root = tmp_path / "temp"
    out_dir = tmp_path / "working"
    _create_dummy_features_dir(input_root / "features")
    _create_dummy_repo_tree(input_root / "code")

    def fake_unconverged_run(**kwargs):
        out_csv: Path = kwargs["out_csv"]
        out_report: Path = kwargs["out_report"]
        out_csv.write_text(
            "image_id,variant,head,fold,logit\n" + "synth_img,orig,local_head,1,0.1\n" * 5,
            encoding="utf-8",
        )
        report = {
            "mode": "dev",
            "head": "local_head",
            "pooling": "topk32",
            "expected_dim": 768,
            "all_converged": False,
            "score_check": {"rows": 5, "duplicates": 0, "missing": 0, "extra": 0, "non_finite": 0},
            "input_sha256": {"local.npy": PINNED_LOCAL_SHA256, "index.csv.gz": PINNED_INDEX_SHA256},
        }
        out_report.write_text(json.dumps(report), encoding="utf-8")
        return report

    monkeypatch.setattr(local_score_mod, "run", fake_unconverged_run)

    result = job.run_job(
        input_root=input_root,
        out_dir=out_dir,
        temp_root=temp_root,
        parameters={"mode": "dev", "pooling": "topk32"},
    )

    assert result["status"] == "error"
    assert "did not converge" in result["error"]
    assert (out_dir / "traceback.txt").is_file()
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["status"] == "error"
    assert "did not converge" in saved["error"]


def test_run_job_missing_inputs_writes_traceback_and_returns_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    out_dir = tmp_path / "working"

    result = job.run_job(
        input_root=tmp_path / "missing_input",
        out_dir=out_dir,
        temp_root=tmp_path / "temp",
    )

    assert result["status"] == "error"
    tb_path = out_dir / "traceback.txt"
    res_path = out_dir / "result.json"
    assert tb_path.is_file()
    assert "FileNotFoundError" in tb_path.read_text(encoding="utf-8")
    saved = json.loads(res_path.read_text(encoding="utf-8"))
    assert saved == result
    assert saved["status"] == "error"
    assert "library_versions" in saved


def test_main_reads_research_harness_parameters_without_uncaught_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    seen: dict = {}

    def fake_run_job(*, parameters=None, **kwargs):
        seen["parameters"] = parameters
        return {"status": "ok", "mode": parameters["mode"], "pooling": parameters["pooling"]}

    monkeypatch.setattr(job, "run_job", fake_run_job)
    monkeypatch.setenv(
        "RESEARCH_HARNESS_PARAMETERS",
        json.dumps({"mode": "official", "pooling": "topk32", "expected_dim": 768}),
    )

    res = job.main()
    assert res["status"] == "ok"
    assert seen["parameters"] == {"mode": "official", "pooling": "topk32", "expected_dim": 768}


def test_script_main_entrypoint_handles_failure_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    job = _load_job_module()
    out_dir = tmp_path / "working"
    temp_dir = tmp_path / "temp"
    input_dir = tmp_path / "empty_input"

    monkeypatch.setenv(
        "RESEARCH_HARNESS_PARAMETERS",
        json.dumps({"mode": "official", "pooling": "topk32"}),
    )

    result = job.main(input_root=input_dir, out_dir=out_dir, temp_root=temp_dir)

    assert result["status"] == "error"
    assert (out_dir / "traceback.txt").is_file()
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert saved == result
    assert saved["status"] == "error"
