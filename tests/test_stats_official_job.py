"""Refuse changed official input or changed frozen code before statistical analysis."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def job():
    path = ROOT / "kaggle_jobs/stats_official/run.py"
    assert path.is_file(), "official saved-score wrapper is missing"
    spec = importlib.util.spec_from_file_location("stats_official_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_existing_job_evidence_is_preserved(tmp_path):
    module = job()
    (tmp_path / "result.json").write_text("old evidence", encoding="utf-8")
    with pytest.raises(SystemExit, match="preserve|exist"):
        module.run_job(input_root=tmp_path / "no_inputs", out_dir=tmp_path)
    assert (tmp_path / "result.json").read_text(encoding="utf-8") == "old evidence"
    assert not (tmp_path / "traceback.txt").exists()


def test_missing_inputs_retain_diagnostics(tmp_path):
    report = job().run_job(input_root=tmp_path / "no_inputs", out_dir=tmp_path / "out")
    assert report["stage"] == "failed"
    assert (tmp_path / "out/traceback.txt").is_file()


@pytest.mark.parametrize("change", ["mode", "convergence", "rows", "duplicates", "missing", "extra", "non_finite", "fits_digest", "score_digest"])
def test_input_validation_rejects_changed_report_or_artifacts(tmp_path, change):
    module = job()
    scores, fits = tmp_path / "scores.csv", tmp_path / "fits.csv"
    scores.write_bytes(b"dummy score bytes")
    fits.write_bytes(b"dummy fit bytes")
    digests = {"scores.csv": hashlib.sha256(scores.read_bytes()).hexdigest(),
               "fits.csv": hashlib.sha256(fits.read_bytes()).hexdigest()}
    report = {"stage": "done", "mode": "official", "fits": 24, "all_converged": True,
              "score_check": {"rows": 1241568, "duplicates": 0, "missing": 0, "extra": 0, "non_finite": 0},
              "output_sha256": digests.copy()}
    if change == "mode":
        report["mode"] = "dev"
    elif change == "convergence":
        report["all_converged"] = False
    elif change == "rows":
        report["score_check"]["rows"] = 1
    elif change in ("duplicates", "missing", "extra", "non_finite"):
        report["score_check"][change] = 1
    else:
        report["output_sha256"]["fits.csv" if change == "fits_digest" else "scores.csv"] = "0" * 64
    with pytest.raises(ValueError, match="official|converg|rows|score|digest|hash|SHA"):
        module.validate_source(tmp_path, report, expected_score_sha=digests["scores.csv"])


def test_registered_analysis_code_accepts_crlf_and_rejects_tampering(tmp_path):
    module = job()
    module.verify_frozen_code(ROOT)  # Real current checkout includes Windows CRLF.
    for name in {**module.LOCKED_CODE, **module.APPROVED_CODE}:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    changed = tmp_path / "src/swaptest/stats.py"
    changed.write_bytes(changed.read_bytes() + b"\n# changed after lock\n")
    with pytest.raises(ValueError, match="frozen|lock|SHA"):
        module.verify_frozen_code(tmp_path)


@pytest.mark.parametrize("name", ["src/swaptest/protocol.py", "scripts/stats_render.py", "PREREGISTRATION.md"])
def test_post_lock_presentation_and_lock_record_are_also_pinned(tmp_path, name):
    module = job()
    names = set(module.LOCKED_CODE) | set(module.APPROVED_CODE) | set(module.LOCKED_PREFIX)
    for item in names:
        path = tmp_path / item
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / item).read_bytes())
    module.verify_frozen_code(tmp_path)
    changed = tmp_path / name
    # an edit inside the locked part (the start of the file) must be caught
    changed.write_bytes(b"# changed\n" + changed.read_bytes())
    with pytest.raises(ValueError, match="frozen|approved|SHA"):
        module.verify_frozen_code(tmp_path)


def test_preregistration_change_log_may_grow(tmp_path):
    """Section 12 of PREREGISTRATION.md is the post-lock change log: appending to it keeps the lock valid."""
    module = job()
    for item in set(module.LOCKED_CODE) | set(module.APPROVED_CODE) | set(module.LOCKED_PREFIX):
        path = tmp_path / item
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / item).read_bytes())
    prereg = tmp_path / "PREREGISTRATION.md"
    prereg.write_bytes(prereg.read_bytes() + b"| 09/12/2026 | new row | reason |\n")
    module.verify_frozen_code(tmp_path)


def test_kaggle_main_without_file_global_reaches_statistics(tmp_path, monkeypatch):
    """Input integrity is tested above; isolate notebook execution after validation."""
    from scripts import stats_swap

    module = job()
    module.__dict__.pop("__file__")
    code = tmp_path / "input/code"
    names = set(module.LOCKED_CODE) | {"src/swaptest/protocol.py", "scripts/stats_render.py",
                                      "PREREGISTRATION.md", "scripts/model_score.py", "src/swaptest/heads.py"}
    for name in names:
        path = code / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    (code / "code_snapshot.json").write_text(json.dumps({"commit": "08a658917084e10982810fd49de8e9d26644dbd5"}))
    source = tmp_path / "input/scores"
    source.mkdir()
    (source / "scores.csv").write_text("image_id,variant,head,fold,logit\nmock,orig,orig_head,1,0\n")
    (source / "result.json").write_text(json.dumps({"score_check": {"rows": 1241568}}))
    monkeypatch.setattr(module, "SOURCE_MANIFEST_SHA", module.sha256(source / "result.json"))
    monkeypatch.setattr(module, "validate_source", lambda *args, **kwargs: None)
    def stop_before_metrics(**kwargs):
        raise RuntimeError("reached statistics with notebook execution")
    monkeypatch.setattr(stats_swap, "run", stop_before_metrics)
    report = module.run_job(input_root=tmp_path / "input", out_dir=tmp_path / "out")
    assert report["failed_stage"] == "statistics"
    assert "reached statistics" in report["error"]
    assert (tmp_path / "out/input_provenance.json").is_file()
