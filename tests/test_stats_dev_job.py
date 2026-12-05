"""The offline wrapper must distinguish the two extraction bundles and retain failures."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def job():
    path = ROOT / "kaggle_jobs/stats_dev/run.py"
    assert path.is_file(), "development Kaggle wrapper is missing"
    spec = importlib.util.spec_from_file_location("stats_dev_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_discovery_uses_all_recorded_hashes_and_rejects_ambiguity(tmp_path):
    module = job()
    main = tmp_path / "main"
    trial = tmp_path / "trial"
    main.mkdir()
    trial.mkdir()
    (main / "result.json").write_text(json.dumps({"files": {"cls.npy": "aaa", "fourier.npy": "bbb", "index.csv.gz": "ccc"}}))
    (trial / "result.json").write_text(json.dumps({"files": {"cls.npy": "aaa", "fourier.npy": "xxx", "index.csv.gz": "yyy"}}))
    wanted = {"cls.npy": "aaa", "fourier.npy": "xxx", "index.csv.gz": "yyy"}
    assert module.find_bundle(tmp_path, wanted) == trial
    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    (duplicate / "result.json").write_bytes((trial / "result.json").read_bytes())
    with pytest.raises(ValueError, match="exactly one"):
        module.find_bundle(tmp_path, wanted)


def test_wrapper_retains_traceback_and_machine_readable_failure(tmp_path):
    result = job().run_job(input_root=tmp_path / "no_inputs", out_dir=tmp_path / "out")
    assert result["stage"] == "failed"
    assert (tmp_path / "out/traceback.txt").is_file()
    saved = json.loads((tmp_path / "out/result.json").read_text(encoding="utf-8"))
    assert saved["stage"] == "failed"


@pytest.mark.parametrize("reserved", ["result.json", "scores", "calibration", "stats", "operating",
                                      "figures", "swap_cells.csv", "merge_report.json", "traceback.txt"])
def test_rerun_refuses_owned_paths_without_overwriting_evidence(tmp_path, reserved):
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / reserved
    sentinel.write_text("previous evidence", encoding="utf-8")
    with pytest.raises(SystemExit, match="exist|preserv|empty"):
        job().run_job(input_root=tmp_path / "missing_inputs", out_dir=out)
    assert sentinel.read_text(encoding="utf-8") == "previous evidence"
    assert {p.name for p in out.iterdir()} == {reserved}
