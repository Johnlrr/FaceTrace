"""CLI embargo and synthetic pipeline checks, using temporary invented IDs."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

fixture_spec = importlib.util.spec_from_file_location("stats_fixtures", Path(__file__).with_name("test_swaptest_stats.py"))
fixture_module = importlib.util.module_from_spec(fixture_spec)
fixture_spec.loader.exec_module(fixture_module)
design = fixture_module.design


def cli():
    path = Path("scripts/stats_swap.py")
    assert path.is_file(), "statistics CLI is not implemented"
    spec = importlib.util.spec_from_file_location("stats_swap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(tmp_path, local=False, dev=False):
    scores, main, folds, ffhq = design(local=local, dev=dev)
    manifests = tmp_path / "synthetic_manifests"
    manifests.mkdir()
    main.to_csv(manifests / "aiface_main.csv", index=False)
    folds.to_csv(manifests / "folds.csv", index=False)
    for name, table in ffhq.items():
        table.to_csv(manifests / f"ffhq_{name}.csv", index=False)
    pd.DataFrame({"image_id": ["mock/imdb_wiki/1/0", "mock/commercial_tools/1/0"]}).to_csv(
        manifests / "aiface_pilot_v1.csv", index=False)
    scores_path = tmp_path / "scores.csv"
    scores.to_csv(scores_path, index=False)
    return manifests, scores_path


def test_official_requires_freeze_before_reading_any_score_file(tmp_path):
    module = cli()
    prereg = tmp_path / "prereg.md"
    prereg.write_text("| Bước | Giờ khóa | Mã commit |\n| Hai | | |\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="step two"):
        module.run(mode="official", scores_path=tmp_path / "DOES_NOT_EXIST.csv",
                   manifests_dir=tmp_path, out_dir=tmp_path / "out", prereg_path=prereg)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("local, expected", [(False, 160), (True, 48)])
def test_synthetic_cli_writes_separate_tables_and_provenance(tmp_path, local, expected):
    module = cli()
    manifests, scores = inputs(tmp_path, local=local)
    report = module.run(mode="mock", scores_path=scores, manifests_dir=manifests,
                        out_dir=tmp_path / "out", head_set="local" if local else "main", replicates=8)
    cells = pd.read_csv(tmp_path / "out" / "stats_cells.csv")
    sensitivity = pd.read_csv(tmp_path / "out" / "stats_cells_sensitivity.csv")
    assert len(cells) == expected
    assert len(sensitivity) == expected * 3 // 4
    assert report["synthetic_only"] is True
    assert len(report["inputs"]["scores.csv"]["sha256"]) == 64
    assert report["head_set"] == ("local" if local else "main")
    stored = json.loads((tmp_path / "out" / "stats_report.json").read_text(encoding="utf-8"))
    assert stored["outputs"]["stats_cells.csv"]["rows"] == expected


def test_mock_mode_rejects_registered_manifests_before_reading_scores(tmp_path):
    module = cli()
    with pytest.raises(SystemExit, match="synthetic"):
        module.run(mode="mock", scores_path=tmp_path / "no_scores.csv",
                   manifests_dir=Path("manifests"), out_dir=tmp_path / "out", replicates=2)


def test_mock_mode_rejects_copied_real_ids_and_results_destination(tmp_path):
    module = cli()
    manifests, scores = inputs(tmp_path)
    table = pd.read_csv(manifests / "aiface_main.csv")
    table.loc[0, "image_id"] = pd.read_csv("manifests/aiface_main.csv", nrows=1).image_id.iloc[0]
    table.to_csv(manifests / "aiface_main.csv", index=False)
    with pytest.raises(SystemExit, match="synthetic"):
        module.run(mode="mock", scores_path=scores, manifests_dir=manifests,
                   out_dir=tmp_path / "out", replicates=2)


def test_dev_cli_does_not_produce_sensitivity_or_formal_decisions(tmp_path, monkeypatch):
    module = cli()
    manifests, scores = inputs(tmp_path, dev=True)
    # This test registers its invented population as the trusted dev population.
    monkeypatch.setattr(module, "MANIFEST_SHA256", {
        name: module.sha256(manifests / name) for name in module.MANIFEST_SHA256})
    report = module.run(mode="dev", scores_path=scores, manifests_dir=manifests,
                        out_dir=tmp_path / "out", replicates=8)
    assert report["outputs"]["stats_cells.csv"]["rows"] == 40
    assert not (tmp_path / "out" / "stats_cells_sensitivity.csv").exists()
    q = pd.read_csv(tmp_path / "out" / "swap_quantities.csv")
    assert set(q.decision) == {"development_only"}


def test_official_rejects_unregistered_bootstrap_settings_before_scores(tmp_path):
    module = cli()
    prereg = tmp_path / "prereg.md"
    prereg.write_text("## 11. Ghi nhận khóa\n| Bước | Giờ khóa | Mã commit |\n| Hai | noon | `abc1234` |\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="2000.*2026"):
        module.run(mode="official", scores_path=tmp_path / "no.csv", manifests_dir=tmp_path,
                   out_dir=tmp_path / "out", prereg_path=prereg, replicates=20)


def test_manifest_identity_allows_only_exact_registered_content_plus_crlf(tmp_path):
    import hashlib
    module = cli()
    canonical = b"image_id,label\nmock/example,0\n"
    expected = hashlib.sha256(canonical).hexdigest()
    path = tmp_path / "manifest.csv"
    path.write_bytes(canonical.replace(b"\n", b"\r\n"))
    record = module.manifest_record(path, expected)
    assert record["registered_sha256"] == expected
    assert record["sha256"] != expected  # retain the actual bytes in provenance
    path.write_bytes(canonical.replace(b",0", b",1"))
    with pytest.raises(SystemExit, match="SHA-256"):
        module.manifest_record(path, expected)


def test_dev_cli_rejects_changed_population_before_opening_scores(tmp_path):
    module = cli()
    manifests, _ = inputs(tmp_path, dev=True)
    with pytest.raises(SystemExit, match="SHA-256"):
        module.run(mode="dev", scores_path=tmp_path / "nonexistent.csv",
                   manifests_dir=manifests, out_dir=tmp_path / "out", replicates=2)


def test_dev_cannot_overwrite_a_previous_official_run(tmp_path):
    module = cli()
    out = tmp_path / "out"
    out.mkdir()
    report_path = out / "stats_report.json"
    original = json.dumps({"mode": "official", "head_set": "main"})
    report_path.write_text(original, encoding="utf-8")
    with pytest.raises(SystemExit, match="official"):
        module.run(mode="dev", scores_path=tmp_path / "absent.csv", manifests_dir=tmp_path,
                   out_dir=out, replicates=2)
    assert report_path.read_text(encoding="utf-8") == original
