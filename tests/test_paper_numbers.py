"""Presentation checks: source identity, CI levels, and refusal of ambiguous inputs."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from scripts.paper_bao_numbers import ROOT, generate


@pytest.fixture(scope="module")
def rendered():
    return generate(ROOT)


def test_reported_effects_use_the_correct_population_and_interval(rendered):
    evidence = json.loads(rendered["bao_provenance.json"])["macros"]
    expected = {
        "BaoOrigJpegGap": ("ffhq", "orig_head", "swap_gap", "0.321"),
        "BaoOrigSizeImdbGap": ("imdb_wiki", "orig_head", "swap_gap", "0.191"),
        "BaoLocalJpegGap": ("ffhq", "local_head", "swap_gap", "0.136"),
        "BaoReduction": ("ffhq", None, "sensitivity_reduction", "0.202"),
    }
    for name, (real_source, head, quantity, value) in expected.items():
        selector = evidence[name]["selector"]
        assert selector["real_source"] == real_source
        assert selector.get("head") == head
        assert selector["quantity"] == quantity
        assert evidence[name]["rendered"] == value
    assert evidence["BaoRetentionNinetyCI"]["columns"] == ["ci90_low", "ci90_high"]
    assert evidence["BaoRetentionCI"]["columns"] == ["ci95_low", "ci95_high"]
    assert evidence["BaoSensitivityOrigJpegGap"]["row"]["n_groups"] == "3"
    assert evidence["BaoOrigJpegGap"]["row"]["n_groups"] == "4"


def test_audit_table_reports_all_baselines_and_does_not_hide_bad_sources(rendered):
    report = json.loads(rendered["bao_provenance.json"])
    assert len(report["table"]["rows"]) == 5
    assert len(report["table"]["baselines"]) == 4
    assert "pilot" not in rendered["audit_rows.tex"]
    assert report["macros"]["BaoAuditMainAllMin"]["rendered"] == "0.500"
    assert report["macros"]["BaoAuditPerfectSources"]["rendered"] == "13"
    assert report["macros"]["BaoPilotOverlap"]["rendered"] == "4,451"


def test_fourier_sensitivity_decisions_are_not_treated_as_unchanged(rendered):
    evidence = json.loads(rendered["bao_provenance.json"])["macros"]
    assert evidence["BaoFourierSizeGap"]["rendered"] == "-0.009"
    assert evidence["BaoFourierSizeReal"]["rendered"] == "-0.079"
    assert evidence["BaoFourierSizeGap"]["row"]["decision"] == "small_net_difference"
    assert evidence["BaoFourierSizeReal"]["row"]["decision"] == "reverse"
    for suffix in ("Gap", "Real"):
        macro = evidence["BaoSensitivityFourierSize" + suffix]
        assert macro["row"]["decision"] == "inconclusive"
        assert macro["selector"] == {"fold_group": "0", "head": "fourier",
                                     "factor": "size", "real_source": "ffhq",
                                     "quantity": "swap_gap" if suffix == "Gap" else "real_side"}
    assert evidence["BaoFourierSizeGapNinetyCI"]["columns"] == ["ci90_low", "ci90_high"]


def test_committed_numbers_and_provenance_are_current(rendered):
    for name, content in rendered.items():
        assert (ROOT / "paper/numbers" / name).read_text(encoding="utf-8") == content


@pytest.mark.parametrize("change", ["duplicate", "missing", "decision", "nan", "interval"])
def test_refuses_ambiguous_or_invalid_claim_inputs(tmp_path, rendered, change):
    report = json.loads(rendered["bao_provenance.json"])
    modified = "results/swap/swap_quantities.csv"
    for relative in report["inputs_sha256"]:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if relative == modified:
            shutil.copyfile(ROOT / relative, target)
        else:
            target.symlink_to(ROOT / relative)
    path = tmp_path / modified
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    target = next(row for row in rows if row["head"] == "orig_head"
                  and row["factor"] == "jpeg" and row["real_source"] == "ffhq"
                  and row["quantity"] == "swap_gap" and row["fold_group"] == "0")
    if change == "duplicate":
        rows.append(target.copy())
    elif change == "missing":
        rows.remove(target)
    elif change == "decision":
        target["decision"] = "inconclusive"
    elif change == "nan":
        target["estimate"] = "nan"
    else:
        target["ci95_low"], target["ci95_high"] = "0.9", "0.1"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        generate(tmp_path)
