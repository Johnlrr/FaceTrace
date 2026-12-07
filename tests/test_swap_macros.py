"""Presentation-only macros must retain the exact saved population and CI level."""
import csv
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = ("stats_cells.csv", "swap_quantities.csv", "intervention_quantities.csv",
         "stats_cells_sensitivity.csv", "swap_quantities_sensitivity.csv",
         "intervention_quantities_sensitivity.csv", "stats_report.json")


def generator():
    path = ROOT / "scripts/swap_macros.py"
    assert path.is_file(), "Linh's number macro generator is missing"
    spec = importlib.util.spec_from_file_location("swap_macros", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def inputs(tmp_path):
    target = tmp_path / "results/swap"
    target.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(ROOT / "results/swap" / name, target / name)
    return tmp_path


def change_table(root, name, mutate):
    path = root / "results/swap" / name
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    mutate(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report_path = path.with_name("stats_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["outputs"][name] = {"rows": len(rows), "sha256": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    report_path.write_text(json.dumps(report), encoding="utf-8")


def test_macros_copy_saved_main_sensitivity_cells_and_paired_intervals(inputs):
    output = generator().generate(inputs)
    proof = json.loads(output["swap_provenance.json"])
    expected = {
        "swapOrigJpegFfhqSwapGap": "0.321",
        "swapOrigJpegFfhqSwapGapCI": "[0.309, 0.333]",
        "swapOrigJpegFfhqSwapGapNinetyCI": "[0.311, 0.332]",
        "swapOrigSizeImdbSwapGap": "0.191",
        "swapFourierSizeFfhqSwapGap": "-0.009",
        "swapSensitivityFourierSizeFfhqSwapGap": "0.057",
        "swapInterventionFfhqReduction": "0.202",
        "swapInterventionFfhqRetentionNinetyCI": "[-0.001, 0.003]",
        "swapOrigJpegFfhqGroupOneAurocBench": "0.765",
        "swapOrigJpegFfhqGroupOneAurocBenchCI": "[0.743, 0.787]",
        "swapOrigJpegFfhqGroupOneNRealBench": "1{,}000",
        "swapOrigJpegFfhqGroupOneNFakeBench": "809",
        "swapOrigJpegFfhqSwapGapPositiveGroups": "4",
    }
    for name, value in expected.items():
        assert proof["macros"][name]["rendered"] == value
        assert f"\\newcommand{{\\{name}}}{{{generator().tex_value(value)}}}" in output["swap.tex"]
    mean = proof["macros"]["swapOrigJpegFfhqSwapGapCI"]
    assert mean["columns"] == ["ci95_low", "ci95_high"]
    assert proof["rows"][mean["row"]]["selector"]["fold_group"] == "0"
    sensitive = proof["macros"]["swapSensitivityFourierSizeFfhqSwapGap"]
    assert proof["rows"][sensitive["row"]]["values"]["n_groups"] == "3"
    assert proof["rows"][sensitive["row"]]["values"]["decision"] == "inconclusive"
    assert "swapOrigJpegFfhqGroupOneAurocBenchNinetyCI" not in proof["macros"]
    assert all(re.fullmatch(r"swap[A-Za-z]+", name) for name in proof["macros"])
    assert len(proof["macros"]) == len(set(proof["macros"]))
    assert output == generator().generate(inputs)


def test_crlf_and_lf_inputs_produce_identical_assets(inputs):
    module = generator()
    expected = module.generate(inputs)
    for name in FILES:
        path = inputs / "results/swap" / name
        path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert module.generate(inputs) == expected


@pytest.mark.parametrize("value,want", [("0.1245", "0.124"), ("0.1255", "0.126"), ("-0.0004", "0.000")])
def test_decimal_rounding_and_negative_zero(value, want):
    assert generator().format_number(value) == want


@pytest.mark.parametrize("change", ["duplicate", "missing", "population", "groups", "nan", "interval", "nested_interval"])
def test_invalid_grid_or_values_are_refused_even_with_updated_digest(inputs, change, monkeypatch):
    def mutate(rows):
        row = rows[0]
        if change == "duplicate":
            rows[1] = row.copy()
        elif change == "missing":
            rows.pop()
        elif change == "population":
            row["real_source"] = "unknown"
        elif change == "groups":
            row["n_groups"] = "4"  # This is a single-group row.
        elif change == "nan":
            row["estimate"] = "NaN"
        elif change == "interval":
            row["ci95_low"], row["ci95_high"] = "0.9", "-0.9"
        else:
            row["ci90_low"], row["ci90_high"] = "-1", "1"
    change_table(inputs, "swap_quantities.csv", mutate)
    module = generator()
    report = inputs / "results/swap/stats_report.json"
    monkeypatch.setattr(module, "REPORT_SHA", hashlib.sha256(report.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    with pytest.raises(ValueError):
        module.generate(inputs)


def test_changed_csv_or_development_report_is_not_published(inputs):
    path = inputs / "results/swap/stats_cells.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA|hash|checksum"):
        generator().generate(inputs)
    shutil.copyfile(ROOT / "results/swap/stats_cells.csv", path)
    report_path = path.with_name("stats_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["mode"] = "dev"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="official"):
        generator().generate(inputs)


def test_existing_author_macro_collision_is_refused(inputs):
    path = inputs / "paper/numbers/bao.tex"
    path.parent.mkdir(parents=True)
    path.write_text(r"\newcommand{\swapOrigJpegFfhqSwapGap}{old}", encoding="utf-8")
    with pytest.raises(ValueError, match="collision|already|duplicate"):
        generator().generate(inputs)


def test_check_mode_detects_stale_outputs_without_writing(inputs):
    module = generator()
    out = inputs / "generated"
    command = [sys.executable, module.__file__, "--root", str(inputs), "--out-dir", str(out)]
    missing = subprocess.run([*command, "--check"], capture_output=True, text=True)
    assert missing.returncode == 1 and not out.exists()
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert subprocess.run([*command, "--check"], capture_output=True).returncode == 0
    target = out / "swap.tex"
    target.write_text("stale output", encoding="utf-8")
    assert subprocess.run([*command, "--check"], capture_output=True).returncode == 1
    assert target.read_text(encoding="utf-8") == "stale output"


@pytest.mark.parametrize("field,value", [("excluded_ids", 100), ("omitted_inpainting", True),
                                        ("cells", 159), ("interval_scope", "independent generators")])
def test_changed_analysis_scope_report_cannot_publish(inputs, field, value):
    path = inputs / "results/swap/stats_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report[field] = value
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="report|scope|canonical"):
        generator().generate(inputs)


@pytest.mark.parametrize("change", ["list", "inputs_null", "outputs_null", "scores_null", "record_null"])
def test_malformed_report_cli_returns_input_error_without_outputs(inputs, change):
    path = inputs / "results/swap/stats_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    if change == "list":
        report = []
    elif change == "inputs_null":
        report["inputs"] = None
    elif change == "outputs_null":
        report["outputs"] = None
    elif change == "scores_null":
        report["inputs"]["scores.csv"] = None
    else:
        report["outputs"]["stats_cells.csv"] = None
    path.write_text(json.dumps(report), encoding="utf-8")
    out = inputs / "generated"
    result = subprocess.run([sys.executable, generator().__file__, "--root", str(inputs),
                             "--out-dir", str(out)], capture_output=True, text=True)
    assert result.returncode == 2
    assert json.loads(result.stdout)["status"] == "error"
    assert not out.exists()


@pytest.mark.parametrize("extra", [True, False])
def test_csv_row_width_is_validated_before_provenance(inputs, extra):
    path = inputs / "results/swap/stats_cells.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1] + ",unexpected" if extra else lines[1].rsplit(",", 1)[0]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report_path = path.with_name("stats_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["outputs"]["stats_cells.csv"]["sha256"] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="CSV|width|header"):
        generator().generate(inputs)


def test_invalid_output_encoding_is_stale_not_an_input_error(inputs):
    module = generator()
    out = inputs / "generated"
    out.mkdir()
    for name in ("swap.tex", "swap_provenance.json"):
        (out / name).write_bytes(b"\xff\xfe broken output")
    result = subprocess.run([sys.executable, module.__file__, "--root", str(inputs), "--out-dir", str(out),
                             "--check"], capture_output=True, text=True)
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "stale"
    assert (out / "swap.tex").read_bytes().startswith(b"\xff\xfe")


def test_committed_macro_pair_is_current():
    for name, content in generator().generate(ROOT).items():
        assert (ROOT / "paper/numbers" / name).read_text(encoding="utf-8") == content
