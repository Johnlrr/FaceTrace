"""Table-body formatting must preserve all saved size cells and their 95% CIs."""
import csv
import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/intervention_rows.py"


def module():
    assert SCRIPT.is_file(), "The intervention table-body generator is missing"
    spec = importlib.util.spec_from_file_location("intervention_rows", SCRIPT)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def inputs(tmp_path):
    for directory, names in {
        "results/swap": ["stats_report.json", "stats_cells.csv", "stats_cells_sensitivity.csv",
                         "swap_quantities.csv", "swap_quantities_sensitivity.csv",
                         "intervention_quantities.csv", "intervention_quantities_sensitivity.csv"],
        "results/swap/figures": ["table2.csv"],
        "paper/numbers": ["swap.tex", "swap_provenance.json"],
    }.items():
        target = tmp_path / directory
        target.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(ROOT / directory / name, target / name)
    return tmp_path


def test_rows_cover_each_source_group_cell_and_head_with_exact_macros(inputs):
    outputs = module().generate(inputs)
    proof = json.loads(outputs["intervention_rows_provenance.json"])
    numbers = json.loads((inputs / "paper/numbers/swap_provenance.json").read_text(encoding="utf-8"))
    assert len(proof["rows"]) == 32
    assert {r["selector"]["real_source"] for r in proof["rows"]} == {"ffhq", "imdb_wiki"}
    assert len({tuple(r["selector"].values()) for r in proof["rows"]}) == 32
    for population in ("ffhq", "imdb_wiki"):
        text = outputs[f"intervention_{population}_rows.tex"]
        lines = [line for line in text.splitlines() if not line.startswith("%")]
        assert len(lines) == 16 and all(line.count(" & ") == 4 for line in lines)
        references = re.findall(r"\\(swap[A-Za-z]+)\{\}", text)
        assert len(references) == 96 and len(set(references)) == 96
        assert not re.search(r"\d\.\d{3}", text), "Numbers must come from existing macros"
        for ref in references:
            evidence = numbers["rows"][numbers["macros"][ref]["row"]]
            assert evidence["selector"]["factor"] == "size"
            assert evidence["selector"]["real_source"] == population
            assert evidence["selector"]["head"] in {"orig_head", "link_head", "balanced_head"}
        first = "Ffhq" if population == "ffhq" else "Imdb"
        assert f"\\swapOrigSize{first}GroupOneAurocBench{{}}" in lines[0]
    for record in proof["rows"]:
        assert record["selector"]["fold_group"] in {"1", "2", "3", "4"}
        assert len(record["heads"]) == 3
        for head in record["heads"].values():
            assert head["interval_level"] == 95
            assert head["columns"] == ["auroc", "ci_low", "ci_high"]
            assert numbers["macros"][head["estimate_macro"]]["rendered"] == head["rendered"][0]
            assert numbers["macros"][head["ci_macro"]]["rendered"] == head["rendered"][1]


@pytest.mark.parametrize("change", ["value", "population", "duplicate", "missing", "width", "schema"])
def test_bad_table_refused_even_when_its_digest_is_updated(inputs, monkeypatch, change):
    target = inputs / "results/swap/figures/table2.csv"
    reader = csv.DictReader(io.StringIO(target.read_text(encoding="utf-8")))
    fields, rows = reader.fieldnames, list(reader)
    if change == "value":
        rows[0]["orig_head_auroc"] = "0.5"
    elif change == "population":
        rows[0]["real_source"] = "unknown"
    elif change == "duplicate":
        rows[1] = rows[0].copy()
    elif change == "missing":
        rows.pop()
    elif change == "schema":
        fields[0] = "unexpected"
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    data = stream.getvalue()
    if change == "width":
        data = data.replace("\n", ",extra\n", 1)
    target.write_text(data, encoding="utf-8", newline="\n")
    gen = module()
    monkeypatch.setattr(gen, "TABLE_SHA", hashlib.sha256(target.read_bytes()).hexdigest())
    with pytest.raises(ValueError):
        gen.generate(inputs)


def test_changed_source_or_stale_macro_refused(inputs):
    gen = module()
    target = inputs / "results/swap/figures/table2.csv"
    original = target.read_bytes()
    target.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="hash|SHA|checksum"):
        gen.generate(inputs)
    target.write_bytes(original)
    (inputs / "paper/numbers/swap.tex").write_text("stale", encoding="utf-8")
    with pytest.raises(ValueError, match="stale|current|macro"):
        gen.generate(inputs)


def test_lf_crlf_inputs_are_equivalent(inputs):
    gen = module()
    expected = gen.generate(inputs)
    for path in inputs.rglob("*"):
        if path.is_file():
            path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert gen.generate(inputs) == expected


def test_cli_check_does_not_write_and_returns_structured_errors(inputs):
    out = inputs / "generated"
    command = [sys.executable, str(SCRIPT), "--root", str(inputs), "--out-dir", str(out)]
    assert subprocess.run([*command, "--check"], capture_output=True).returncode == 1
    assert not out.exists()
    assert subprocess.run(command, capture_output=True).returncode == 0
    assert subprocess.run([*command, "--check"], capture_output=True).returncode == 0
    target = out / "intervention_ffhq_rows.tex"
    target.write_bytes(b"\xff stale")
    assert subprocess.run([*command, "--check"], capture_output=True).returncode == 1
    assert target.read_bytes() == b"\xff stale"
    (inputs / "results/swap/figures/table2.csv").unlink()
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 2 and json.loads(result.stdout)["status"] == "error"
    assert target.read_bytes() == b"\xff stale"


def test_rows_have_the_published_order_and_resolve_to_source_csv(inputs):
    gen = module()
    output = gen.generate(inputs)
    proof = json.loads((inputs / "paper/numbers/swap_provenance.json").read_text(encoding="utf-8"))
    table = list(csv.DictReader(io.StringIO((inputs / "results/swap/figures/table2.csv").read_text(encoding="utf-8"))))
    cell_order = ["benchmark", "reversed", "same_R", "same_F"]
    for real in ("ffhq", "imdb_wiki"):
        expected = sorted([r for r in table if r["real_source"] == real],
                          key=lambda r: (int(r["fold_group"]), cell_order.index(r["cell"])))
        lines = [line for line in output[f"intervention_{real}_rows.tex"].splitlines() if not line.startswith("%")]
        for line, source in zip(lines, expected):
            refs = re.findall(r"\\(swap[A-Za-z]+)\{\}", line)
            assert source["cell"].replace("_", r"\_") == line.split(" & ")[1]
            for offset, head in enumerate(("orig_head", "link_head", "balanced_head")):
                estimate, interval = [proof["macros"][name] for name in refs[offset * 2:offset * 2 + 2]]
                row = proof["rows"][estimate["row"]]
                assert row["selector"] == {"head": head, "factor": "size", "real_source": real,
                                            "fake_source": source["fake_source"],
                                            "fold_group": source["fold_group"], "cell": source["cell"]}
                assert interval["row"] == estimate["row"]
                for column in ("auroc", "ci_low", "ci_high"):
                    assert gen.numbers.decimal(row["values"][column]) == gen.numbers.decimal(source[f"{head}_{column}"])


def test_committed_rows_and_provenance_are_current():
    for name, content in module().generate(ROOT).items():
        assert (ROOT / "paper/numbers" / name).read_text(encoding="utf-8") == content


def test_compact_table_uses_all_saved_signed_gaps_and_paired_gap_intervals(inputs):
    output = module().generate(inputs)
    proof = json.loads(output["intervention_rows_provenance.json"])
    numbers = json.loads((inputs / "paper/numbers/swap_provenance.json").read_text(encoding="utf-8"))
    assert len(proof["gap_rows"]) == 10  # Four groups plus the saved mean, for each real source.
    for real in ("ffhq", "imdb_wiki"):
        lines = [s for s in output[f"intervention_{real}_compact_rows.tex"].splitlines() if not s.startswith("%")]
        assert len(lines) == 4 and all(s.count(" & ") == 3 for s in lines)
        refs = re.findall(r"\\(swap[A-Za-z]+)\{\}", "\n".join(lines))
        assert len(refs) == len(set(refs)) == 12
        for group, line in enumerate(lines, 1):
            row_refs = re.findall(r"\\(swap[A-Za-z]+)\{\}", line)
            for head, name in zip(("orig_head", "link_head", "balanced_head"), row_refs):
                selector = numbers["rows"][numbers["macros"][name]["row"]]["selector"]
                assert selector["head"] == head and selector["fold_group"] == str(group)
        expected = {(head, str(group)) for head in ("orig_head", "link_head", "balanced_head") for group in range(1, 5)}
        actual = set()
        for name in refs:
            record = numbers["macros"][name]
            source = numbers["rows"][record["row"]]
            assert record["columns"] == ["estimate"]
            assert source["selector"]["quantity"] == "swap_gap"
            assert source["selector"]["factor"] == "size" and source["selector"]["real_source"] == real
            actual.add((source["selector"]["head"], source["selector"]["fold_group"]))
        assert actual == expected
        full = output[f"intervention_{real}_gap_ci_rows.tex"]
        assert len([s for s in full.splitlines() if not s.startswith("%")]) == 5
        ci_refs = re.findall(r"\\(swap[A-Za-z]+CI)\{\}", full)
        assert len(ci_refs) == 15
        assert all(numbers["macros"][name]["columns"] == ["ci95_low", "ci95_high"] for name in ci_refs)
    for row in proof["gap_rows"]:
        assert row["selector"]["fold_group"] in {"0", "1", "2", "3", "4"}
        for head, record in row["heads"].items():
            estimate, interval = [numbers["macros"][record[key]] for key in ("estimate_macro", "ci_macro")]
            assert estimate["row"] == interval["row"]
            assert interval["columns"] == ["ci95_low", "ci95_high"]
            source = numbers["rows"][estimate["row"]]
            assert source["file"] == "results/swap/swap_quantities.csv"
            assert source["selector"] == {"head": head, "factor": "size", "real_source": row["selector"]["real_source"],
                                           "quantity": "swap_gap", "fold_group": row["selector"]["fold_group"]}
            assert record["rendered"] == [estimate["rendered"], interval["rendered"]]


def test_documented_example_compiles_both_populations_within_lncs_width(tmp_path):
    executable = shutil.which("pdflatex")
    if not executable:
        candidate = Path("C:/texlive/2026/bin/windows/pdflatex.exe")
        if not candidate.is_file():
            pytest.skip("Optional TeX integration check requires pdflatex")
        executable = str(candidate)
    document = (ROOT / "docs/INTERVENTION_ROWS.md").read_text(encoding="utf-8")
    snippets = re.findall(r"```tex\n(.*?)```", document, re.S)
    blocks = []
    for snippet in snippets:
        for real in ("ffhq", "imdb_wiki"):
            body = snippet.replace("intervention_ffhq", f"intervention_{real}")
            blocks.append(r"\setbox0=\hbox{" + body + "}\n" +
                          r"\ifdim\wd0>\textwidth\errmessage{Table exceeds LNCS width}\fi" +
                          r"\noindent\box0\newpage")
    source = tmp_path / "table-smoke.tex"
    source.write_text(r"\documentclass{llncs}\usepackage[T1]{fontenc}\usepackage{lmodern}" +
                      r"\usepackage{booktabs}\input{numbers/swap}\begin{document}" +
                      "\n".join(blocks) + r"\end{document}", encoding="utf-8")
    result = subprocess.run([executable, "-interaction=nonstopmode", "-halt-on-error",
                             "-output-directory=" + tmp_path.as_posix(), source.as_posix()],
                            cwd=ROOT / "paper", capture_output=True, text=True, errors="replace")
    assert result.returncode == 0, result.stdout[-5000:]
    assert "Overfull" not in result.stdout
