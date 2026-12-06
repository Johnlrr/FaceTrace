"""Tests for scripts/operating_macros.py and paper/numbers/operating.tex."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "operating_macros.py"
RESULTS_DIR = REPO_ROOT / "results" / "swap"
OUT_TEX = REPO_ROOT / "paper" / "numbers" / "operating.tex"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import operating_macros as om  # noqa: E402

NEWCOMMAND_RE = re.compile(r"^\\newcommand\{\\([A-Za-z0-9_]+)\}\{(.*)\}$")
STRICT_NAME_RE = re.compile(r"^op[A-Za-z]+$")


def _q(val: Decimal, decimals: int) -> Decimal:
    quantum = Decimal("1").scaleb(-decimals)
    r = val.quantize(quantum, rounding=ROUND_HALF_EVEN)
    return Decimal("0").quantize(quantum) if r == 0 else r


def _dec(val: Decimal, decimals: int = 3, *, signed: bool = False) -> str:
    r = _q(val, decimals)
    return f"{r:+.{decimals}f}" if signed else f"{r:.{decimals}f}"


def _pct_val(val: Decimal, decimals: int = 1, *, signed: bool = False) -> str:
    r = _q(val * Decimal("100"), decimals)
    return f"{r:+.{decimals}f}" if signed else f"{r:.{decimals}f}"


def _pct(val: Decimal, decimals: int = 1, *, signed: bool = False) -> str:
    return f"{_pct_val(val, decimals, signed=signed)}\\%"


def _parse_macros(tex_text: str) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line_no, line in enumerate(tex_text.splitlines(), start=1):
        if not line.startswith("\\newcommand"):
            continue
        m = NEWCOMMAND_RE.match(line)
        assert m is not None, f"Malformed \\newcommand at line {line_no}: {line}"
        name, value = m.group(1), m.group(2)
        assert STRICT_NAME_RE.match(name), f"Unsafe macro name at line {line_no}: \\{name}"
        assert name not in macros, f"Duplicate macro \\{name} at line {line_no}"
        depth = 0
        for ch in value:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Unbalanced closing brace in \\{name}: {value}"
        assert depth == 0, f"Unbalanced braces in \\{name}: {value}"
        macros[name] = value
    return macros


def _copy_canonical_inputs(dst: Path, *, include_validation: bool = True) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for fname in ("operating_cells.csv", "thresholds.csv", "score_shifts.csv"):
        shutil.copy2(RESULTS_DIR / fname, dst / fname)
    if include_validation:
        shutil.copy2(RESULTS_DIR / "validation_report.json", dst / "validation_report.json")
    return dst


def _mutate_csv(path: Path, row_index: int, column: str, new_value: str) -> None:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys())
    rows[row_index][column] = new_value
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_generated_tex_syntax_determinism_and_check_cli(tmp_path: Path) -> None:
    assert OUT_TEX.is_file(), f"Missing generated file: {OUT_TEX}"
    raw_bytes = OUT_TEX.read_bytes()
    assert b"\r" not in raw_bytes, "operating.tex must use LF-only line endings"

    text = raw_bytes.decode("utf-8")
    assert not re.search(r"\b20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}", text), (
        "operating.tex must not contain timestamps"
    )

    macros = _parse_macros(text)
    assert len(macros) == 2126

    # Byte-identical regeneration
    regen_a = om.generate_operating_tex(RESULTS_DIR)
    regen_b = om.generate_operating_tex(RESULTS_DIR)
    assert regen_a == regen_b
    assert regen_a.encode("utf-8") == raw_bytes

    # CLI --check passes on canonical file
    res_ok = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT_PATH),
            "--results-dir",
            str(RESULTS_DIR),
            "--out",
            str(OUT_TEX),
            "--check",
        ],
        capture_output=True,
        text=True,
    )
    assert res_ok.returncode == 0, res_ok.stderr

    # CLI --check fails on tampered copy
    tampered = tmp_path / "tampered.tex"
    tampered.write_bytes(raw_bytes.replace(b"1{,}241{,}568", b"9{,}999{,}999"))
    res_bad = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT_PATH),
            "--results-dir",
            str(RESULTS_DIR),
            "--out",
            str(tampered),
            "--check",
        ],
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode != 0
    assert "out of date" in res_bad.stderr

    # CLI --check fails on missing target
    missing = tmp_path / "does_not_exist.tex"
    res_missing = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT_PATH),
            "--results-dir",
            str(RESULTS_DIR),
            "--out",
            str(missing),
            "--check",
        ],
        capture_output=True,
        text=True,
    )
    assert res_missing.returncode != 0
    assert "does not exist" in res_missing.stderr


def test_independent_exact_recomputation_all_ten_combos() -> None:
    text = OUT_TEX.read_text(encoding="utf-8")
    macros = _parse_macros(text)

    # Header SHA-256 provenance
    for fname in ("operating_cells.csv", "thresholds.csv", "score_shifts.csv"):
        digest = hashlib.sha256((RESULTS_DIR / fname).read_bytes()).hexdigest()
        assert digest in text, f"SHA-256 of {fname} missing from header comments"

    # Explicit parity assertions for exact Decimal ROUND_HALF_EVEN half-way cases
    assert macros["opShiftOrigSizeFfhqRealFlipTotal"] == "0.282"
    assert macros["opShiftOrigSizeFfhqRealFlipTotalPct"] == "28.2\\%"
    assert macros["opShiftOrigSizeFfhqRealFlipTotalPctVal"] == "28.2"
    assert macros["opShiftOrigSizeFfhqRealNFlipTotal"] == "1{,}130"
    assert macros["opShiftOrigSizeFfhqRealNTotal"] == "4{,}000"

    assert macros["opShiftLinkSizeFfhqRealFracPos"] == "0.942"
    assert macros["opShiftLinkSizeFfhqRealFracPosPct"] == "94.2\\%"
    assert macros["opShiftLinkSizeFfhqRealFracPosPctVal"] == "94.2"

    assert macros["opShiftBalancedSizeFfhqRealFracPos"] == "0.740"
    assert macros["opShiftBalancedSizeFfhqRealFracPosPct"] == "74.0\\%"
    assert macros["opShiftBalancedSizeFfhqRealFracPosPctVal"] == "74.0"

    # Summary counts
    vr = json.loads((RESULTS_DIR / "validation_report.json").read_text(encoding="utf-8"))
    expected_score_rows = f"{int(vr['validation']['rows']):,}".replace(",", "{,}")
    assert macros["opCountScoreRows"] == expected_score_rows
    assert macros["opCountOperatingCells"] == "160"
    assert macros["opCountThresholds"] == "24"
    assert macros["opCountScoreShifts"] == "64"

    # Independent exact Decimal recomputation: operating_cells.csv
    with (RESULTS_DIR / "operating_cells.csv").open("r", encoding="utf-8", newline="") as f:
        op_rows = list(csv.DictReader(f))
    assert len(op_rows) == 160

    op_index = {
        (r["head"], r["factor"], r["real_source"], int(r["fold_group"]), r["cell"]): (
            Decimal(r["apcer"]),
            Decimal(r["bpcer"]),
        )
        for r in op_rows
    }

    head_tok = om.HEAD_TOKENS
    factor_tok = om.FACTOR_TOKENS
    real_tok = om.REAL_SOURCE_TOKENS
    cell_tok = om.CELL_TOKENS
    group_tok = om.GROUP_TOKENS
    four = Decimal("4")

    for head, factor, real_source in om.EXPECTED_COMBOS:
        ct = f"{head_tok[head]}{factor_tok[factor]}{real_tok[real_source]}"
        for metric_idx, mtok in ((0, "Apcer"), (1, "Bpcer")):
            for cell, c_tok in cell_tok.items():
                vals = [
                    op_index[(head, factor, real_source, g, cell)][metric_idx]
                    for g in (1, 2, 3, 4)
                ]
                mean_v = sum(vals, Decimal("0")) / four
                assert macros[f"op{ct}{mtok}{c_tok}"] == _dec(mean_v)
                assert macros[f"op{ct}{mtok}{c_tok}Pct"] == _pct(mean_v)
                assert macros[f"op{ct}{mtok}{c_tok}PctVal"] == _pct_val(mean_v)

                for g in (1, 2, 3, 4):
                    gv = op_index[(head, factor, real_source, g, cell)][metric_idx]
                    gt = group_tok[g]
                    assert macros[f"op{ct}{gt}{mtok}{c_tok}"] == _dec(gv)
                    assert macros[f"op{ct}{gt}{mtok}{c_tok}Pct"] == _pct(gv)

            deltas = [
                op_index[(head, factor, real_source, g, "reversed")][metric_idx]
                - op_index[(head, factor, real_source, g, "benchmark")][metric_idx]
                for g in (1, 2, 3, 4)
            ]
            mean_d = sum(deltas, Decimal("0")) / four
            assert macros[f"op{ct}{mtok}Delta"] == _dec(mean_d, signed=True)
            assert macros[f"op{ct}{mtok}DeltaPct"] == _pct(mean_d, signed=True)
            assert macros[f"op{ct}{mtok}DeltaPctVal"] == _pct_val(mean_d, signed=True)

    # Independent exact Decimal recomputation: thresholds.csv
    with (RESULTS_DIR / "thresholds.csv").open("r", encoding="utf-8", newline="") as f:
        th_rows = list(csv.DictReader(f))
    assert len(th_rows) == 24
    all_bpcers = [Decimal(r["val_bpcer"]) for r in th_rows]
    assert macros["opThreshTargetBpcerPct"] == "5.0\\%"
    assert macros["opThreshValBpcerMinPctTwoDec"] == _pct(min(all_bpcers), 2)
    assert macros["opThreshValBpcerMaxPctTwoDec"] == _pct(max(all_bpcers), 2)
    for head, htok in head_tok.items():
        h_rows = [r for r in th_rows if r["head"] == head]
        assert len(h_rows) == 6
        vals = [Decimal(r["threshold"]) for r in h_rows]
        assert macros[f"opThresh{htok}Min"] == _dec(min(vals))
        assert macros[f"opThresh{htok}Max"] == _dec(max(vals))
        for r in h_rows:
            ftok = om.FOLD_TOKENS[int(r["fold"])]
            assert macros[f"opThresh{htok}{ftok}"] == _dec(Decimal(r["threshold"]))

    # Independent exact Decimal recomputation: score_shifts.csv (real and fake sides)
    with (RESULTS_DIR / "score_shifts.csv").open("r", encoding="utf-8", newline="") as f:
        ss_rows = list(csv.DictReader(f))
    assert len(ss_rows) == 64

    for head, factor, real_source in om.EXPECTED_COMBOS:
        sub = [
            r
            for r in ss_rows
            if r["head"] == head
            and r["factor"] == factor
            and r["side"] == "real"
            and r["source"] == real_source
        ]
        assert len(sub) == 4
        prefix = f"opShift{head_tok[head]}{factor_tok[factor]}{real_tok[real_source]}Real"
        mean_shift = sum((Decimal(r["mean_shift"]) for r in sub), Decimal("0")) / four
        median_shift = sum((Decimal(r["median_shift"]) for r in sub), Decimal("0")) / four
        frac_pos = sum((Decimal(r["frac_positive_shift"]) for r in sub), Decimal("0")) / four
        flip_r2f = (
            sum(
                (Decimal(r["n_flip_real_to_fake"]) / Decimal(r["n_images"]) for r in sub),
                Decimal("0"),
            )
            / four
        )
        flip_tot = (
            sum(
                (Decimal(r["n_flip_total"]) / Decimal(r["n_images"]) for r in sub),
                Decimal("0"),
            )
            / four
        )
        n_r2f = sum(int(r["n_flip_real_to_fake"]) for r in sub)
        n_tot = sum(int(r["n_images"]) for r in sub)
        assert macros[f"{prefix}Mean"] == _dec(mean_shift, signed=True)
        assert macros[f"{prefix}Median"] == _dec(median_shift, signed=True)
        assert macros[f"{prefix}FracPos"] == _dec(frac_pos)
        assert macros[f"{prefix}FracPosPct"] == _pct(frac_pos)
        assert macros[f"{prefix}FlipRtoFPct"] == _pct(flip_r2f)
        assert macros[f"{prefix}FlipTotal"] == _dec(flip_tot)
        assert macros[f"{prefix}FlipTotalPct"] == _pct(flip_tot)
        assert macros[f"{prefix}NFlipRtoF"] == f"{n_r2f:,}".replace(",", "{,}")
        assert macros[f"{prefix}NTotal"] == f"{n_tot:,}".replace(",", "{,}")

    for head, factor in om.EXPECTED_FAKE_COMBOS:
        sub = [
            r
            for r in ss_rows
            if r["head"] == head and r["factor"] == factor and r["side"] == "fake"
        ]
        assert len(sub) == 4
        prefix = f"opShift{head_tok[head]}{factor_tok[factor]}Fake"
        mean_shift = sum((Decimal(r["mean_shift"]) for r in sub), Decimal("0")) / four
        flip_f2r = (
            sum(
                (Decimal(r["n_flip_fake_to_real"]) / Decimal(r["n_images"]) for r in sub),
                Decimal("0"),
            )
            / four
        )
        n_f2r = sum(int(r["n_flip_fake_to_real"]) for r in sub)
        n_tot = sum(int(r["n_images"]) for r in sub)
        assert macros[f"{prefix}Mean"] == _dec(mean_shift, signed=True)
        assert macros[f"{prefix}FlipFtoRPct"] == _pct(flip_f2r)
        assert macros[f"{prefix}NFlipFtoR"] == f"{n_f2r:,}".replace(",", "{,}")
        assert macros[f"{prefix}NTotal"] == f"{n_tot:,}".replace(",", "{,}")


def test_rejects_missing_extra_and_duplicate_csv_columns(tmp_path: Path) -> None:
    # Missing column
    d_miss = _copy_canonical_inputs(tmp_path / "missing_col", include_validation=False)
    op_path = d_miss / "operating_cells.csv"
    lines = op_path.read_text(encoding="utf-8").splitlines()
    drop_idx = lines[0].split(",").index("bpcer")
    op_path.write_text(
        "\n".join(
            ",".join(c for i, c in enumerate(line.split(",")) if i != drop_idx) for line in lines
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required columns"):
        om.generate_operating_tex(d_miss)

    # Extra column
    d_extra = _copy_canonical_inputs(tmp_path / "extra_col", include_validation=False)
    th_path = d_extra / "thresholds.csv"
    th_lines = th_path.read_text(encoding="utf-8").splitlines()
    th_lines[0] = th_lines[0] + ",extra_col"
    th_lines[1:] = [ln + ",0" for ln in th_lines[1:]]
    th_path.write_text("\n".join(th_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected extra columns"):
        om.generate_operating_tex(d_extra)

    # Duplicate column header
    d_dup = _copy_canonical_inputs(tmp_path / "dup_col", include_validation=False)
    ss_path = d_dup / "score_shifts.csv"
    ss_lines = ss_path.read_text(encoding="utf-8").splitlines()
    ss_lines[0] = ss_lines[0] + ",fold"
    ss_lines[1:] = [ln + ",1" for ln in ss_lines[1:]]
    ss_path.write_text("\n".join(ss_lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate column headers"):
        om.generate_operating_tex(d_dup)


def test_rejects_nan_and_inf_values(tmp_path: Path) -> None:
    d_nan = _copy_canonical_inputs(tmp_path / "nan_val", include_validation=False)
    _mutate_csv(d_nan / "thresholds.csv", 0, "threshold", "nan")
    with pytest.raises(ValueError, match="non-finite"):
        om.generate_operating_tex(d_nan)

    d_inf = _copy_canonical_inputs(tmp_path / "inf_val", include_validation=False)
    _mutate_csv(d_inf / "score_shifts.csv", 0, "mean_shift", "inf")
    with pytest.raises(ValueError, match="non-finite"):
        om.generate_operating_tex(d_inf)

    d_ss_thresh = _copy_canonical_inputs(tmp_path / "ss_thresh_nan", include_validation=False)
    _mutate_csv(d_ss_thresh / "score_shifts.csv", 0, "threshold", "NaN")
    with pytest.raises(ValueError, match="non-finite"):
        om.generate_operating_tex(d_ss_thresh)


def test_rejects_wrong_row_count_and_duplicate_key(tmp_path: Path) -> None:
    d_rows = _copy_canonical_inputs(tmp_path / "wrong_rows", include_validation=False)
    op_path = d_rows / "operating_cells.csv"
    lines = op_path.read_text(encoding="utf-8").splitlines()
    op_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 160 rows, found 159"):
        om.generate_operating_tex(d_rows)

    d_dup = _copy_canonical_inputs(tmp_path / "dup_key", include_validation=False)
    op_dup = d_dup / "operating_cells.csv"
    lines = op_dup.read_text(encoding="utf-8").splitlines()
    lines[-1] = lines[1]
    op_dup.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        om.generate_operating_tex(d_dup)


def test_rejects_operating_cells_domain_and_range_errors(tmp_path: Path) -> None:
    d_fake = _copy_canonical_inputs(tmp_path / "bad_fake_source", include_validation=False)
    _mutate_csv(d_fake / "operating_cells.csv", 0, "fake_source", "bogus_generator")
    with pytest.raises(ValueError, match="unexpected fake_source"):
        om.generate_operating_tex(d_fake)

    d_nreal = _copy_canonical_inputs(tmp_path / "neg_n_real", include_validation=False)
    _mutate_csv(d_nreal / "operating_cells.csv", 0, "n_real", "-5")
    with pytest.raises(ValueError, match="n_real must be positive"):
        om.generate_operating_tex(d_nreal)

    d_bpcer = _copy_canonical_inputs(tmp_path / "oob_bpcer", include_validation=False)
    _mutate_csv(d_bpcer / "operating_cells.csv", 0, "bpcer", "1.5")
    with pytest.raises(ValueError, match="rate out of \\[0, 1\\]"):
        om.generate_operating_tex(d_bpcer)


def test_rejects_score_shifts_domain_and_range_errors(tmp_path: Path) -> None:
    d_fold = _copy_canonical_inputs(tmp_path / "bad_fold", include_validation=False)
    _mutate_csv(d_fold / "score_shifts.csv", 0, "fold", "99")
    with pytest.raises(ValueError, match="fold 99 must match fold_group"):
        om.generate_operating_tex(d_fold)

    d_src = _copy_canonical_inputs(tmp_path / "bad_source", include_validation=False)
    _mutate_csv(d_src / "score_shifts.csv", 0, "source", "unknown_fake")
    with pytest.raises(ValueError, match="unexpected fake source"):
        om.generate_operating_tex(d_src)

    d_var = _copy_canonical_inputs(tmp_path / "bad_variant", include_validation=False)
    _mutate_csv(d_var / "score_shifts.csv", 0, "variant_from", "orig")
    with pytest.raises(ValueError, match="unexpected variants"):
        om.generate_operating_tex(d_var)

    d_nimg = _copy_canonical_inputs(tmp_path / "neg_n_images", include_validation=False)
    _mutate_csv(d_nimg / "score_shifts.csv", 0, "n_images", "-10")
    with pytest.raises(ValueError, match="n_images must be positive"):
        om.generate_operating_tex(d_nimg)

    d_rate = _copy_canonical_inputs(tmp_path / "oob_flip_rate", include_validation=False)
    _mutate_csv(d_rate / "score_shifts.csv", 0, "flip_rate_total", "1.5")
    with pytest.raises(ValueError, match="rate out of \\[0, 1\\]"):
        om.generate_operating_tex(d_rate)


def test_rejects_invalid_validation_report_and_tex_injection(tmp_path: Path) -> None:
    # Absent validation_report.json still succeeds cleanly
    d_no_vr = _copy_canonical_inputs(tmp_path / "no_vr", include_validation=False)
    tex_no_vr = om.generate_operating_tex(d_no_vr)
    macros_no_vr = _parse_macros(tex_no_vr)
    assert "opCountScoreRows" not in macros_no_vr
    assert macros_no_vr["opCountOperatingCells"] == "160"

    # Top-level JSON array must raise ValueError (not AttributeError)
    d_list = _copy_canonical_inputs(tmp_path / "json_list", include_validation=True)
    (d_list / "validation_report.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object at top level"):
        om.generate_operating_tex(d_list)

    # Missing outputs dict must raise ValueError
    d_no_out = _copy_canonical_inputs(tmp_path / "no_outputs", include_validation=True)
    vr_data = json.loads((d_no_out / "validation_report.json").read_text(encoding="utf-8"))
    del vr_data["outputs"]
    (d_no_out / "validation_report.json").write_text(json.dumps(vr_data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing or invalid 'outputs' object"):
        om.generate_operating_tex(d_no_out)

    # validation.valid == False is rejected
    d_bad_vr = _copy_canonical_inputs(tmp_path / "bad_vr", include_validation=True)
    vr_data = json.loads((d_bad_vr / "validation_report.json").read_text(encoding="utf-8"))
    vr_data["validation"]["valid"] = False
    (d_bad_vr / "validation_report.json").write_text(json.dumps(vr_data), encoding="utf-8")
    with pytest.raises(ValueError, match="validation.valid is not true"):
        om.generate_operating_tex(d_bad_vr)

    # Newline TeX-comment injection in scores_sha256 must be rejected
    d_inj = _copy_canonical_inputs(tmp_path / "tex_inject", include_validation=True)
    vr_data = json.loads((d_inj / "validation_report.json").read_text(encoding="utf-8"))
    vr_data["scores_sha256"] = "a" * 64 + "\n\\write18{echo pwned}"
    (d_inj / "validation_report.json").write_text(json.dumps(vr_data), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid SHA-256 hex digest"):
        om.generate_operating_tex(d_inj)
