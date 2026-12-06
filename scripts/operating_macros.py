"""Generate deterministic LaTeX number macros for official operating-point results.

Reads canonical CSV/JSON outputs from ``results/swap/`` (produced by the locked
operating-point evaluation) and writes ``paper/numbers/operating.tex`` with
strictly ASCII-letter macro names prefixed by ``\\op``.

All rates, deltas, shifts, and thresholds are computed and rounded using exact
``Decimal`` arithmetic (``ROUND_HALF_EVEN``) to eliminate IEEE-754 binary
floating-point rounding artifacts. Across groups 1--4, rates and shifts are
equal-weight macro means while integer counts (``NFlip*``, ``NTotal``) are
pooled sums.

Usage:
    python scripts/operating_macros.py
    python scripts/operating_macros.py --results-dir results/swap --out paper/numbers/operating.tex
    python scripts/operating_macros.py --check
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import re
import sys
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any

EXPECTED_OPERATING_ROWS = 160
EXPECTED_THRESHOLD_ROWS = 24
EXPECTED_SHIFT_ROWS = 64

HEAD_TOKENS: dict[str, str] = {
    "orig_head": "Orig",
    "fourier": "Fourier",
    "link_head": "Link",
    "balanced_head": "Balanced",
}

EXPECTED_TRAINING_VARIANT_BY_HEAD: dict[str, str] = {
    "orig_head": "orig",
    "fourier": "orig",
    "link_head": "png244",
    "balanced_head": "png244",
}

FACTOR_TOKENS: dict[str, str] = {
    "jpeg": "Jpeg",
    "size": "Size",
}

REAL_SOURCE_TOKENS: dict[str, str] = {
    "ffhq": "Ffhq",
    "imdb_wiki": "Imdb",
}

EXPECTED_FAKE_SOURCE_BY_GROUP: dict[int, str] = {
    1: "commercial_tools",
    2: "stylegan3",
    3: "StableDiffusion1.5",
    4: "StableDiffusion_Inpainting",
}

EXPECTED_SHIFT_VARIANTS: dict[tuple[str, str], tuple[str, str]] = {
    ("jpeg", "real"): ("jpeg244", "png244"),
    ("jpeg", "fake"): ("png244", "jpeg244"),
    ("size", "real"): ("png244", "png112"),
    ("size", "fake"): ("png112", "png244"),
}

CELL_TOKENS: dict[str, str] = {
    "benchmark": "Bench",
    "reversed": "Rev",
    "same_R": "SameR",
    "same_F": "SameF",
}

GROUP_TOKENS: dict[int, str] = {
    1: "GroupOne",
    2: "GroupTwo",
    3: "GroupThree",
    4: "GroupFour",
}

FOLD_TOKENS: dict[int, str] = {
    1: "FoldOne",
    2: "FoldTwo",
    3: "FoldThree",
    4: "FoldFour",
    5: "FoldFive",
    6: "FoldSix",
}

EXPECTED_COMBOS: tuple[tuple[str, str, str], ...] = (
    ("orig_head", "jpeg", "ffhq"),
    ("orig_head", "size", "ffhq"),
    ("orig_head", "size", "imdb_wiki"),
    ("fourier", "jpeg", "ffhq"),
    ("fourier", "size", "ffhq"),
    ("fourier", "size", "imdb_wiki"),
    ("link_head", "size", "ffhq"),
    ("link_head", "size", "imdb_wiki"),
    ("balanced_head", "size", "ffhq"),
    ("balanced_head", "size", "imdb_wiki"),
)

EXPECTED_FAKE_COMBOS: tuple[tuple[str, str], ...] = (
    ("orig_head", "jpeg"),
    ("orig_head", "size"),
    ("fourier", "jpeg"),
    ("fourier", "size"),
    ("link_head", "size"),
    ("balanced_head", "size"),
)

OPERATING_COLUMNS = (
    "head",
    "factor",
    "cell",
    "fake_source",
    "real_source",
    "fold_group",
    "apcer",
    "bpcer",
    "threshold",
    "n_real",
    "n_fake",
)

THRESHOLD_COLUMNS = (
    "fold",
    "head",
    "training_variant",
    "val_group",
    "n_real_val",
    "threshold",
    "val_bpcer",
)

SHIFT_COLUMNS = (
    "head",
    "factor",
    "side",
    "source",
    "fold_group",
    "fold",
    "variant_from",
    "variant_to",
    "threshold",
    "n_images",
    "mean_shift",
    "median_shift",
    "std_shift",
    "frac_positive_shift",
    "n_flip_real_to_fake",
    "n_flip_fake_to_real",
    "n_flip_total",
    "flip_rate_real_to_fake",
    "flip_rate_fake_to_real",
    "flip_rate_total",
)

MACRO_NAME_RE = re.compile(r"^op[A-Za-z]+$")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

ZERO = Decimal("0")
ONE = Decimal("1")
FOUR = Decimal("4")
HUNDRED = Decimal("100")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_finite_decimal(raw: str | None, *, field: str, path: Path, row_idx: int) -> Decimal:
    if raw is None or raw.strip() == "":
        raise ValueError(f"{path.name} row {row_idx}: missing numeric value in column '{field}'")
    try:
        val = Decimal(raw.strip())
    except InvalidOperation as exc:
        raise ValueError(
            f"{path.name} row {row_idx}: non-numeric value {raw!r} in column '{field}'"
        ) from exc
    if not val.is_finite():
        raise ValueError(
            f"{path.name} row {row_idx}: non-finite value {raw!r} in column '{field}'"
        )
    return val


def _parse_rate(raw: str | None, *, field: str, path: Path, row_idx: int) -> Decimal:
    val = _parse_finite_decimal(raw, field=field, path=path, row_idx=row_idx)
    if val < ZERO or val > ONE:
        raise ValueError(
            f"{path.name} row {row_idx}: rate out of [0, 1] in column '{field}': {raw!r}"
        )
    return val


def _parse_int(raw: str | None, *, field: str, path: Path, row_idx: int) -> int:
    if raw is None or raw.strip() == "":
        raise ValueError(f"{path.name} row {row_idx}: missing integer in column '{field}'")
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"{path.name} row {row_idx}: non-integer value {raw!r} in column '{field}'"
        ) from exc
    return val


def _read_csv_rows(
    path: Path,
    required_columns: tuple[str, ...],
    expected_rows: int,
) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path.name}: empty CSV file")
        fieldnames = list(reader.fieldnames)
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError(f"{path.name}: duplicate column headers: {fieldnames}")
        missing = [c for c in required_columns if c not in fieldnames]
        if missing:
            raise ValueError(f"{path.name}: missing required columns: {missing}")
        extra = [c for c in fieldnames if c not in required_columns]
        if extra:
            raise ValueError(f"{path.name}: unexpected extra columns: {extra}")
        if tuple(fieldnames) != required_columns:
            raise ValueError(
                f"{path.name}: column order mismatch (expected {list(required_columns)}, "
                f"found {fieldnames})"
            )
        rows: list[dict[str, str]] = []
        for row_idx, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"{path.name} row {row_idx}: extra trailing fields")
            if any(v is None for v in row.values()):
                raise ValueError(f"{path.name} row {row_idx}: missing trailing fields")
            rows.append(row)
    if len(rows) != expected_rows:
        raise ValueError(
            f"{path.name}: expected {expected_rows} rows, found {len(rows)}"
        )
    return rows


def load_operating_cells(path: Path) -> dict[tuple[str, str, str, int, str], dict[str, Any]]:
    raw_rows = _read_csv_rows(path, OPERATING_COLUMNS, EXPECTED_OPERATING_ROWS)
    records: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows, start=2):
        head = row["head"].strip()
        factor = row["factor"].strip()
        cell = row["cell"].strip()
        fake_source = row["fake_source"].strip()
        real_source = row["real_source"].strip()
        if head not in HEAD_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown head {head!r}")
        if factor not in FACTOR_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown factor {factor!r}")
        if cell not in CELL_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown cell {cell!r}")
        if real_source not in REAL_SOURCE_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown real_source {real_source!r}")
        group = _parse_int(row["fold_group"], field="fold_group", path=path, row_idx=idx)
        if group not in GROUP_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unexpected fold_group {group}")
        expected_fake = EXPECTED_FAKE_SOURCE_BY_GROUP[group]
        if fake_source != expected_fake:
            raise ValueError(
                f"{path.name} row {idx}: unexpected fake_source {fake_source!r} "
                f"for fold_group {group} (expected {expected_fake!r})"
            )

        n_real = _parse_int(row["n_real"], field="n_real", path=path, row_idx=idx)
        n_fake = _parse_int(row["n_fake"], field="n_fake", path=path, row_idx=idx)
        if n_real <= 0:
            raise ValueError(f"{path.name} row {idx}: n_real must be positive, got {n_real}")
        if n_fake <= 0:
            raise ValueError(f"{path.name} row {idx}: n_fake must be positive, got {n_fake}")

        key = (head, factor, real_source, group, cell)
        if key in records:
            raise ValueError(f"{path.name} row {idx}: duplicate key {key}")

        records[key] = {
            "apcer": _parse_rate(row["apcer"], field="apcer", path=path, row_idx=idx),
            "bpcer": _parse_rate(row["bpcer"], field="bpcer", path=path, row_idx=idx),
            "threshold": _parse_finite_decimal(
                row["threshold"], field="threshold", path=path, row_idx=idx
            ),
            "n_real": n_real,
            "n_fake": n_fake,
        }

    for head, factor, real_source in EXPECTED_COMBOS:
        for group in (1, 2, 3, 4):
            for cell in CELL_TOKENS:
                key = (head, factor, real_source, group, cell)
                if key not in records:
                    raise ValueError(f"{path.name}: missing expected cell {key}")

    return records


def load_thresholds(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    raw_rows = _read_csv_rows(path, THRESHOLD_COLUMNS, EXPECTED_THRESHOLD_ROWS)
    records: dict[tuple[str, int], dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows, start=2):
        head = row["head"].strip()
        if head not in HEAD_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown head {head!r}")
        fold = _parse_int(row["fold"], field="fold", path=path, row_idx=idx)
        if fold not in FOLD_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unexpected fold {fold}")
        training_variant = row["training_variant"].strip()
        expected_variant = EXPECTED_TRAINING_VARIANT_BY_HEAD[head]
        if training_variant != expected_variant:
            raise ValueError(
                f"{path.name} row {idx}: unexpected training_variant {training_variant!r} "
                f"for head {head!r} (expected {expected_variant!r})"
            )
        val_group = _parse_int(row["val_group"], field="val_group", path=path, row_idx=idx)
        if val_group not in FOLD_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unexpected val_group {val_group}")
        n_real_val = _parse_int(row["n_real_val"], field="n_real_val", path=path, row_idx=idx)
        if n_real_val <= 0:
            raise ValueError(
                f"{path.name} row {idx}: n_real_val must be positive, got {n_real_val}"
            )
        key = (head, fold)
        if key in records:
            raise ValueError(f"{path.name} row {idx}: duplicate key {key}")
        records[key] = {
            "val_group": val_group,
            "n_real_val": n_real_val,
            "threshold": _parse_finite_decimal(
                row["threshold"], field="threshold", path=path, row_idx=idx
            ),
            "val_bpcer": _parse_rate(
                row["val_bpcer"], field="val_bpcer", path=path, row_idx=idx
            ),
        }

    for head in HEAD_TOKENS:
        for fold in (1, 2, 3, 4, 5, 6):
            if (head, fold) not in records:
                raise ValueError(f"{path.name}: missing expected threshold {(head, fold)}")

    return records


def load_score_shifts(path: Path) -> dict[tuple[str, str, str, str, int], dict[str, Any]]:
    raw_rows = _read_csv_rows(path, SHIFT_COLUMNS, EXPECTED_SHIFT_ROWS)
    records: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows, start=2):
        head = row["head"].strip()
        factor = row["factor"].strip()
        side = row["side"].strip()
        source = row["source"].strip()
        variant_from = row["variant_from"].strip()
        variant_to = row["variant_to"].strip()
        if head not in HEAD_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown head {head!r}")
        if factor not in FACTOR_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unknown factor {factor!r}")
        if side not in ("real", "fake"):
            raise ValueError(f"{path.name} row {idx}: unknown side {side!r}")
        group = _parse_int(row["fold_group"], field="fold_group", path=path, row_idx=idx)
        if group not in GROUP_TOKENS:
            raise ValueError(f"{path.name} row {idx}: unexpected fold_group {group}")
        fold = _parse_int(row["fold"], field="fold", path=path, row_idx=idx)
        if fold not in FOLD_TOKENS or fold != group:
            raise ValueError(
                f"{path.name} row {idx}: fold {fold} must match fold_group {group}"
            )
        if side == "real":
            if source not in REAL_SOURCE_TOKENS:
                raise ValueError(f"{path.name} row {idx}: unknown real source {source!r}")
        else:
            expected_fake = EXPECTED_FAKE_SOURCE_BY_GROUP[group]
            if source != expected_fake:
                raise ValueError(
                    f"{path.name} row {idx}: unexpected fake source {source!r} "
                    f"for fold_group {group} (expected {expected_fake!r})"
                )

        expected_variants = EXPECTED_SHIFT_VARIANTS[(factor, side)]
        if (variant_from, variant_to) != expected_variants:
            raise ValueError(
                f"{path.name} row {idx}: unexpected variants ({variant_from!r}, {variant_to!r}) "
                f"for ({factor}, {side}) (expected {expected_variants})"
            )

        threshold = _parse_finite_decimal(
            row["threshold"], field="threshold", path=path, row_idx=idx
        )
        n_images = _parse_int(row["n_images"], field="n_images", path=path, row_idx=idx)
        if n_images <= 0:
            raise ValueError(f"{path.name} row {idx}: n_images must be positive, got {n_images}")

        std_shift = _parse_finite_decimal(
            row["std_shift"], field="std_shift", path=path, row_idx=idx
        )
        if std_shift < ZERO:
            raise ValueError(f"{path.name} row {idx}: std_shift must be >= 0, got {std_shift}")

        n_r2f = _parse_int(
            row["n_flip_real_to_fake"], field="n_flip_real_to_fake", path=path, row_idx=idx
        )
        n_f2r = _parse_int(
            row["n_flip_fake_to_real"], field="n_flip_fake_to_real", path=path, row_idx=idx
        )
        n_tot = _parse_int(row["n_flip_total"], field="n_flip_total", path=path, row_idx=idx)
        for cname, cval in (
            ("n_flip_real_to_fake", n_r2f),
            ("n_flip_fake_to_real", n_f2r),
            ("n_flip_total", n_tot),
        ):
            if cval < 0 or cval > n_images:
                raise ValueError(
                    f"{path.name} row {idx}: {cname}={cval} outside [0, {n_images}]"
                )
        if n_r2f + n_f2r != n_tot:
            raise ValueError(
                f"{path.name} row {idx}: n_flip_real_to_fake ({n_r2f}) + "
                f"n_flip_fake_to_real ({n_f2r}) != n_flip_total ({n_tot})"
            )

        key = (head, factor, side, source if side == "real" else "fake", group)
        if key in records:
            raise ValueError(f"{path.name} row {idx}: duplicate key {key}")

        records[key] = {
            "source": source,
            "fold": fold,
            "threshold": threshold,
            "n_images": n_images,
            "mean_shift": _parse_finite_decimal(
                row["mean_shift"], field="mean_shift", path=path, row_idx=idx
            ),
            "median_shift": _parse_finite_decimal(
                row["median_shift"], field="median_shift", path=path, row_idx=idx
            ),
            "std_shift": std_shift,
            "frac_positive_shift": _parse_rate(
                row["frac_positive_shift"], field="frac_positive_shift", path=path, row_idx=idx
            ),
            "n_flip_real_to_fake": n_r2f,
            "n_flip_fake_to_real": n_f2r,
            "n_flip_total": n_tot,
            "flip_rate_real_to_fake": _parse_rate(
                row["flip_rate_real_to_fake"],
                field="flip_rate_real_to_fake",
                path=path,
                row_idx=idx,
            ),
            "flip_rate_fake_to_real": _parse_rate(
                row["flip_rate_fake_to_real"],
                field="flip_rate_fake_to_real",
                path=path,
                row_idx=idx,
            ),
            "flip_rate_total": _parse_rate(
                row["flip_rate_total"], field="flip_rate_total", path=path, row_idx=idx
            ),
        }

    for head, factor, real_source in EXPECTED_COMBOS:
        for group in (1, 2, 3, 4):
            key = (head, factor, "real", real_source, group)
            if key not in records:
                raise ValueError(f"{path.name}: missing expected real shift {key}")

    for head, factor in EXPECTED_FAKE_COMBOS:
        for group in (1, 2, 3, 4):
            key = (head, factor, "fake", "fake", group)
            if key not in records:
                raise ValueError(f"{path.name}: missing expected fake shift {key}")

    return records


def _validate_sha256_hex(value: Any, *, label: str, path: Path) -> str:
    if not isinstance(value, str) or not SHA256_HEX_RE.match(value):
        raise ValueError(
            f"{path.name}: invalid SHA-256 hex digest for {label}: {value!r}"
        )
    return value


def load_validation_report(
    path: Path,
    csv_hashes: dict[str, str],
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"{path.name}: expected JSON object at top level, got {type(data).__name__}"
        )
    validation = data.get("validation")
    if not isinstance(validation, dict) or validation.get("valid") is not True:
        raise ValueError(f"{path.name}: validation.valid is not true")
    score_rows = validation.get("rows")
    if isinstance(score_rows, bool) or not isinstance(score_rows, int) or score_rows <= 0:
        raise ValueError(
            f"{path.name}: validation.rows must be a positive integer, got {score_rows!r}"
        )

    outputs = data.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError(f"{path.name}: missing or invalid 'outputs' object")
    for key, actual_hash in csv_hashes.items():
        entry = outputs.get(key)
        if not isinstance(entry, dict) or "sha256" not in entry:
            raise ValueError(f"{path.name}: missing outputs.{key}.sha256")
        expected_hash = _validate_sha256_hex(
            entry["sha256"], label=f"outputs.{key}.sha256", path=path
        )
        if expected_hash != actual_hash:
            raise ValueError(
                f"{path.name}: sha256 mismatch for {key} "
                f"(report={expected_hash}, actual={actual_hash})"
            )

    if "scores_sha256" in data and data["scores_sha256"] is not None:
        _validate_sha256_hex(data["scores_sha256"], label="scores_sha256", path=path)

    return data


def _quantize(value: Decimal, decimals: int) -> Decimal:
    quantum = Decimal("1").scaleb(-decimals)
    rounded = value.quantize(quantum, rounding=ROUND_HALF_EVEN)
    if rounded == ZERO:
        return ZERO.quantize(quantum)
    return rounded


def fmt_dec(value: Decimal, decimals: int = 3, *, signed: bool = False) -> str:
    val = _quantize(value, decimals)
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"


def fmt_pct_val(value: Decimal, decimals: int = 1, *, signed: bool = False) -> str:
    val = _quantize(value * HUNDRED, decimals)
    if signed:
        return f"{val:+.{decimals}f}"
    return f"{val:.{decimals}f}"


def fmt_pct(value: Decimal, decimals: int = 1, *, signed: bool = False) -> str:
    return f"{fmt_pct_val(value, decimals, signed=signed)}\\%"


def fmt_int(value: int) -> str:
    return f"{value:,}".replace(",", "{,}")


class MacroBuilder:
    """Accumulate LaTeX macros with strict naming, comment safety, and duplicate checks."""

    def __init__(self) -> None:
        self._lines: list[str] = []
        self._seen: set[str] = set()

    def comment(self, text: str) -> None:
        if "\n" in text or "\r" in text:
            raise ValueError(f"TeX comment must not contain newline characters: {text!r}")
        self._lines.append(f"% {text}" if text else "%")

    def blank(self) -> None:
        self._lines.append("")

    def add(self, name: str, value: str) -> None:
        if not MACRO_NAME_RE.match(name):
            raise ValueError(f"Invalid LaTeX macro name: {name!r}")
        if "\n" in value or "\r" in value:
            raise ValueError(f"Macro value must not contain newline characters: {name!r}")
        if name in self._seen:
            raise ValueError(f"Duplicate LaTeX macro name: {name!r}")
        self._seen.add(name)
        self._lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    def add_rate(self, prefix: str, value: Decimal, *, signed: bool = False) -> None:
        self.add(prefix, fmt_dec(value, 3, signed=signed))
        self.add(f"{prefix}Pct", fmt_pct(value, 1, signed=signed))
        self.add(f"{prefix}PctVal", fmt_pct_val(value, 1, signed=signed))

    def render(self) -> str:
        return "\n".join(self._lines) + "\n"


def generate_operating_tex(results_dir: Path) -> str:
    op_path = results_dir / "operating_cells.csv"
    th_path = results_dir / "thresholds.csv"
    ss_path = results_dir / "score_shifts.csv"
    vr_path = results_dir / "validation_report.json"

    op_records = load_operating_cells(op_path)
    th_records = load_thresholds(th_path)
    ss_records = load_score_shifts(ss_path)

    csv_hashes = {
        "operating_cells": sha256_file(op_path),
        "thresholds": sha256_file(th_path),
        "score_shifts": sha256_file(ss_path),
    }
    val_report = load_validation_report(vr_path, csv_hashes)

    mb = MacroBuilder()
    mb.comment("Auto-generated by scripts/operating_macros.py. Do not edit by hand.")
    mb.comment(
        "Precision: exact Decimal ROUND_HALF_EVEN; rates/logits 3 decimals, pct 1 decimal, deltas/shifts signed."
    )
    mb.comment(
        "Aggregation: group-level rates/shifts are equal-weight macro means across groups 1--4; NFlip*/NTotal are pooled sums."
    )
    mb.comment(f"Input operating_cells.csv sha256: {csv_hashes['operating_cells']}")
    mb.comment(f"Input thresholds.csv      sha256: {csv_hashes['thresholds']}")
    mb.comment(f"Input score_shifts.csv    sha256: {csv_hashes['score_shifts']}")
    if val_report is not None:
        mb.comment(f"Input validation_report.json sha256: {sha256_file(vr_path)}")
        scores_sha = val_report.get("scores_sha256")
        if scores_sha:
            mb.comment(f"Source scores.csv         sha256: {scores_sha}")
    mb.blank()

    # Section 1: Summary counts
    mb.comment("=== 1. Dataset and evaluation summary counts ===")
    if val_report is not None:
        score_rows = int(val_report["validation"]["rows"])
        mb.add("opCountScoreRows", fmt_int(score_rows))
    mb.add("opCountOperatingCells", fmt_int(len(op_records)))
    mb.add("opCountThresholds", fmt_int(len(th_records)))
    mb.add("opCountScoreShifts", fmt_int(len(ss_records)))
    mb.add("opCountHeads", fmt_int(len(HEAD_TOKENS)))
    mb.add("opCountGroups", fmt_int(len(GROUP_TOKENS)))
    mb.add("opCountFolds", fmt_int(len(FOLD_TOKENS)))
    mb.blank()

    # Section 2: Thresholds (24 rows = 4 heads x 6 folds)
    mb.comment("=== 2. Operating thresholds (target val BPCER 5%, folds 1--6) ===")
    mb.add_rate("opThreshTargetBpcer", Decimal("0.05"))
    all_val_bpcers = [rec["val_bpcer"] for rec in th_records.values()]
    mb.add_rate("opThreshValBpcerMin", min(all_val_bpcers))
    mb.add_rate("opThreshValBpcerMax", max(all_val_bpcers))
    mb.add("opThreshValBpcerMinPctTwoDec", fmt_pct(min(all_val_bpcers), 2))
    mb.add("opThreshValBpcerMaxPctTwoDec", fmt_pct(max(all_val_bpcers), 2))
    for head, htok in HEAD_TOKENS.items():
        head_thresholds = [th_records[(head, fold)]["threshold"] for fold in (1, 2, 3, 4, 5, 6)]
        test_thresholds = [th_records[(head, fold)]["threshold"] for fold in (1, 2, 3, 4)]
        head_bpcers = [th_records[(head, fold)]["val_bpcer"] for fold in (1, 2, 3, 4, 5, 6)]
        for fold, ftok in FOLD_TOKENS.items():
            mb.add(f"opThresh{htok}{ftok}", fmt_dec(th_records[(head, fold)]["threshold"], 3))
        mb.add(f"opThresh{htok}Min", fmt_dec(min(head_thresholds), 3))
        mb.add(f"opThresh{htok}Max", fmt_dec(max(head_thresholds), 3))
        mb.add(f"opThresh{htok}TestMin", fmt_dec(min(test_thresholds), 3))
        mb.add(f"opThresh{htok}TestMax", fmt_dec(max(test_thresholds), 3))
        mb.add_rate(f"opThresh{htok}ValBpcerMin", min(head_bpcers))
        mb.add_rate(f"opThresh{htok}ValBpcerMax", max(head_bpcers))
    mb.blank()

    # Section 3: Operating cells (APCER and BPCER across all 10 combos, macro mean + per-group)
    mb.comment("=== 3. Operating-point APCER and BPCER (all 10 head x factor x real_source combos) ===")
    for head, factor, real_source in EXPECTED_COMBOS:
        combo_tok = f"{HEAD_TOKENS[head]}{FACTOR_TOKENS[factor]}{REAL_SOURCE_TOKENS[real_source]}"
        mb.comment(f"--- {head} | {factor} | {real_source} ---")

        # Macro mean across groups 1--4
        for metric, mtok in (("apcer", "Apcer"), ("bpcer", "Bpcer")):
            for cell, ctok in CELL_TOKENS.items():
                vals = [op_records[(head, factor, real_source, g, cell)][metric] for g in (1, 2, 3, 4)]
                mean_val = sum(vals, ZERO) / FOUR
                mb.add_rate(f"op{combo_tok}{mtok}{ctok}", mean_val)
            deltas = [
                op_records[(head, factor, real_source, g, "reversed")][metric]
                - op_records[(head, factor, real_source, g, "benchmark")][metric]
                for g in (1, 2, 3, 4)
            ]
            mb.add_rate(f"op{combo_tok}{mtok}Delta", sum(deltas, ZERO) / FOUR, signed=True)

        # Per-group values (GroupOne..GroupFour)
        for group, gtok in GROUP_TOKENS.items():
            for metric, mtok in (("apcer", "Apcer"), ("bpcer", "Bpcer")):
                for cell, ctok in CELL_TOKENS.items():
                    val = op_records[(head, factor, real_source, group, cell)][metric]
                    mb.add_rate(f"op{combo_tok}{gtok}{mtok}{ctok}", val)
                delta = (
                    op_records[(head, factor, real_source, group, "reversed")][metric]
                    - op_records[(head, factor, real_source, group, "benchmark")][metric]
                )
                mb.add_rate(f"op{combo_tok}{gtok}{mtok}Delta", delta, signed=True)
    mb.blank()

    # Section 4: Score shifts and decision flips (real side, all 10 combos)
    mb.comment("=== 4. Score shifts and decision flips (real side, all 10 combos) ===")
    for head, factor, real_source in EXPECTED_COMBOS:
        combo_tok = f"{HEAD_TOKENS[head]}{FACTOR_TOKENS[factor]}{REAL_SOURCE_TOKENS[real_source]}"
        rows = [ss_records[(head, factor, "real", real_source, g)] for g in (1, 2, 3, 4)]
        prefix = f"opShift{combo_tok}Real"
        mb.comment(f"--- {head} | {factor} | real ({real_source}) ---")
        mb.add(f"{prefix}Mean", fmt_dec(sum((r["mean_shift"] for r in rows), ZERO) / FOUR, 3, signed=True))
        mb.add(
            f"{prefix}Median",
            fmt_dec(sum((r["median_shift"] for r in rows), ZERO) / FOUR, 3, signed=True),
        )
        mb.add_rate(f"{prefix}FracPos", sum((r["frac_positive_shift"] for r in rows), ZERO) / FOUR)
        mb.add_rate(
            f"{prefix}FlipRtoF",
            sum((Decimal(r["n_flip_real_to_fake"]) / Decimal(r["n_images"]) for r in rows), ZERO)
            / FOUR,
        )
        mb.add_rate(
            f"{prefix}FlipFtoR",
            sum((Decimal(r["n_flip_fake_to_real"]) / Decimal(r["n_images"]) for r in rows), ZERO)
            / FOUR,
        )
        mb.add_rate(
            f"{prefix}FlipTotal",
            sum((Decimal(r["n_flip_total"]) / Decimal(r["n_images"]) for r in rows), ZERO) / FOUR,
        )
        mb.add(f"{prefix}NFlipRtoF", fmt_int(sum(r["n_flip_real_to_fake"] for r in rows)))
        mb.add(f"{prefix}NFlipFtoR", fmt_int(sum(r["n_flip_fake_to_real"] for r in rows)))
        mb.add(f"{prefix}NFlipTotal", fmt_int(sum(r["n_flip_total"] for r in rows)))
        mb.add(f"{prefix}NTotal", fmt_int(sum(r["n_images"] for r in rows)))
        for group, gtok in GROUP_TOKENS.items():
            r = ss_records[(head, factor, "real", real_source, group)]
            mb.add(f"{prefix}{gtok}Mean", fmt_dec(r["mean_shift"], 3, signed=True))
            mb.add_rate(
                f"{prefix}{gtok}FlipRtoF",
                Decimal(r["n_flip_real_to_fake"]) / Decimal(r["n_images"]),
            )
    mb.blank()

    # Section 5: Score shifts and decision flips (fake side, all 6 head x factor combos)
    mb.comment("=== 5. Score shifts and decision flips (fake side, all 6 head x factor combos) ===")
    for head, factor in EXPECTED_FAKE_COMBOS:
        combo_tok = f"{HEAD_TOKENS[head]}{FACTOR_TOKENS[factor]}"
        rows = [ss_records[(head, factor, "fake", "fake", g)] for g in (1, 2, 3, 4)]
        prefix = f"opShift{combo_tok}Fake"
        mb.comment(f"--- {head} | {factor} | fake (groups 1--4) ---")
        mb.add(f"{prefix}Mean", fmt_dec(sum((r["mean_shift"] for r in rows), ZERO) / FOUR, 3, signed=True))
        mb.add(
            f"{prefix}Median",
            fmt_dec(sum((r["median_shift"] for r in rows), ZERO) / FOUR, 3, signed=True),
        )
        mb.add_rate(f"{prefix}FracPos", sum((r["frac_positive_shift"] for r in rows), ZERO) / FOUR)
        mb.add_rate(
            f"{prefix}FlipRtoF",
            sum((Decimal(r["n_flip_real_to_fake"]) / Decimal(r["n_images"]) for r in rows), ZERO)
            / FOUR,
        )
        mb.add_rate(
            f"{prefix}FlipFtoR",
            sum((Decimal(r["n_flip_fake_to_real"]) / Decimal(r["n_images"]) for r in rows), ZERO)
            / FOUR,
        )
        mb.add_rate(
            f"{prefix}FlipTotal",
            sum((Decimal(r["n_flip_total"]) / Decimal(r["n_images"]) for r in rows), ZERO) / FOUR,
        )
        mb.add(f"{prefix}NFlipRtoF", fmt_int(sum(r["n_flip_real_to_fake"] for r in rows)))
        mb.add(f"{prefix}NFlipFtoR", fmt_int(sum(r["n_flip_fake_to_real"] for r in rows)))
        mb.add(f"{prefix}NFlipTotal", fmt_int(sum(r["n_flip_total"] for r in rows)))
        mb.add(f"{prefix}NTotal", fmt_int(sum(r["n_images"] for r in rows)))
        for group, gtok in GROUP_TOKENS.items():
            r = ss_records[(head, factor, "fake", "fake", group)]
            mb.add(f"{prefix}{gtok}Mean", fmt_dec(r["mean_shift"], 3, signed=True))
            mb.add_rate(
                f"{prefix}{gtok}FlipFtoR",
                Decimal(r["n_flip_fake_to_real"]) / Decimal(r["n_images"]),
            )

    return mb.render()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic LaTeX macros from canonical operating-point CSVs."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/swap"),
        help="Directory containing operating_cells.csv, thresholds.csv, score_shifts.csv.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("paper/numbers/operating.tex"),
        help="Output LaTeX macro file path.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that --out matches the deterministic output without modifying it.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    generated = generate_operating_tex(args.results_dir)

    if args.check:
        if not args.out.is_file():
            print(f"ERROR: target macro file does not exist: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_bytes()
        expected = generated.encode("utf-8")
        if existing != expected:
            diff = difflib.unified_diff(
                existing.decode("utf-8", errors="replace").splitlines(keepends=True),
                generated.splitlines(keepends=True),
                fromfile=str(args.out),
                tofile="<generated>",
                n=2,
            )
            diff_text = "".join(list(diff)[:80])
            print(
                f"ERROR: {args.out} is out of date. Re-run scripts/operating_macros.py.\n{diff_text}",
                file=sys.stderr,
            )
            return 1
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        f.write(generated.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
