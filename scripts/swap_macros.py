"""Generate Linh's numeric TeX assets from saved official aggregate statistics.

No model, score, bootstrap, decision or interval is recomputed. Input digests use
LF canonicalization so Windows Git checkouts yield the same presentation assets.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORE_SHA = "019645d7f2fadb9f5f531324a7c9a18806794126bdaecd7ba7ae4a9a6243539e"
# Canonical report of the already completed, approved official statistics run.
REPORT_SHA = "cb81321b1837cd2ccfb35cd66e6a65f0fa078cfb1df257ac9755476202a1c5ce"
HEADS = {"orig_head": "Orig", "fourier": "Fourier", "link_head": "Link", "balanced_head": "Balanced"}
FACTORS = {"jpeg": "Jpeg", "size": "Size"}
REALS = {"ffhq": "Ffhq", "imdb_wiki": "Imdb"}
CELLS = {"same_R": "SameR", "same_F": "SameF", "benchmark": "Bench", "reversed": "Rev"}
GROUPS = {0: "", 1: "GroupOne", 2: "GroupTwo", 3: "GroupThree", 4: "GroupFour"}
SOURCES = {1: "commercial_tools", 2: "stylegan3", 3: "StableDiffusion1.5", 4: "StableDiffusion_Inpainting"}
QUANTITIES = {"swap_gap": "SwapGap", "real_side": "RealSide", "real_side_yF": "RealSideAtFake",
              "real_side_yR": "RealSideAtReal", "fake_side_xR": "FakeSideAtReal", "fake_side_xF": "FakeSideAtFake"}
INTERVENTIONS = {"sensitivity_reduction": "Reduction", "detection_retention": "Retention"}
PANELS = [(h, f, r) for h in HEADS for f in FACTORS for r in REALS
          if f == "size" or (h in ("orig_head", "fourier") and r == "ffhq")]
CELL_FIELDS = "head factor cell fake_source real_source fold_group auroc ci_low ci_high n_real n_fake".split()
QUANTITY_FIELDS = "head factor real_source quantity fold_group estimate ci95_low ci95_high ci90_low ci90_high n_groups n_positive n_negative decision".split()
DECISIONS = {"relies", "reverse", "small_net_difference", "descriptive_small_net_difference", "descriptive",
             "inconclusive", "reduced", "retained", "dependence_removed", "not_demonstrated"}



def tex_value(value: str) -> str:
    """Typeset a rendered number for text mode: true minus signs, unbreakable intervals."""
    out = re.sub(r"(?<![\\w])-(?=\d)", r"\\ensuremath{-}", value)
    return f"\\mbox{{{out}}}" if value.startswith("[") else out

def lf_bytes(path: Path) -> bytes:
    return path.read_bytes().replace(b"\r\n", b"\n")


def decimal(value: str) -> Decimal:
    try:
        result = Decimal(value)
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError(f"invalid numeric value: {value!r}") from None
    if not result.is_finite():
        raise ValueError(f"non-finite numeric value: {value!r}")
    return result


def format_number(value: str) -> str:
    rounded = decimal(value).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)
    return "0.000" if rounded == 0 else format(rounded, ".3f")


def integer(value: str, *, minimum: int = 0) -> int:
    if not isinstance(value, str) or not re.fullmatch(r"\d+", value) or int(value) < minimum:
        raise ValueError(f"invalid integer count: {value!r}")
    return int(value)


def validate_rows(rows: list[dict], *, kind: str, groups: list[int]) -> None:
    if kind == "cells":
        keys = ["head", "factor", "real_source", "fold_group", "cell"]
        expected = {(h, f, r, str(g), c) for h, f, r in PANELS for g in groups for c in CELLS}
    elif kind == "effects":
        keys = ["head", "factor", "real_source", "fold_group", "quantity"]
        expected = {(h, f, r, str(g), q) for h, f, r in PANELS for g in [*groups, 0] for q in QUANTITIES}
    else:
        keys = ["real_source", "fold_group", "quantity"]
        expected = {(r, str(g), q) for r in REALS for g in [*groups, 0] for q in INTERVENTIONS}
    actual = [tuple(row[k] for k in keys) for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError(f"{kind}: incomplete, duplicate or unexpected population keys")
    for row in rows:
        group = integer(row["fold_group"])
        if kind == "cells":
            if row["fake_source"] != SOURCES[group]:
                raise ValueError("fake source does not match its registered group")
            lo, point, hi = (decimal(row[k]) for k in ("ci_low", "auroc", "ci_high"))
            if not (0 <= lo <= hi <= 1 and 0 <= point <= 1):
                raise ValueError("invalid saved cell AUROC or interval")
            integer(row["n_real"], minimum=1)
            integer(row["n_fake"], minimum=1)
        else:
            lo95, hi95, lo90, hi90 = (decimal(row[k]) for k in ("ci95_low", "ci95_high", "ci90_low", "ci90_high"))
            if not (-1 <= lo95 <= lo90 <= hi90 <= hi95 <= 1 and -1 <= decimal(row["estimate"]) <= 1):
                raise ValueError("invalid or non-nested saved effect intervals")
            n = integer(row["n_groups"], minimum=1)
            if n != (len(groups) if group == 0 else 1):
                raise ValueError("wrong number of groups in saved summary")
            if integer(row["n_positive"]) + integer(row["n_negative"]) > n:
                raise ValueError("sign counts exceed the number of groups")
            if row["decision"] not in DECISIONS:
                raise ValueError("unexpected saved official decision label")


def generate(root: Path = ROOT) -> dict[str, str]:
    base = root / "results/swap"
    report_path = base / "stats_report.json"
    report_data = lf_bytes(report_path)
    report = json.loads(report_data)
    if not isinstance(report, dict):
        raise ValueError("official statistics report must be a JSON object")
    if not isinstance(report.get("inputs"), dict) or not isinstance(report.get("outputs"), dict):
        raise ValueError("official report inputs and outputs must be JSON objects")
    if not isinstance(report["inputs"].get("scores.csv"), dict):
        raise ValueError("official source score record must be a JSON object")
    if (report.get("mode") != "official" or report.get("head_set") != "main"
            or report.get("step_two_locked") is not True or report.get("synthetic_only") is not False
            or report.get("replicates") != 2000 or report.get("seed") != 2026
            or report.get("groups") != [1, 2, 3, 4] or report.get("shared_ffhq_draw") is not True
            or report.get("inputs", {}).get("scores.csv", {}).get("sha256") != SCORE_SHA):
        raise ValueError("expected registered official main statistics and source score hash")
    inputs = {"results/swap/stats_report.json": hashlib.sha256(report_data).hexdigest()}
    macros: dict[str, dict] = {}
    evidence: dict[str, dict] = {}

    def add(name: str, value: str, row_key: str, columns: list[str]) -> None:
        if not re.fullmatch(r"swap[A-Za-z]+", name) or name in macros:
            raise ValueError(f"invalid or duplicate macro name: {name}")
        macros[name] = {"row": row_key, "columns": columns, "rendered": value}

    for sensitivity in (False, True):
        ending = "_sensitivity" if sensitivity else ""
        prefix = "swapSensitivity" if sensitivity else "swap"
        groups = [1, 2, 3] if sensitivity else [1, 2, 3, 4]
        for kind, stem in (("cells", "stats_cells"), ("effects", "swap_quantities"), ("intervention", "intervention_quantities")):
            name = stem + ending + ".csv"
            relative = "results/swap/" + name
            data = lf_bytes(base / name)
            digest = hashlib.sha256(data).hexdigest()
            record = report["outputs"].get(name)
            if not isinstance(record, dict):
                raise ValueError(f"official output record must be a JSON object: {name}")
            if digest != record.get("sha256"):
                raise ValueError(f"saved CSV SHA-256 checksum mismatch: {name}")
            inputs[relative] = digest
            reader = csv.DictReader(io.StringIO(data.decode("utf-8")))
            fields = CELL_FIELDS if kind == "cells" else QUANTITY_FIELDS if kind == "effects" else QUANTITY_FIELDS[2:]
            # Intervention has real_source followed by quantity, group, and the same numeric columns.
            if reader.fieldnames != fields:
                raise ValueError(f"unexpected CSV schema: {name}")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ValueError(f"CSV row width differs from its header: {name}")
            if len(rows) != record.get("rows"):
                raise ValueError(f"saved CSV row count mismatch: {name}")
            validate_rows(rows, kind=kind, groups=groups)
            for row in rows:
                group = int(row["fold_group"])
                if kind == "intervention":
                    selector_keys = ["real_source", "quantity", "fold_group"]
                    macro_stem = prefix + "Intervention" + REALS[row["real_source"]] + GROUPS[group]
                    quantity = INTERVENTIONS[row["quantity"]]
                else:
                    selector_keys = ["head", "factor", "real_source", "fold_group"] + (["cell", "fake_source"] if kind == "cells" else ["quantity"])
                    macro_stem = prefix + HEADS[row["head"]] + FACTORS[row["factor"]] + REALS[row["real_source"]] + GROUPS[group]
                    quantity = "" if kind == "cells" else QUANTITIES[row["quantity"]]
                selector = {k: row[k] for k in selector_keys}
                row_key = "/".join(["sensitivity" if sensitivity else "main", kind, *selector.values()])
                evidence[row_key] = {"file": relative, "selector": selector, "values": row}
                if kind == "cells":
                    cell = CELLS[row["cell"]]
                    add(macro_stem + "Auroc" + cell, format_number(row["auroc"]), row_key, ["auroc"])
                    ci = f"[{format_number(row['ci_low'])}, {format_number(row['ci_high'])}]"
                    add(macro_stem + "Auroc" + cell + "CI", ci, row_key, ["ci_low", "ci_high"])
                    for count, field in (("NReal", "n_real"), ("NFake", "n_fake")):
                        value = f"{integer(row[field]):,}".replace(",", "{,}")
                        add(macro_stem + count + cell, value, row_key, [field])
                else:
                    macro_stem += quantity
                    add(macro_stem, format_number(row["estimate"]), row_key, ["estimate"])
                    for level, suffix in ((95, "CI"), (90, "NinetyCI")):
                        columns = [f"ci{level}_low", f"ci{level}_high"]
                        add(macro_stem + suffix, f"[{format_number(row[columns[0]])}, {format_number(row[columns[1]])}]", row_key, columns)
                    if group == 0:
                        for suffix, field in (("PositiveGroups", "n_positive"), ("NegativeGroups", "n_negative"), ("GroupCount", "n_groups")):
                            add(macro_stem + suffix, str(integer(row[field])), row_key, [field])

    # Bind formatting to the approved population, interval scope, code and inputs.
    # Validate table semantics first so malformed inputs still get specific errors.
    if hashlib.sha256(report_data).hexdigest() != REPORT_SHA:
        raise ValueError("canonical official report changed; verify the run and analysis scope")
    existing = set()
    for path in sorted((root / "paper/numbers").glob("*.tex")):
        if path.name != "swap.tex":
            matches = re.findall(r"\\(?:newcommand|renewcommand|providecommand)\*?\s*(?:\{\\([A-Za-z]+)\}|\\([A-Za-z]+))", path.read_text(encoding="utf-8"))
            existing.update(a or b for a, b in matches)
    collisions = existing & macros.keys()
    if collisions:
        raise ValueError("macro name collision with existing author assets: " + ", ".join(sorted(collisions)))
    header = ("% Generated by scripts/swap_macros.py; do not edit by hand.\n"
              "% Presentation only: saved estimates and paired intervals, no analysis rerun.\n"
              "% Decimal ROUND_HALF_EVEN; 3 decimal places; group means use saved group 0 rows.\n")
    tex = header + "".join(f"\\newcommand{{\\{name}}}{{{tex_value(record['rendered'])}}}\n" for name, record in sorted(macros.items()))
    provenance = {"schema_version": 1, "source_scores_sha256": SCORE_SHA,
                  "hash_encoding": "SHA-256 with CRLF normalized to LF", "inputs_sha256": inputs,
                  "generator_sha256": hashlib.sha256(lf_bytes(Path(__file__))).hexdigest(),
                  "rows": evidence, "macros": macros,
                  "note": "Formatting only. Saved estimates, paired intervals and labels are never recomputed."}
    return {"swap.tex": tex, "swap_provenance.json": json.dumps(provenance, sort_keys=True, indent=2) + "\n"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = args.out_dir or args.root / "paper/numbers"
    try:
        outputs = generate(args.root)
        stale = []
        for name, content in outputs.items():
            path = out / name
            if args.check:
                if not path.is_file() or lf_bytes(path) != content.encode("utf-8"):
                    stale.append(name)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8", newline="\n")
        print(json.dumps({"status": "stale" if stale else "ok", "mode": "check" if args.check else "write",
                          "outputs": [str(out / name) for name in outputs], "stale": stale}))
        return 1 if stale else 0
    except (ValueError, OSError, KeyError, InvalidOperation) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
