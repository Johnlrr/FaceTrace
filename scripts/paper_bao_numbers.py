"""Render Bao's manuscript numbers from saved tables; never fit or score a detector.

Run from any directory: .venv/bin/python scripts/paper_bao_numbers.py
Use --check to verify committed outputs without writing them. The provenance JSON
records the input hashes, exact CSV selectors, and unrounded values behind macros.
Input hashes normalize CRLF to LF so Git checkouts reproduce the same provenance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SETTINGS = (
    ("Main", "AI-Face generator groups, imdb_wiki real", "AI-Face, IMDB-WIKI"),
    ("Balanced", "AI-Face format-balanced (imdb_wiki JPEG + FFHQ PNG)", "AI-Face, format-balanced"),
    ("Jpeg", "AI-Face JPEG-only design", "AI-Face, JPEG only"),
    ("DeepFakeFace", "DeepFakeFace", "DeepFakeFace"),
    ("Artifact", "ArtiFact", "ArtiFact"),
)



def tex_value(value: str) -> str:
    """Typeset a rendered number for text mode: true minus signs, unbreakable intervals."""
    out = re.sub(r"(?<![\\w])-(?=\d)", r"\\ensuremath{-}", value)
    return f"\\mbox{{{out}}}" if value.startswith("[") else out

def generate(root: Path) -> dict[str, str]:
    inputs: dict[str, str] = {}
    evidence: dict[str, dict] = {}
    macros: dict[str, str] = {}
    cache: dict[str, list[dict[str, str]]] = {}

    def rows(relative: str) -> list[dict[str, str]]:
        if relative not in cache:
            path = root / relative
            inputs[relative] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            with path.open(newline="", encoding="utf-8") as handle:
                cache[relative] = list(csv.DictReader(handle))
        return cache[relative]

    def one(relative: str, **selector: str) -> dict[str, str]:
        matches = [row for row in rows(relative)
                   if all(row.get(key) == value for key, value in selector.items())]
        if len(matches) != 1:
            raise ValueError(f"{relative}: expected one row for {selector}, got {len(matches)}")
        return matches[0]

    def add(name: str, value: str, source: dict) -> None:
        if name in macros or not name.isascii() or not name.isalpha():
            raise ValueError(f"Duplicate or invalid TeX macro name: {name}")
        macros[name] = value
        evidence[name] = {**source, "rendered": value}

    def number(name: str, value: str | float, source: dict) -> None:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name}: non-finite value")
        rendered = f"{value:.3f}"
        add(name, "0.000" if rendered == "-0.000" else rendered,
            {**source, "value": value})

    def quantity(name: str, relative: str, decision: str, **selector: str) -> None:
        selector = {"fold_group": "0", **selector}
        row = one(relative, **selector)
        if row["decision"] != decision:
            raise ValueError(f"{name}: manuscript expects {decision}, got {row['decision']}")
        expected_groups = 3 if "sensitivity" in relative else 4
        if int(row["n_groups"]) != expected_groups:
            raise ValueError(f"{name}: incorrect number of groups")
        source = {"file": relative, "selector": selector, "row": row}
        number(name, row["estimate"], {**source, "column": "estimate"})
        for level in (95, 90):
            low, high = (float(row[f"ci{level}_{bound}"]) for bound in ("low", "high"))
            if not (math.isfinite(low) and math.isfinite(high) and low <= high):
                raise ValueError(f"{name}: invalid {level}% interval")
            suffix = "CI" if level == 95 else "NinetyCI"
            add(name + suffix, f"[{low:.3f}, {high:.3f}]",
                {**source, "columns": [f"ci{level}_low", f"ci{level}_high"]})

    main = rows("manifests/aiface_main.csv")
    counts = Counter(row["label"] for row in main)
    for name, count, selection in (
        ("BaoMainImages", len(main), "all rows"),
        ("BaoRealImages", counts["0"], "label=0"),
        ("BaoFakeImages", counts["1"], "label=1"),
        ("BaoGeneratorCount", len({row["generator"] for row in main if row["label"] == "1"}), "distinct fake generators"),
        ("BaoPilotOverlap", len({row["image_id"] for row in main} &
                                {row["image_id"] for row in rows("manifests/aiface_pilot_v1.csv")}), "intersection by image_id with aiface_pilot_v1.csv"),
    ):
        add(name, f"{count:,}", {"file": "manifests/aiface_main.csv", "selection": selection, "value": count})
    for name, path in (("BaoFfhqPreregImages", "manifests/ffhq_prereg.csv"),
                       ("BaoFfhqDevImages", "manifests/ffhq_dev.csv")):
        count = len(rows(path))
        add(name, f"{count:,}", {"file": path, "selection": "all rows", "value": count})
    clean_sources = ("commercial_tools", "stylegan3", "StableDiffusion1.5", "StableDiffusion_Inpainting")
    for suffix, source_name in zip(("Commercial", "Stylegan", "Diffusion", "Inpainting"), clean_sources):
        count = sum(row["label"] == "1" and row["generator"] == source_name for row in main)
        add("Bao" + suffix + "Images", f"{count:,}",
            {"file": "manifests/aiface_main.csv", "selector": {"label": "1", "generator": source_name}, "value": count})

    for sensitivity in (False, True):
        ending = "_sensitivity" if sensitivity else ""
        prefix = "BaoSensitivity" if sensitivity else "Bao"
        swap = f"results/swap/swap_quantities{ending}.csv"
        for suffix, head, factor, real_source, measure, decision in (
            ("OrigJpegGap", "orig_head", "jpeg", "ffhq", "swap_gap", "relies"),
            ("OrigJpegReal", "orig_head", "jpeg", "ffhq", "real_side", "relies"),
            ("OrigSizeGap", "orig_head", "size", "ffhq", "swap_gap", "relies"),
            ("OrigSizeReal", "orig_head", "size", "ffhq", "real_side", "relies"),
            ("OrigSizeImdbGap", "orig_head", "size", "imdb_wiki", "swap_gap", "relies"),
            ("LinkSizeGap", "link_head", "size", "ffhq", "swap_gap", "descriptive"),
            ("BalancedSizeGap", "balanced_head", "size", "ffhq", "swap_gap", "descriptive"),
        ):
            quantity(prefix + suffix, swap, decision, head=head, factor=factor,
                     real_source=real_source, quantity=measure)
        for suffix, measure, decision in (
            ("FourierSizeGap", "swap_gap", "inconclusive" if sensitivity else "small_net_difference"),
            ("FourierSizeReal", "real_side", "inconclusive" if sensitivity else "reverse"),
        ):
            quantity(prefix + suffix, swap, decision, head="fourier", factor="size",
                     real_source="ffhq", quantity=measure)
        if not sensitivity:
            # Per-group Fourier resolution gaps (main analysis): the mean hides opposite signs.
            for group, word in zip((1, 2, 3, 4), ("One", "Two", "Three", "Four")):
                selector = {"head": "fourier", "factor": "size", "real_source": "ffhq",
                            "quantity": "swap_gap", "fold_group": str(group)}
                row = one(swap, **selector)
                number(prefix + "FourierSizeGapGroup" + word, row["estimate"],
                       {"file": swap, "selector": selector, "row": row, "column": "estimate"})
        intervention = f"results/swap/intervention_quantities{ending}.csv"
        if not sensitivity:
            # Group detail for detection retention (PREREGISTRATION section 8: report signs).
            selector = {"real_source": "ffhq", "quantity": "detection_retention", "fold_group": "0"}
            row = one(intervention, **selector)
            source = {"file": intervention, "selector": selector, "row": row}
            add(prefix + "RetentionPositive", row["n_positive"], {**source, "column": "n_positive"})
            add(prefix + "RetentionNegative", row["n_negative"], {**source, "column": "n_negative"})
            groups = [one(intervention, real_source="ffhq", quantity="detection_retention", fold_group=str(g))
                      for g in (1, 2, 3, 4)]
            low = min(groups, key=lambda r: float(r["estimate"]))
            number(prefix + "RetentionMinGroup", low["estimate"],
                   {"file": intervention, "selector": {"real_source": "ffhq", "quantity": "detection_retention",
                                                       "fold_group": low["fold_group"]},
                    "row": low, "column": "estimate"})
        for suffix, measure, decision in (("Reduction", "sensitivity_reduction", "reduced"),
                                          ("Retention", "detection_retention", "retained")):
            quantity(prefix + suffix, intervention, decision, real_source="ffhq", quantity=measure)
        local = f"results/local/stats/swap_quantities{ending}.csv"
        for suffix, factor, measure in (("JpegGap", "jpeg", "swap_gap"),
                                        ("SizeGap", "size", "swap_gap"),
                                        ("JpegReal", "jpeg", "real_side"),
                                        ("SizeReal", "size", "real_side")):
            quantity(prefix + "Local" + suffix, local, "exploratory", head="local_head",
                     factor=factor, real_source="ffhq", quantity=measure)

    audit_file = "results/audit/table1_metadata_baselines.csv"
    table = []
    baseline_names = {"extension": "Extension", "file_size": "Bytes",
                      "size_tree": "Size", "metadata_tree": "All"}
    for suffix, setting, label in AUDIT_SETTINGS:
        values = []
        source_counts = set()
        for baseline, baseline_suffix in baseline_names.items():
            selector = {"setting": setting, "baseline": baseline}
            row = one(audit_file, **selector)
            source_counts.add(int(row["test_generators"]))
            name = "BaoAudit" + suffix + baseline_suffix
            for name_ending, column in (("", "test_median_auroc"), ("Min", "test_min_auroc")):
                number(name + name_ending, row[column], {"file": audit_file, "selector": selector, "column": column})
            values.append("\\" + name + "{}")
        if len(source_counts) != 1:
            raise ValueError(f"{setting}: baseline source counts differ")
        name = "BaoAudit" + suffix + "Sources"
        add(name, str(source_counts.pop()), {"file": audit_file, "selector": {"setting": setting}, "column": "test_generators"})
        table.append(label + " (\\" + name + "{}) & " + " & ".join(values) + r" \\")
    main_tree = [row for row in rows("results/audit/metadata_baselines_main.csv")
                 if row["baseline"] == "metadata_tree" and row["split"] == "test" and row["generator"] != "ALL"]
    if len(main_tree) != len({row["generator"] for row in main_tree}) or len(main_tree) != 14:
        raise ValueError("Main audit must contain exactly one test row for each of 14 generators")
    perfect = sum(float(row["auroc"]) == 1 for row in main_tree)
    add("BaoAuditPerfectSources", str(perfect), {"file": "results/audit/metadata_baselines_main.csv", "selection": "metadata_tree, test, per-generator AUROC=1", "value": perfect})
    audit_rows = rows("results/audit/aiface_metadata_by_source.csv")
    total = sum(int(row["images"]) for row in audit_rows)
    add("BaoAuditImages", f"{total:,}", {"file": "results/audit/aiface_metadata_by_source.csv", "selection": "sum(images)", "value": total})

    header = "% Generated by scripts/paper_bao_numbers.py; do not edit by hand.\n"
    numbers = header + "".join(f"\\newcommand{{\\{name}}}{{{tex_value(value)}}}\n" for name, value in macros.items())
    table_tex = (header + "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
                 + "Setting (sources) & Extension & Bytes & Size & All \\\\\n\\midrule\n"
                 + "\n".join(table) + "\n\\bottomrule\n\\end{tabular}\n")
    provenance = {"inputs_sha256": inputs, "macros": evidence,
                  "table": {"file": audit_file, "statistic": "test_median_auroc", "rows": [s[1] for s in AUDIT_SETTINGS], "baselines": list(baseline_names)},
                  "note": "Presentation only: saved estimates and intervals are copied, never refitted or bootstrapped."}
    return {"bao.tex": numbers, "audit_rows.tex": table_tex,
            "bao_provenance.json": json.dumps(provenance, ensure_ascii=False, indent=2, sort_keys=True) + "\n"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    destination = args.out_dir or args.root / "paper/numbers"
    outputs = generate(args.root)
    stale = []
    for name, content in outputs.items():
        path = destination / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(str(path))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    print(json.dumps({"status": "stale" if stale else "ok", "mode": "check" if args.check else "write",
                      "outputs": [str(destination / name) for name in outputs], "stale": stale}))
    return int(bool(stale))


if __name__ == "__main__":
    raise SystemExit(main())
