"""Render the exploratory results (docs/ADDENDUM_20261207.md) as TeX macros; never fit or score anything.

Reads results/explore/<run>/{quantities,rates_mean}.csv and writes paper/numbers/explore.tex plus
paper/numbers/explore_provenance.json (input hashes, selectors, unrounded values).

  .venv/bin/python scripts/paper_explore_numbers.py          # write
  .venv/bin/python scripts/paper_explore_numbers.py --check  # verify the committed files are current

Macro names: \\Ex<System><Head><Quantity>... with words instead of digits (TeX names are letters only).
AUROC-type values have 3 decimals, rates are percentages with 1 decimal, intervals are 95% bootstrap.
Runs that are not present yet are skipped, so the file can be regenerated as results arrive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/explore"
OUT_TEX = ROOT / "paper/numbers/explore.tex"
OUT_JSON = ROOT / "paper/numbers/explore_provenance.json"

SYSTEMS = {  # macro word -> (run directory, fake population of its main swap rows)
    "DinoB": "dinov3_vitb16_full",
    "ClipL": "clip_vitl14",
    "DinoTwoL": "dinov2_vitl14",
    "DinoThreeL": "dinov3_vitl16",
    "Npr": "npr",
    "Univfd": "univfd",
    "Sp": "sp_dinov3lin",
    "DinoBSdxl": "dinov3_vitb16_sdxl",
    "ClipLSdxl": "clip_vitl14_sdxl",
    "DinoTwoLSdxl": "dinov2_vitl14_sdxl",
    "DinoThreeLSdxl": "dinov3_vitl16_sdxl",
}
HEADS = {"orig_head": "Orig", "detector": "Orig", "w90": "WNinety", "w70": "WSeventy", "w50": "WFifty",
         "w30": "WThirty", "w10": "WTen", "joint_balanced": "Joint", "canon_orig": "Canon",
         "canon_joint": "CanonJoint"}
FACTORS = {"size": "Size", "jpeg": "Jpeg"}
REALS = {"ffhq": "Ffhq", "imdb_wiki": "Imdb"}
POPS = {"aiface4": "Fake", "sdxl_turbo": "Sdxl", "ffhq": "Ffhq", "imdb_wiki": "Imdb"}
PATHS = {"png244": "Native", "jpeg244": "JpegNinetyFive", "png112": "Half", "jpegq100": "JpegHundred",
         "jpegq90": "JpegNinety", "jpegq80": "JpegEighty", "jpegq70": "JpegSeventy", "jpegq60": "JpegSixty",
         "jpegq50": "JpegFifty", "webpq90": "WebpNinety", "webpq75": "WebpSeventyFive", "webpq50": "WebpFifty",
         "png64": "SixtyFour", "png96": "NinetySix", "png160": "OneSixty", "png200": "TwoHundred",
         "png112_jpegq75": "HalfJpegSeventyFive", "png160_jpegq85": "OneSixtyJpegEightyFive",
         "worst": "Worst", "worst_per_source": "WorstPerSource", "any_first_18": "AnyPath",
         "size": "Size", "jpeg": "Jpeg"}
PATH_LABELS = {"png244": "PNG 244", "jpeg244": "JPEG 95", "png112": "112\\,px", "jpegq100": "JPEG 100",
               "jpegq90": "JPEG 90", "jpegq80": "JPEG 80", "jpegq70": "JPEG 70", "jpegq60": "JPEG 60",
               "jpegq50": "JPEG 50", "webpq90": "WebP 90", "webpq75": "WebP 75", "webpq50": "WebP 50",
               "png64": "64\\,px", "png96": "96\\,px", "png160": "160\\,px", "png200": "200\\,px",
               "png112_jpegq75": "112\\,px+JPEG 75", "png160_jpegq85": "160\\,px+JPEG 85"}
METRICS = {"apcer": "Apcer", "bpcer": "Bpcer", "flip_to_accept": "FlipAccept", "any_accept": "AnyAccept",
           "to_fake": "ToFake", "to_real": "ToReal", "shift_mean": "Shift",
           "evade_given_both_detected": "Evade"}


def tex_value(value: str) -> str:
    out = re.sub(r"(?<![\w])-(?=\d)", r"\\ensuremath{-}", value)
    return f"\\mbox{{{out}}}" if value.startswith("[") else out


def generate() -> tuple[str, dict]:
    macros: dict[str, str] = {}
    evidence: dict[str, dict] = {}
    inputs: dict[str, str] = {}

    def read(path: Path) -> pd.DataFrame:
        rel = str(path.relative_to(ROOT))
        inputs[rel] = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        return pd.read_csv(path)

    def add(name: str, text: str, source: dict) -> None:
        if name in macros or not name.isascii() or not name.isalpha():
            raise ValueError(f"duplicate or invalid macro {name}")
        macros[name] = tex_value(text)
        evidence[name] = source

    def three(x: float) -> str:
        return f"{x:.3f}"

    def signed(x: float) -> str:
        return f"{x:+.3f}"

    def pct(x: float, sign: bool = False) -> str:
        return f"{100 * x:+.1f}" if sign else f"{100 * x:.1f}\\%"  # signed values are percentage points

    def interval(lo: float, hi: float, fmt) -> str:
        return f"[{fmt(lo)}, {fmt(hi)}]"

    for word, run in SYSTEMS.items():
        qpath, rpath = RESULTS / run / "quantities.csv", RESULTS / run / "rates_mean.csv"
        if not qpath.exists():
            continue
        q = read(qpath).drop_duplicates()
        mean = q[q.fold_group == 0]
        for row in mean.itertuples(index=False):
            if row.quantity not in ("swap_gap", "matched_mean", "real_side", "D") or row.head not in (*HEADS, "w90-w10"):
                continue
            head = "D" if row.head == "w90-w10" else HEADS[row.head]
            fake = "" if row.fake == "aiface4" else "Sdxl"
            qword = {"swap_gap": "Gap", "matched_mean": "Matched", "real_side": "RealSide", "D": ""}[row.quantity]
            name = f"Ex{word}{head}{FACTORS[row.factor]}{REALS[row.real_source]}{fake}{qword}"
            src = dict(file=str(qpath.relative_to(ROOT)), head=row.head, factor=row.factor,
                       real_source=row.real_source, fake=row.fake, quantity=row.quantity, estimate=row.estimate)
            add(name, three(row.estimate), src)
            if row.quantity != "matched_mean":
                add(name + "CI", interval(row.ci95_low, row.ci95_high, three), src | dict(ci95=[row.ci95_low, row.ci95_high]))
        # pre-specified reversal rule: mean signs with CIs excluding 0, and >= 3/4 groups with G10 < 0 < G90
        per = q[(q.fold_group != 0) & (q.quantity == "swap_gap") & (q.factor == "size") & (q.fake == "aiface4")]
        for rs, rword in REALS.items():
            g90 = per[(per["head"] == "w90") & (per.real_source == rs)].set_index("fold_group").estimate
            g10 = per[(per["head"] == "w10") & (per.real_source == rs)].set_index("fold_group").estimate
            if len(g90) == 4 and len(g10) == 4:
                n = int(((g10 < 0) & (g90 > 0)).sum())
                m90 = mean[(mean["head"] == "w90") & (mean.factor == "size") & (mean.real_source == rs)
                           & (mean.quantity == "swap_gap") & (mean.fake == "aiface4")].iloc[0]
                m10 = mean[(mean["head"] == "w10") & (mean.factor == "size") & (mean.real_source == rs)
                           & (mean.quantity == "swap_gap") & (mean.fake == "aiface4")].iloc[0]
                ok = m10.ci95_high < 0 < m90.ci95_low and n >= 3
                src = dict(file=str(qpath.relative_to(ROOT)), groups_reversed=n, mean_w90=m90.estimate, mean_w10=m10.estimate)
                add(f"Ex{word}Reversed{rword}Groups", str(n), src)
                add(f"Ex{word}Reversed{rword}", "yes" if ok else "no", src | dict(rule_met=ok))
        if not rpath.exists():
            continue
        r = read(rpath)
        for row in r.itertuples(index=False):
            head_raw = row.head
            diff = head_raw.endswith("-orig_head")
            base = head_raw[: -len("-orig_head")] if diff else head_raw
            if base not in HEADS or row.metric not in METRICS or row.path not in PATHS or row.pop not in POPS:
                continue
            if row.metric == "any_accept" and row.path != "any_first_18":
                continue
            name = f"Ex{word}{HEADS[base]}{'Diff' if diff else ''}{POPS[row.pop]}{METRICS[row.metric]}{PATHS[row.path]}"
            src = dict(file=str(rpath.relative_to(ROOT)), head=head_raw, pop=row.pop, metric=row.metric,
                       path=row.path, estimate=row.estimate)
            if row.metric == "shift_mean":
                fmt = signed
            else:
                fmt = (lambda x: pct(x, sign=True)) if diff else pct
            add(name, fmt(row.estimate), src)
            if row.path == "worst" and isinstance(row.worst_path, str) and row.worst_path in PATH_LABELS:
                add(name + "Path", PATH_LABELS[row.worst_path], src | dict(worst_path=row.worst_path))
            if diff and row.metric != "shift_mean":  # magnitude, for sentences that already say the direction
                add(name + "Abs", f"{abs(100 * row.estimate):.1f}", src)
            if pd.notna(row.ci95_low):
                add(name + "CI", interval(row.ci95_low, row.ci95_high, fmt), src | dict(ci95=[row.ci95_low, row.ci95_high]))
        # adaptive evaluation: the head's and the original head's evasion on the same subset
        for row in r[(r.metric == "evade_given_both_detected") & r["head"].str.endswith("-orig_head")].itertuples(index=False):
            base = row.head[: -len("-orig_head")]
            if base in HEADS:
                src = dict(file=str(rpath.relative_to(ROOT)), head=row.head, pop=row.pop, path=row.path, estimate=row.estimate)
                name = f"Ex{word}{HEADS[base]}Diff{POPS[row.pop]}Evade"
                add(name, pct(row.estimate, sign=True), src)
                add(name + "Abs", f"{abs(100 * row.estimate):.1f}", src)
                add(name + "CI", interval(row.ci95_low, row.ci95_high, lambda x: pct(x, sign=True)), src)
        # evasion of each head and of the original head on the same subset (fakes both heads catch at png244)
        for row in r[(r.metric == "evade_given_both_detected") & ~r["head"].str.endswith("-orig_head")].itertuples(index=False):
            other = row.path[len("vs:"):]
            if other not in HEADS:
                continue
            who = "OrigOn" if row.head.startswith("orig_head|") else ""
            src = dict(file=str(rpath.relative_to(ROOT)), head=row.head, pop=row.pop, path=row.path, estimate=row.estimate)
            name = f"Ex{word}{HEADS[other]}{who}{POPS[row.pop]}EvadeRate"
            add(name, pct(row.estimate), src)
            add(name + "CI", interval(row.ci95_low, row.ci95_high, pct), src)
        apath = RESULTS / run / "path_auroc.csv"
        if apath.exists():
            for row in read(apath).itertuples(index=False):
                if row.head not in HEADS or row.path not in PATHS:
                    continue
                name = f"Ex{word}{HEADS[row.head]}{REALS[row.real_source]}Auroc{PATHS[row.path]}"
                src = dict(file=str(apath.relative_to(ROOT)), head=row.head, path=row.path, real_source=row.real_source,
                           estimate=row.auroc)
                add(name, three(row.auroc), src)
                add(name + "CI", interval(row.ci95_low, row.ci95_high, three), src)
                if pd.notna(getattr(row, "diff_vs_orig", float("nan"))):
                    add(name + "Diff", signed(row.diff_vs_orig), src | dict(diff=row.diff_vs_orig))
                    add(name + "DiffCI", interval(row.diff_ci95_low, row.diff_ci95_high, signed), src)
    rates = sorted(n for n in macros)
    lines = ["% Generated by scripts/paper_explore_numbers.py from results/explore; do not edit by hand.",
             "% Exploratory analyses of docs/ADDENDUM_20261207.md. Intervals: 95% cluster bootstrap, 2,000 draws."]
    lines += [f"% input {k} sha256 {v}" for k, v in sorted(inputs.items())]
    lines += [f"\\newcommand{{\\{n}}}{{{macros[n]}}}" for n in rates]
    return "\n".join(lines) + "\n", {"inputs": inputs, "macros": evidence}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tex, prov = generate()
    prov_text = json.dumps(prov, indent=1, sort_keys=True, default=float) + "\n"
    if args.check:
        ok = OUT_TEX.read_text() == tex and OUT_JSON.read_text() == prov_text
        print("explore numbers up to date" if ok else "explore numbers are stale")
        raise SystemExit(0 if ok else 1)
    OUT_TEX.write_text(tex)
    OUT_JSON.write_text(prov_text)
    print(f"wrote {tex.count(chr(92) + 'newcommand')} macros to {OUT_TEX.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
