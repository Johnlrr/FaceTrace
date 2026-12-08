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
    # addendum 08/12 section 6: separate runs with the aligned PixArt-Sigma faces; only their PixArt rows are used
    "DinoBExt": "dinov3_vitb16_full_ext",
    "ClipLExt": "clip_vitl14_ext",
    "DinoTwoLExt": "dinov2_vitl14_ext",
    "DinoThreeLExt": "dinov3_vitl16_ext",
    "NprExt": "npr_ext",
    "UnivfdExt": "univfd_ext",
    "SpExt": "sp_dinov3lin_ext",
}
EXT_POPS = {"pixart_sigma_aligned"}
HEADS = {"orig_head": "Orig", "detector": "Orig", "w90": "WNinety", "w70": "WSeventy", "w50": "WFifty",
         "w30": "WThirty", "w10": "WTen", "joint_balanced": "Joint", "canon_orig": "Canon",
         "canon_joint": "CanonJoint", "canon224_orig": "CanonLarge", "canon224_joint": "CanonLargeJoint"}
RULES = {"q90": "QNinety", "q99": "QNinetyNine", "pooled": "Pooled", "ffhqdev": "FfhqDev"}  # alternative thresholds
NUMBERS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
           "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen"]
FACTORS = {"size": "Size", "jpeg": "Jpeg"}
REALS = {"ffhq": "Ffhq", "imdb_wiki": "Imdb"}
POPS = {"aiface4": "Fake", "sdxl_turbo": "Sdxl", "ffhq": "Ffhq", "imdb_wiki": "Imdb",
        "sdxl_turbo_aligned": "SdxlAligned", "pixart_sigma_aligned": "Pixart"}
PATHS = {"png244": "Native", "jpeg244": "JpegNinetyFive", "png112": "Half", "jpegq100": "JpegHundred",
         "jpegq90": "JpegNinety", "jpegq80": "JpegEighty", "jpegq70": "JpegSeventy", "jpegq60": "JpegSixty",
         "jpegq50": "JpegFifty", "webpq90": "WebpNinety", "webpq75": "WebpSeventyFive", "webpq50": "WebpFifty",
         "png64": "SixtyFour", "png96": "NinetySix", "png160": "OneSixty", "png200": "TwoHundred",
         "png112_jpegq75": "HalfJpegSeventyFive", "png160_jpegq85": "OneSixtyJpegEightyFive",
         "worst": "Worst", "worst_per_source": "WorstPerSource", "any_first_18": "AnyPath",
         "any_first_2": "TwoTries", "size": "Size", "jpeg": "Jpeg", "worst_mild": "WorstMild",
         "worst_per_source_mild": "WorstPerSourceMild", "any_mild": "AnyMild",
         **{f"order_{k}": f"Order{NUMBERS[k]}" for k in range(1, 19)}}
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
        ext_run = word.endswith("Ext")
        if ext_run:
            q = q[q.fake.isin(EXT_POPS)]
        mean = q[q.fold_group == 0]
        for row in mean.itertuples(index=False):
            if row.quantity not in ("swap_gap", "matched_mean", "real_side", "D") or row.head not in (*HEADS, "w90-w10"):
                continue
            head = "D" if row.head == "w90-w10" else HEADS[row.head]
            fake = "" if row.fake == "aiface4" else POPS.get(row.fake, "Sdxl") if row.fake != "sdxl_turbo" else "Sdxl"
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
        if ext_run:
            r = r[r["pop"].isin(EXT_POPS)]
        tpath = RESULTS / run / "thresholds_alt.csv"
        full_dev = False  # the FFHQ-dev rule counts only if every development image was scored
        if tpath.exists():
            t = read(tpath)
            dev = t[t.rule == "ffhqdev"]
            full_dev = "n_images" in t and len(dev) > 0 and bool((dev.n_images == 300).all())
        for row in r.itertuples(index=False):
            head_raw, rule = (row.head.split("@") + [""])[:2]
            if rule == "ffhqdev" and not full_dev:
                continue
            base, _, ref = head_raw.partition("-")
            diff = bool(ref)
            if not ref:
                rword = ""
            elif ref == "orig_head":
                rword = "Diff"
            elif ref in HEADS and ref != "detector":
                rword = f"Minus{HEADS[ref]}"  # addendum 08/12 section 1: pairs of heads, shared draws
            else:
                rword = None
            if (base not in HEADS or rword is None or row.metric not in METRICS or row.path not in PATHS
                    or row.pop not in POPS or (rule and rule not in RULES)):
                continue
            if row.metric == "any_accept" and not (row.path in ("any_first_18", "any_first_2", "any_mild")
                                                   or row.path.startswith("order_")):
                continue  # any_first_2: the unchanged file, then JPEG 95 (the first two paths in run order)
            if row.metric == "evade_given_both_detected":
                continue  # handled below
            at = f"At{RULES[rule]}" if rule else ""
            name = f"Ex{word}{HEADS[base]}{at}{rword}{POPS[row.pop]}{METRICS[row.metric]}{PATHS[row.path]}"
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
        for row in r[(r.metric == "evade_given_both_detected") & r["head"].str.contains("-")].itertuples(index=False):
            base, _, ref = row.head.partition("-")
            if base in HEADS and ref in HEADS and row.pop in POPS:
                rword = "Diff" if ref == "orig_head" else f"Minus{HEADS[ref]}"
                src = dict(file=str(rpath.relative_to(ROOT)), head=row.head, pop=row.pop, path=row.path, estimate=row.estimate)
                name = f"Ex{word}{HEADS[base]}{rword}{POPS[row.pop]}Evade"
                add(name, pct(row.estimate, sign=True), src)
                add(name + "Abs", f"{abs(100 * row.estimate):.1f}", src)
                add(name + "CI", interval(row.ci95_low, row.ci95_high, lambda x: pct(x, sign=True)), src)
        # evasion of each head and of the original head on the same subset (fakes both heads catch at png244)
        for row in r[(r.metric == "evade_given_both_detected") & ~r["head"].str.contains("-")].itertuples(index=False):
            other = row.path[len("vs:"):]
            if other not in HEADS or row.pop not in POPS:
                continue  # (rates against a reference other than the original head: only their differences are used)
            who = "OrigOn" if row.head.startswith("orig_head|") else ""
            src = dict(file=str(rpath.relative_to(ROOT)), head=row.head, pop=row.pop, path=row.path, estimate=row.estimate)
            name = f"Ex{word}{HEADS[other]}{who}{POPS[row.pop]}EvadeRate"
            add(name, pct(row.estimate), src)
            add(name + "CI", interval(row.ci95_low, row.ci95_high, pct), src)
        apath = RESULTS / run / "path_auroc.csv"
        if apath.exists():
            for row in read(apath).itertuples(index=False):
                fake = getattr(row, "fake", "aiface4")
                fake = "aiface4" if pd.isna(fake) else fake
                if ext_run and fake not in EXT_POPS:
                    continue
                if row.head not in HEADS or row.path not in PATHS or fake not in POPS:
                    continue
                fword = "" if fake == "aiface4" else POPS[fake]
                name = f"Ex{word}{HEADS[row.head]}{REALS[row.real_source]}{fword}Auroc{PATHS[row.path]}"
                src = dict(file=str(apath.relative_to(ROOT)), head=row.head, path=row.path, real_source=row.real_source,
                           estimate=row.auroc)
                add(name, three(row.auroc), src)
                add(name + "CI", interval(row.ci95_low, row.ci95_high, three), src)
                for col, suffix in (("orig", "Diff"), ("w90", "MinusWNinety")):
                    d = getattr(row, f"diff_vs_{col}", float("nan"))
                    if pd.isna(d):
                        continue
                    lo = getattr(row, f"diff_vs_{col}_ci95_low", None)  # 07/12 files: diff_ci95_low
                    hi = getattr(row, f"diff_vs_{col}_ci95_high", None)
                    if lo is None:
                        lo, hi = row.diff_ci95_low, row.diff_ci95_high
                    add(name + suffix, signed(d), src | dict(diff=d))
                    add(name + suffix + "CI", interval(lo, hi, signed), src)
    # Post hoc (added 08/12/2026 after every system had been scored; the paper labels these as post hoc).
    # Blind attacker: on each target system, the path with the highest mean rate over the other six systems,
    # so the target's own scores play no part in the choice; its interval is the saved one for that path.
    # Size gate: the worst shared path once the screener rejects files below 112 pixels (64 and 96 px).
    main_heads = {"DinoB": "orig_head", "DinoThreeL": "orig_head", "DinoTwoL": "orig_head", "ClipL": "orig_head",
                  "Npr": "detector", "Univfd": "detector", "Sp": "detector"}
    attacks = {("aiface4", "apcer"): "FakeApcer", ("imdb_wiki", "bpcer"): "ImdbBpcer"}
    below_gate = {"png64", "png96"}
    tables = {}
    for word, head in main_heads.items():
        rpath = RESULTS / SYSTEMS[word] / "rates_mean.csv"
        if rpath.exists():
            r = read(rpath)
            tables[word] = (rpath, r[(r["head"] == head) & r.path.isin(PATH_LABELS)])
    if len(tables) == len(main_heads):
        drops = []
        for (pop, metric), aword in attacks.items():
            subs = {w: t[(t["pop"] == pop) & (t.metric == metric)].set_index("path") for w, (_, t) in tables.items()}
            if any(s.index.duplicated().any() for s in subs.values()):
                raise ValueError(f"duplicate path rows for {pop}/{metric}")
            # IMDB-WIKI reals are stored as JPEG 95, so most runs skip re-encoding them as JPEG 95
            common = [q for q in PATH_LABELS if all(q in s.index for s in subs.values())]
            subs = {w: s.loc[common] for w, s in subs.items()}
            rate = pd.DataFrame({w: s.estimate for w, s in subs.items()})
            for word, sub in subs.items():
                rpath = tables[word][0]
                others = rate.drop(columns=word).mean(axis=1)
                blind = str(others.idxmax())
                row = sub.loc[blind]
                src = dict(file=str(rpath.relative_to(ROOT)), head=main_heads[word], pop=pop, metric=metric,
                           rule="path with the highest mean rate over the other six systems", path=blind,
                           paths_compared=common,
                           other_means={k: round(float(v), 6) for k, v in others.items()}, estimate=row.estimate)
                add(f"Ex{word}Blind{aword}", pct(row.estimate), src)
                add(f"Ex{word}Blind{aword}CI", interval(row.ci95_low, row.ci95_high, pct), src)
                add(f"Ex{word}Blind{aword}Path", PATH_LABELS[blind], src)
                gate = sub[~sub.index.isin(below_gate)]
                gpath = str(gate.estimate.idxmax())
                gsrc = dict(file=str(rpath.relative_to(ROOT)), head=main_heads[word], pop=pop, metric=metric,
                            rule="worst shared path among paths of at least 112 pixels", path=gpath,
                            estimate=gate.estimate.max(), worst_all_paths=sub.estimate.max())
                add(f"Ex{word}Gate{aword}", pct(gate.estimate.max()), gsrc)
                add(f"Ex{word}Gate{aword}Path", PATH_LABELS[gpath], gsrc)
                drops.append((sub.estimate.max() - gate.estimate.max(), word, aword))
        # post hoc (addendum 08/12 section 4): the least exposed system at each alternative threshold
        for rule, pop, metric, path, mword in (("q90", "imdb_wiki", "bpcer", "worst", "ImdbBpcerWorst"),
                                               ("q99", "aiface4", "any_accept", "any_first_18", "FakeAnyAcceptAnyPath")):
            vals = {}
            for word, (rpath, _) in tables.items():
                r = pd.read_csv(rpath)
                x = r[(r["head"] == f"{main_heads[word]}@{rule}") & (r["pop"] == pop) & (r.metric == metric) & (r.path == path)]
                if len(x) == 1:
                    vals[word] = float(x.estimate.iloc[0])
            if len(vals) == len(main_heads):
                low = min(vals, key=vals.get)
                add(f"ExMin{RULES[rule]}{mword}", pct(vals[low]), dict(rule=f"minimum over the seven systems at {rule}",
                                                                      system=low, values=vals))
        # post hoc (addendum 08/12 section 4): no threshold rule keeps both attacks low. For every system and
        # every rule available (primary 95th percentile, q90, q99, pooled variants, FFHQ-dev with all 300 images),
        # take the larger of adaptive laundering (18 paths) and worst shared-path IMDB-WIKI BPCER; report the
        # smallest such value over all systems and rules.
        pairs = {}
        for word, (rpath, _) in tables.items():
            r = pd.read_csv(rpath)
            for rule in ("", "q90", "q99", "pooled", "ffhqdev"):
                head = main_heads[word] + (f"@{rule}" if rule else "")
                if rule == "ffhqdev":
                    tp = rpath.parent / "thresholds_alt.csv"
                    t = pd.read_csv(tp) if tp.exists() else None
                    dev = t[t.rule == "ffhqdev"] if t is not None else None
                    if dev is None or "n_images" not in t or not len(dev) or not (dev.n_images == 300).all():
                        continue  # the FFHQ-dev rule counts only if every development image was scored
                a18 = r[(r["head"] == head) & (r["pop"] == "aiface4") & (r.metric == "any_accept") & (r.path == "any_first_18")]
                bw = r[(r["head"] == head) & (r["pop"] == "imdb_wiki") & (r.metric == "bpcer") & (r.path == "worst")]
                if len(a18) == 1 and len(bw) == 1:
                    pairs[f"{word}:{rule or 'q95'}"] = (float(a18.estimate.iloc[0]), float(bw.estimate.iloc[0]))
        if pairs:
            key = min(pairs, key=lambda k: max(pairs[k]))
            add("ExMinMaxAttackAnyRule", pct(max(pairs[key])),
                dict(rule="min over systems and threshold rules of max(adaptive APCER, worst IMDB-WIKI BPCER)",
                     argmin=key, pairs={k: [round(x, 6) for x in v] for k, v in pairs.items()}))
        # addendum 08/12 section 6: aligned PixArt-Sigma faces kept (crop inside the frame) out of those generated
        rj = RESULTS / "dinov3_vitb16_full_ext" / "result.json"
        if rj.exists():
            n = json.loads(rj.read_text()).get("external_images", {}).get("pixart_sigma_aligned")
            if n:
                inputs[str(rj.relative_to(ROOT))] = hashlib.sha256(rj.read_bytes()).hexdigest()
                add("ExPixartImages", f"{n:,}", dict(file=str(rj.relative_to(ROOT)), images=n))
        drop, word, aword = max(drops)
        add("ExGateMaxDrop", f"{100 * drop:.1f}", dict(rule="largest drop of a worst shared path under the 112-pixel gate",
                                                       system=word, attack=aword, drop=drop))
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
