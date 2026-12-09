"""Macros for the 9 December addendum (docs/ADDENDUM_20261209.md) and the review round of 09/12.

Writes paper/numbers/addendum.tex from saved outputs only (no new scores):

- a generator-level t-interval (3 df) over the four group reductions of the preregistered
  intervention (results/swap/intervention_quantities.csv);
- per system, from the saved per-unit rates (results/explore/<run>/rates.csv): the gain on detected
  fakes (share of fakes detected unprocessed that are accepted on another of the 18 paths, exact
  from the per-unit unprocessed APCER and 18-path success), the largest per-source rates, and the
  near-lossless JPEG 100 flip rate;
- if present, the path-augmented heads (results/explore/dinov3_vit{b,l}16_aug/rates_mean.csv);
- if present, the null set and unseen paths (results/explore/dinov3_vit{b,l}16_null/rates_mean.csv), macros Nu*.

  .venv/bin/python scripts/paper_addendum_numbers.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/numbers/addendum.tex"
SYSTEMS = {  # macro prefix: (run with AI-Face rates, run with SDXL-Turbo rates, head)
    "DinoB": ("dinov3_vitb16_full", "dinov3_vitb16_sdxl", "orig_head"),
    "DinoThreeL": ("dinov3_vitl16", "dinov3_vitl16_sdxl", "orig_head"),
    "DinoTwoL": ("dinov2_vitl14", "dinov2_vitl14_sdxl", "orig_head"),
    "ClipL": ("clip_vitl14", "clip_vitl14_sdxl", "orig_head"),
    "Npr": ("npr", "npr", "detector"),
    "Univfd": ("univfd", "univfd", "detector"),
    "Sp": ("sp_dinov3lin", "sp_dinov3lin", "detector"),
}
REAL_POPS = {"ffhq", "imdb_wiki"}
EXTERNAL = {"sdxl_turbo", "sdxl_turbo_aligned", "pixart_sigma_aligned"}


def pct(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def pp(x: float, sign: bool = True) -> str:
    if not sign:
        return f"{100 * abs(x):.1f}"
    return f"{100 * x:+.1f}".replace("-", "\\ensuremath{-}")  # same minus as numbers/explore.tex


def ci(lo: float, hi: float, fmt=pct) -> str:
    return f"\\mbox{{[{fmt(lo)}, {fmt(hi)}]}}"


def unit_table(run: str, head: str, pops: set[str] | None, external: str | None = None) -> pd.DataFrame:
    """Per (fold, pop) unit: unprocessed APCER, 18-path success, worst APCER over paths, JPEG 100 flip."""
    r = pd.read_csv(ROOT / "results/explore" / run / "rates.csv")
    r = r[r["head"] == head]
    keep = r["pop"].eq(external) if external else ~r["pop"].isin(REAL_POPS | EXTERNAL)
    r = r[keep]
    units = []
    for (fold, pop), u in r.groupby(["fold", "pop"]):
        def get(metric, path):
            hit = u[(u.metric == metric) & (u.path == path)].estimate
            return float(hit.iloc[0]) if len(hit) else np.nan
        apcer = u[u.metric == "apcer"]
        units.append(dict(fold=fold, pop=pop, png=get("apcer", "png244"), any=get("any_accept", "any_first_18"),
                          worst=float(apcer.estimate.max()), flip100=get("flip_to_accept", "jpegq100")))
    t = pd.DataFrame(units)
    t["gain"] = (t["any"] - t["png"]) / (1 - t["png"])
    return t


def main() -> int:
    macros: dict[str, str] = {}
    sources: dict[str, str] = {}

    # generator-level interval of the preregistered reduction
    q = pd.read_csv(ROOT / "results/swap/intervention_quantities.csv")
    g = q[(q.real_source == "ffhq") & (q.quantity == "sensitivity_reduction") & (q.fold_group.isin([1, 2, 3, 4]))]
    d = g.sort_values("fold_group").estimate.to_numpy()
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    macros["AdReductionGroupCI"] = f"\\mbox{{[{d.mean() - half:.2f}, {d.mean() + half:.2f}]}}"
    macros["AdReductionGroupMin"] = f"{d.min():.3f}"
    macros["AdReductionGroupMax"] = f"{d.max():.3f}"
    sources["AdReductionGroup*"] = "results/swap/intervention_quantities.csv (ffhq, sensitivity_reduction, groups 1-4)"

    # generator-level intervals of the preregistered swap gaps (original head, FFHQ reals)
    sq = pd.read_csv(ROOT / "results/swap/swap_quantities.csv")
    for factor, tag in (("size", "Size"), ("jpeg", "Jpeg")):
        g = sq[(sq["head"] == "orig_head") & (sq.factor == factor) & (sq.real_source == "ffhq")
               & (sq.quantity == "swap_gap") & sq.fold_group.isin([1, 2, 3, 4])]
        d = g.sort_values("fold_group").estimate.to_numpy()
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        lo, hi = d.mean() - half, d.mean() + half
        fmt = lambda x: f"{x:.2f}".replace("-", "\\ensuremath{-}")
        macros[f"Ad{tag}GapGroupCI"] = f"\\mbox{{[{fmt(lo)}, {fmt(hi)}]}}"
        macros[f"Ad{tag}GapGroupMin"] = f"{d.min():.3f}"
    sources["Ad*GapGroup*"] = "results/swap/swap_quantities.csv (orig_head, ffhq, swap_gap, groups 1-4)"

    for key, (run, sdxl_run, head) in SYSTEMS.items():
        t = unit_table(run, head, None)
        if len(t) != 4:
            raise ValueError(f"{run}: expected four AI-Face units, got {len(t)}")
        macros[f"Ad{key}FakeGain"] = pct(t.gain.mean())
        macros[f"Ad{key}FakeApcerNativeMaxSrc"] = pct(t.png.max())
        macros[f"Ad{key}FakeApcerNativeMaxSrcPop"] = str(t.loc[t.png.idxmax(), "pop"])
        macros[f"Ad{key}FakeApcerWorstMaxSrc"] = pct(t.worst.max())
        macros[f"Ad{key}FakeAnyMaxSrc"] = pct(t["any"].max())
        macros[f"Ad{key}FakeFlipJpegHundred"] = pct(t.flip100.mean())
        s = unit_table(sdxl_run, head, None, external="sdxl_turbo")
        if len(s):
            # backbones: one unit per fold head; the paper's SDXL rates are the mean over the four fold heads
            macros[f"Ad{key}SdxlGain"] = pct(s.gain.mean())
        sources[f"Ad{key}*"] = f"results/explore/{run}/rates.csv, results/explore/{sdxl_run}/rates.csv ({head})"

    # path-augmented heads, if the addendum runs are in
    for key, run in (("DinoB", "dinov3_vitb16_aug"), ("DinoThreeL", "dinov3_vitl16_aug")):
        path = ROOT / "results/explore" / run / "rates_mean.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path).set_index(["head", "pop", "metric", "path"])

        def put(name, head, pop, metric, kind, fmt="pct"):
            if (head, pop, metric, kind) not in m.index:
                return
            row = m.loc[(head, pop, metric, kind)]
            if fmt == "pct":
                macros[name] = pct(row.estimate)
                macros[name + "CI"] = ci(row.ci95_low, row.ci95_high)
            else:  # paired difference in points
                macros[name] = pp(row.estimate)
                macros[name + "Abs"] = pp(row.estimate, sign=False)
                macros[name + "CI"] = f"\\mbox{{[{pp(row.ci95_low)}, {pp(row.ci95_high)}]}}"

        for h, tag in (("aug18", "Aug"), ("orig_head", "Orig"), ("joint_balanced", "Joint"), ("aug18@pooled18", "AugAtPooled"),
                       ("orig_head@pooled18", "OrigAtPooled")):
            put(f"Ad{key}{tag}FakeApcerNative", h, "aiface4", "apcer", "png244")
            put(f"Ad{key}{tag}FakeApcerWorstPerSource", h, "aiface4", "apcer", "worst_per_source")
            put(f"Ad{key}{tag}FakeAny", h, "aiface4", "any_accept", "any_first_18")
            put(f"Ad{key}{tag}ImdbBpcerNative", h, "imdb_wiki", "bpcer", "png244")
            put(f"Ad{key}{tag}ImdbBpcerWorst", h, "imdb_wiki", "bpcer", "worst")
            put(f"Ad{key}{tag}FfhqBpcerWorst", h, "ffhq", "bpcer", "worst")
            put(f"Ad{key}{tag}FakeGain", h, "aiface4", "accept_given_detected", "any_first_18")
            for src, stag in (("sdxl_turbo", "Sdxl"), ("pixart_sigma_aligned", "Pixart")):
                put(f"Ad{key}{tag}{stag}Any", h, src, "any_accept", "any_first_18")
                put(f"Ad{key}{tag}{stag}ApcerNative", h, src, "apcer", "png244")
        for ref, rtag in (("orig_head", "Orig"), ("joint_balanced", "Joint"), ("w90", "WNinety")):
            pair = f"aug18-{ref}"
            put(f"Ad{key}AugMinus{rtag}FakeAny", pair, "aiface4", "any_accept", "any_first_18", fmt="pp")
            put(f"Ad{key}AugMinus{rtag}FakeApcerWorstPerSource", pair, "aiface4", "apcer", "worst_per_source", fmt="pp")
            put(f"Ad{key}AugMinus{rtag}FakeApcerNative", pair, "aiface4", "apcer", "png244", fmt="pp")
            put(f"Ad{key}AugMinus{rtag}ImdbBpcerWorst", pair, "imdb_wiki", "bpcer", "worst", fmt="pp")
            put(f"Ad{key}AugMinus{rtag}FfhqBpcerWorst", pair, "ffhq", "bpcer", "worst", fmt="pp")
            put(f"Ad{key}AugMinus{rtag}FakeGain", pair, "aiface4", "accept_given_detected", "any_first_18", fmt="pp")
            put(f"Ad{key}AugMinus{rtag}FfhqBpcerNative", pair, "ffhq", "bpcer", "png244", fmt="pp")
            for src, stag in (("sdxl_turbo", "Sdxl"), ("pixart_sigma_aligned", "Pixart")):
                put(f"Ad{key}AugMinus{rtag}{stag}Any", pair, src, "any_accept", "any_first_18", fmt="pp")
        ev = m.reset_index()
        ev = ev[(ev.metric == "evade_given_both_detected") & (ev["head"] == "aug18-orig_head")]
        for _, row in ev.iterrows():
            tag = {"aiface4": "Fake", "sdxl_turbo": "Sdxl", "pixart_sigma_aligned": "Pixart"}.get(row["pop"])
            if tag:
                macros[f"Ad{key}AugDiff{tag}Evade"] = pp(row.estimate)
                macros[f"Ad{key}AugDiff{tag}EvadeCI"] = f"\\mbox{{[{pp(row.ci95_low)}, {pp(row.ci95_high)}]}}"
        pa = ROOT / "results/explore" / run / "path_auroc.csv"
        if pa.exists():
            a = pd.read_csv(pa)
            a = a[(a.path == "jpeg244") & (a.real_source == "ffhq") & (a.fake == "aiface4")].set_index("head")
            for h, tag in (("aug18", "Aug"), ("orig_head", "Orig")):
                if h in a.index:
                    macros[f"Ad{key}{tag}FfhqAurocJpegNinetyFive"] = f"{a.loc[h, 'auroc']:.3f}"
        sources[f"Ad{key}Aug*"] = f"results/explore/{run}/rates_mean.csv"

    # null set and unseen storage paths (addendum 09/12 section 6), if those runs are in
    for key, run in (("DinoB", "dinov3_vitb16_null"), ("DinoThreeL", "dinov3_vitl16_null")):
        path = ROOT / "results/explore" / run / "rates_mean.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path).set_index(["head", "pop", "metric", "path"])

        def put(name, head, pop, metric, kind, fmt="pct"):
            if (head, pop, metric, kind) not in m.index:
                return
            row = m.loc[(head, pop, metric, kind)]
            if fmt == "pct":
                macros[name] = pct(row.estimate)
                macros[name + "CI"] = ci(row.ci95_low, row.ci95_high)
            else:
                macros[name] = pp(row.estimate)
                macros[name + "Abs"] = pp(row.estimate, sign=False)
                macros[name + "CI"] = f"\\mbox{{[{pp(row.ci95_low)}, {pp(row.ci95_high)}]}}"

        for h, tag in (("orig_head", "Orig"), ("aug18", "Aug"), ("w90", "WNinety"), ("w50", "WFifty"),
                       ("joint_balanced", "Joint")):
            put(f"Nu{key}{tag}FakeAny", h, "aiface4", "any_accept", "any_first_18")
            put(f"Nu{key}{tag}FakeGain", h, "aiface4", "accept_given_detected", "any_first_18")
            put(f"Nu{key}{tag}NullFakeAny", h, "aiface4", "any_accept", "any_null_18")
            put(f"Nu{key}{tag}NullFakeGain", h, "aiface4", "accept_given_detected", "any_null_18")
            put(f"Nu{key}{tag}ImdbAnyReject", h, "imdb_wiki", "any_reject", "any_first_18")
            put(f"Nu{key}{tag}NullImdbAnyReject", h, "imdb_wiki", "any_reject", "any_null_18")
            put(f"Nu{key}{tag}ImdbBpcerWorst", h, "imdb_wiki", "bpcer", "worst")
            put(f"Nu{key}{tag}NullImdbBpcerWorst", h, "imdb_wiki", "bpcer_null", "worst")
            put(f"Nu{key}{tag}NullFakeApcerWorstPerSource", h, "aiface4", "apcer_null", "worst_per_source")
            put(f"Nu{key}{tag}UnseenFakeAny", h, "aiface4", "any_accept", "any_unseen_7")
            put(f"Nu{key}{tag}UnseenFakeGain", h, "aiface4", "accept_given_detected", "any_unseen_7")
            put(f"Nu{key}{tag}UnseenFakeApcerWorstPerSource", h, "aiface4", "apcer_unseen", "worst_per_source")
            put(f"Nu{key}{tag}UnseenImdbBpcerWorst", h, "imdb_wiki", "bpcer_unseen", "worst")
            put(f"Nu{key}{tag}UnseenFfhqBpcerWorst", h, "ffhq", "bpcer_unseen", "worst")
            sn = f"{h}|storage-null"
            put(f"Nu{key}{tag}SmnFakeAny", sn, "aiface4", "any_accept", "any_first_18", fmt="pp")
            put(f"Nu{key}{tag}SmnFakeGain", sn, "aiface4", "accept_given_detected", "any_first_18", fmt="pp")
            put(f"Nu{key}{tag}SmnFakeApcerWorstPerSource", sn, "aiface4", "apcer", "worst_per_source", fmt="pp")
            put(f"Nu{key}{tag}SmnImdbAnyReject", sn, "imdb_wiki", "any_reject", "any_first_18", fmt="pp")
            put(f"Nu{key}{tag}SmnImdbBpcerWorst", sn, "imdb_wiki", "bpcer", "worst", fmt="pp")
            put(f"Nu{key}{tag}SmnFfhqBpcerWorst", sn, "ffhq", "bpcer", "worst", fmt="pp")
        for ref, rtag in (("orig_head", "Orig"), ("joint_balanced", "Joint"), ("w90", "WNinety")):
            pair = f"aug18-{ref}"
            put(f"Nu{key}AugMinus{rtag}UnseenFakeAny", pair, "aiface4", "any_accept", "any_unseen_7", fmt="pp")
            put(f"Nu{key}AugMinus{rtag}UnseenFakeGain", pair, "aiface4", "accept_given_detected", "any_unseen_7", fmt="pp")
            put(f"Nu{key}AugMinus{rtag}UnseenFakeApcerWorstPerSource", pair, "aiface4", "apcer_unseen",
                "worst_per_source", fmt="pp")
            put(f"Nu{key}AugMinus{rtag}UnseenImdbBpcerWorst", pair, "imdb_wiki", "bpcer_unseen", "worst", fmt="pp")
            put(f"Nu{key}AugMinus{rtag}UnseenFfhqBpcerWorst", pair, "ffhq", "bpcer_unseen", "worst", fmt="pp")
        g = lambda pa: m.loc[("orig_head", "aiface4", "accept_given_detected", pa)].estimate
        if ("orig_head", "aiface4", "accept_given_detected", "any_null_18") in m.index:
            macros[f"Nu{key}OrigNullShareOfGain"] = f"{100 * g('any_null_18') / g('any_first_18'):.0f}\\%"
        sources[f"Nu{key}*"] = f"results/explore/{run}/rates_mean.csv"

    # null set and unseen paths on the published detectors (addendum 09/12 section 7), if those runs are in
    for key, run in (("Sp", "sp_dinov3lin_null"), ("Npr", "npr_null")):
        path = ROOT / "results/explore" / run / "rates_mean.csv"
        if not path.exists():
            continue
        m = pd.read_csv(path).set_index(["head", "pop", "metric", "path"])

        def put(name, head, pop, metric, kind, fmt="pct"):
            if (head, pop, metric, kind) not in m.index:
                return
            row = m.loc[(head, pop, metric, kind)]
            if fmt == "pct":
                macros[name] = pct(row.estimate)
                macros[name + "CI"] = ci(row.ci95_low, row.ci95_high)
            else:
                macros[name] = pp(row.estimate)
                macros[name + "Abs"] = pp(row.estimate, sign=False)
                macros[name + "CI"] = f"\\mbox{{[{pp(row.ci95_low)}, {pp(row.ci95_high)}]}}"

        sn = "detector|storage-null"
        for pop, ptag in (("aiface4", ""), ("sdxl_turbo", "Sdxl"), ("pixart_sigma_aligned", "Pixart")):
            put(f"Nu{key}{ptag}FakeApcerNative", "detector", pop, "apcer", "png244")
            put(f"Nu{key}{ptag}FakeApcerWorst", "detector", pop, "apcer", "worst")
            put(f"Nu{key}{ptag}NullFakeApcerWorst", "detector", pop, "apcer_null", "worst")
            put(f"Nu{key}{ptag}UnseenFakeApcerWorst", "detector", pop, "apcer_unseen", "worst")
            put(f"Nu{key}{ptag}FakeAny", "detector", pop, "any_accept", "any_first_18")
            put(f"Nu{key}{ptag}NullFakeAny", "detector", pop, "any_accept", "any_null_18")
            put(f"Nu{key}{ptag}UnseenFakeAny", "detector", pop, "any_accept", "any_unseen_7")
            put(f"Nu{key}{ptag}FakeGain", "detector", pop, "accept_given_detected", "any_first_18")
            put(f"Nu{key}{ptag}NullFakeGain", "detector", pop, "accept_given_detected", "any_null_18")
            put(f"Nu{key}{ptag}SmnFakeAny", sn, pop, "any_accept", "any_first_18", fmt="pp")
            put(f"Nu{key}{ptag}SmnFakeGain", sn, pop, "accept_given_detected", "any_first_18", fmt="pp")
            put(f"Nu{key}{ptag}SmnFakeApcerWorst", sn, pop, "apcer", "worst", fmt="pp")
            ix = [("detector", pop, "accept_given_detected", q) for q in ("any_null_18", "any_first_18")]
            if all(i in m.index for i in ix) and m.loc[ix[1]].estimate > 0:
                macros[f"Nu{key}{ptag}NullShareOfGain"] = f"{100 * m.loc[ix[0]].estimate / m.loc[ix[1]].estimate:.0f}\\%"
        for pop, ptag in (("imdb_wiki", "Imdb"), ("ffhq", "Ffhq")):
            put(f"Nu{key}{ptag}BpcerWorst", "detector", pop, "bpcer", "worst")
            put(f"Nu{key}Null{ptag}BpcerWorst", "detector", pop, "bpcer_null", "worst")
            put(f"Nu{key}Unseen{ptag}BpcerWorst", "detector", pop, "bpcer_unseen", "worst")
            put(f"Nu{key}{ptag}AnyReject", "detector", pop, "any_reject", "any_first_18")
            put(f"Nu{key}Null{ptag}AnyReject", "detector", pop, "any_reject", "any_null_18")
            put(f"Nu{key}Smn{ptag}AnyReject", sn, pop, "any_reject", "any_first_18", fmt="pp")
        # same-path AUROC (FFHQ reals) unprocessed and on the worst laundering path: signal kept, threshold drifts
        pa = ROOT / "results/explore" / run / "path_auroc.csv"
        if pa.exists():
            au = pd.read_csv(pa).set_index(["path", "real_source", "fake"]).auroc
            for fake, ftag in (("aiface4", ""), ("sdxl_turbo", "Sdxl")):
                for path, qtag in (("png244", "Native"), ("png112_jpegq75", "SmallJpeg")):
                    if (path, "ffhq", fake) in au.index:
                        macros[f"Nu{key}{ftag}FfhqAuroc{qtag}"] = f"{au[(path, 'ffhq', fake)]:.2f}"
        rc = ROOT / "results/explore" / run / "recalibration.csv"
        if rc.exists():
            for r in pd.read_csv(rc).itertuples():
                ftag = {"sdxl_turbo": "Sdxl", "pixart_sigma_aligned": "Pixart"}[r.source]
                if r.path.startswith("mild_informed"):
                    macros[f"Nu{key}{ftag}MildInformedApcer"] = pct(r.estimate)
                    macros[f"Nu{key}{ftag}MildInformedApcerCI"] = f"[{100 * r.ci95_low:.1f}, {100 * r.ci95_high:.1f}]"
                    macros[f"Nu{key}MildInformedPath"] = r.path.split(":")[1]
                elif r.path == "png112_jpegq75" and r.metric == "imdb_bpcer_fixed":
                    macros[f"Nu{key}SmallJpegImdbBpcerFixed"] = pct(r.estimate)
                elif r.path == "png112_jpegq75" and r.metric == "apcer_recalibrated":
                    macros[f"Nu{key}{ftag}RecalApcer"] = pct(r.estimate)
                    macros[f"Nu{key}{ftag}RecalApcerCI"] = f"[{100 * r.ci95_low:.1f}, {100 * r.ci95_high:.1f}]"
        # fresh-fake baseline: 18 independent new fakes at the unprocessed miss rate
        for pop, ptag in (("aiface4", ""), ("sdxl_turbo", "Sdxl")):
            ix = ("detector", pop, "apcer", "png244")
            if ix in m.index:
                macros[f"Nu{key}{ptag}FreshEighteen"] = pct(1 - (1 - m.loc[ix].estimate) ** 18)
        sources[f"Nu{key}*"] = f"results/explore/{run}/rates_mean.csv"

    lines = ["% Generated by scripts/paper_addendum_numbers.py; do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    OUT.write_text("\n".join(lines) + "\n")
    (OUT.with_name("addendum_provenance.json")).write_text(json.dumps(sources, indent=1))
    print(f"{len(macros)} macros -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
