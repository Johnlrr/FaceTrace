"""7B DINOv3-Linear detector: sections 1 and 2 of docs/ADDENDUM_20261210.md (post hoc, exploratory).

Section 1: per real population (IMDB-WIKI test reals, FFHQ preregistered reals) and fake set, APCER at the
fixed deployment threshold, APCER at the threshold giving 5% BPCER on the same reals processed the same way
(matched), the threshold component (fixed - matched) and the separability component (matched on the path -
matched unprocessed), and median logits.
Section 2: APCER at the fixed threshold by fake set for unchanged, blind, one retry, informed (mild) and
informed (all 18), with IMDB-WIKI BPCER on the chosen path.

Bootstrap: 2000 draws, seed 2026; IMDB-WIKI and AI-Face fakes by person_cluster, FFHQ and outside fakes by
image, as multinomial cluster weights shared by every quantity of a draw.

    .venv/bin/python scripts/sp_matched_analysis.py --features DIR --features DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/explore/sp_dinov3lin_20261210"
AIFACE = ("StableDiffusion1.5", "StableDiffusion_Inpainting", "commercial_tools", "stylegan3")
OUTSIDE = ("sdxl_turbo", "pixart_sigma_aligned")
SEC1_PATHS = ("unchanged", "png112_jpegq75", "png112", "jpegq70")
GRID18 = ("unchanged", "jpeg244", "png112", "jpegq100", "jpegq90", "jpegq80", "jpegq70", "jpegq60", "jpegq50",
          "webpq90", "webpq75", "webpq50", "png64", "png96", "png160", "png200", "png112_jpegq75", "png160_jpegq85")
MILD = ("unchanged", "jpeg244", "jpegq100", "jpegq90", "jpegq80", "webpq90", "webpq75", "png200")
BLIND = "jpeg244"           # paper: path with the highest mean APCER over the other six systems
RETRY = ("unchanged", "jpeg244")  # paper: first two paths of the order fixed from the other six systems


def variant(source: str, path: str) -> str:
    if path != "unchanged":
        if source == "imdb_wiki" and path == "jpeg244":
            return "orig"  # IMDB-WIKI originals are JPEG 95 at 244 px already
        return path
    return "png244" if source == "ffhq" else "orig"


def load(dirs):
    parts = []
    for d in dirs:
        f = np.load(Path(d) / "feats.npy")
        ix = pd.read_csv(Path(d) / "index.csv.gz", usecols=["row", "image_id", "variant", "source"])
        ix["score"] = f[ix.row.to_numpy(), 0]
        parts.append(ix[["image_id", "variant", "source", "score"]])
    return pd.concat(parts).drop_duplicates(["image_id", "variant"])


def cluster_weights(clusters: np.ndarray, rng, n: int) -> np.ndarray:
    """n x len(clusters) multinomial cluster-bootstrap weights (row 0 = point estimate)."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    w = np.ones((n + 1, len(clusters)))
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n)
    w[1:] = counts[:, inv]
    return w


def wquantile(x: np.ndarray, w: np.ndarray, q: float) -> np.ndarray:
    o = np.argsort(x)
    xs, ws = x[o], w[:, o]
    c = np.cumsum(ws, axis=1)
    c /= c[:, -1:]
    idx = (c < q).sum(axis=1)
    return xs[np.minimum(idx, len(xs) - 1)]


def wmedian(x, w):
    return wquantile(x, w, 0.5)


def summarize(v: np.ndarray) -> tuple[float, float, float]:
    return float(v[0]), float(np.quantile(v[1:], 0.025)), float(np.quantile(v[1:], 0.975))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--features", action="append", required=True)
    p.add_argument("--replicates", type=int, default=2000)
    args = p.parse_args()
    n = args.replicates
    df = load(args.features)
    s = df.set_index(["image_id", "variant"]).score
    man = pd.read_csv(ROOT / "manifests/aiface_main.csv", usecols=["image_id", "generator", "fold_group", "person_cluster", "label"])
    test = man[man.fold_group.isin([1, 2, 3, 4])]
    excluded = set(pd.read_csv(ROOT / "results/explore/ext_excluded.csv").image_id)
    t0 = float(pd.read_csv(ROOT / "results/explore/sp_dinov3lin_null/thresholds.csv").threshold.iloc[0])
    rng = np.random.default_rng(2026)

    groups = {}  # name -> (ids, clusters)
    imdb = test[test.generator == "imdb_wiki"]
    groups["imdb_wiki"] = (imdb.image_id.to_numpy(), imdb.person_cluster.to_numpy())
    ff = df[df.source == "ffhq"].image_id.unique()
    groups["ffhq"] = (ff, ff)
    for src in AIFACE:
        ids = df[(df.source == src) & (df.variant == "orig")].image_id.unique()
        sub = test.set_index("image_id").reindex(ids)
        assert sub.person_cluster.notna().all(), src
        groups[src] = (ids, sub.person_cluster.to_numpy())
    for src in OUTSIDE:
        ids = np.array(sorted(i for i in df[df.source == src].image_id.unique() if i not in excluded))
        groups[src] = (ids, ids)
    W = {g: cluster_weights(c, rng, n) for g, (ids, c) in groups.items()}

    def scores(group: str, path: str) -> np.ndarray:
        ids = groups[group][0]
        src = group
        v = s.reindex(pd.MultiIndex.from_arrays([ids, [variant(src, path)] * len(ids)])).to_numpy()
        assert np.isfinite(v).all(), (group, path)
        return v

    def rate(x, w, t):  # share accepted as real (score <= t), per draw; t scalar or per-draw vector
        t = np.broadcast_to(np.asarray(t, float), (w.shape[0],))
        return (w * (x[None, :] <= t[:, None])).sum(1) / w.sum(1)

    fakesets = (*AIFACE, *OUTSIDE)
    rows = []
    # ---------------- section 1
    for real in ("imdb_wiki", "ffhq"):
        wr = W[real]
        matched_base = {}
        for path in SEC1_PATHS:
            r = scores(real, path)
            t = wquantile(r, wr, 0.95)
            med_r = wmedian(r, wr)
            for fk in fakesets:
                f, wf = scores(fk, path), W[fk]
                fixed, matched = rate(f, wf, t0), rate(f, wf, t)
                if path == "unchanged":
                    matched_base[fk] = matched
                q = {"apcer_fixed": fixed, "apcer_matched": matched, "bpcer_fixed": 1 - rate(r, wr, t0),
                     "median_real": med_r, "median_fake": wmedian(f, wf)}
                if path != "unchanged":
                    q["threshold_component"] = fixed - matched
                    q["separability_component"] = matched - matched_base[fk]
                for k, v in q.items():
                    est, lo, hi = summarize(v)
                    rows.append(dict(section=1, real=real, fake=fk, path=path, quantity=k, estimate=est, ci95_low=lo, ci95_high=hi))
        # AI-Face equal mean over the four sources
    out1 = pd.DataFrame(rows)

    # ---------------- section 2
    fixed_apcer = {fk: {p_: rate(scores(fk, p_), W[fk], t0) for p_ in GRID18} for fk in fakesets}
    imdb_bpcer = {p_: 1 - rate(scores("imdb_wiki", p_), W["imdb_wiki"], t0) for p_ in GRID18}
    order = json.loads((ROOT / "results/explore/path_order.json").read_text())

    def tie_key(p_):
        o = order["sp_dinov3lin"]
        v = variant("x", p_) if p_ != "unchanged" else "png244"
        return o.index(v) if v in o else -1

    rows2, choices = [], []
    for fk in fakesets:
        others = [a for a in AIFACE if a != fk]
        res = {"unchanged": fixed_apcer[fk]["unchanged"], "blind": fixed_apcer[fk][BLIND]}
        f = {p_: scores(fk, p_) for p_ in RETRY}
        acc = np.zeros((n + 1, len(f[RETRY[0]])), bool)
        wf = W[fk]
        res["one_retry"] = (wf * ((f[RETRY[0]][None] <= t0) | (f[RETRY[1]][None] <= t0))).sum(1) / wf.sum(1)
        for name, cand in (("informed_mild", MILD), ("informed_18", GRID18)):
            means = {p_: np.mean([fixed_apcer[o][p_][0] for o in others]) for p_ in cand}
            best = max(cand, key=lambda p_: (means[p_], -tie_key(p_)))
            res[name] = fixed_apcer[fk][best]
            choices.append(dict(fake=fk, rule=name, path=best, chosen_on="+".join(others),
                                imdb_bpcer=float(imdb_bpcer[best][0])))
            est, lo, hi = summarize(imdb_bpcer[best])
            rows2.append(dict(section=2, real="imdb_wiki", fake=fk, path=best, quantity=f"{name}_imdb_bpcer", estimate=est, ci95_low=lo, ci95_high=hi))
        for k, v in res.items():
            for name, vv in ((k, v), (k + "_minus_unchanged", v - res["unchanged"])):
                if name == "unchanged_minus_unchanged":
                    continue
                est, lo, hi = summarize(vv)
                rows2.append(dict(section=2, real="", fake=fk, path="", quantity=name, estimate=est, ci95_low=lo, ci95_high=hi))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat([out1, pd.DataFrame(rows2)]).to_csv(OUT / "matched_and_policy.csv", index=False)
    pd.DataFrame(choices).to_csv(OUT / "informed_choices.csv", index=False)
    print(pd.DataFrame(choices).to_string())
    write_tex(pd.read_csv(OUT / "matched_and_policy.csv"))
    return 0


LABEL = {"StableDiffusion1.5": "SD 1.5", "StableDiffusion_Inpainting": "SD Inpainting", "commercial_tools": "Commercial",
         "stylegan3": "StyleGAN3", "sdxl_turbo": "SDXL-Turbo$^\\dagger$", "pixart_sigma_aligned": "PixArt-$\\Sigma^\\dagger$"}
KEY = {"StableDiffusion1.5": "SdOne", "StableDiffusion_Inpainting": "SdInp", "commercial_tools": "Comm",
       "stylegan3": "Sgan", "sdxl_turbo": "Sdxl", "pixart_sigma_aligned": "Pixart"}
WORD = {"png112_jpegq75": "Strong", "png112": "Small", "jpegq70": "JpegSeventy", "unchanged": "Unch"}
QW = {"apcer_fixed": "Fixed", "apcer_matched": "Matched", "threshold_component": "ThrComp",
      "separability_component": "SepComp", "bpcer_fixed": "BpcerFixed", "median_real": "MedReal", "median_fake": "MedFake"}


def write_tex(d: pd.DataFrame) -> None:
    """paper/numbers/addendum10.tex (macros) and paper/numbers/sp_policy_rows.tex (table rows)."""
    one = lambda v: f"{100 * v:.1f}"
    lines = ["% generated by scripts/sp_matched_analysis.py (docs/ADDENDUM_20261210.md); do not edit"]
    def mac(name, val):
        lines.append(f"\\newcommand{{\\Nt{name}}}{{{val}}}")
    for r in d[d.section == 1].itertuples():
        base = f"{'Imdb' if r.real == 'imdb_wiki' else 'Ffhq'}{KEY[r.fake]}{WORD[r.path]}{QW[r.quantity]}"
        if r.quantity.startswith("median"):
            mac(base, f"{r.estimate:.2f}")
        else:
            mac(base, one(r.estimate) + ("\\%" if "cer" in r.quantity else ""))
            mac(base + "CI", f"[{one(r.ci95_low)}, {one(r.ci95_high)}]")
    s2 = d[d.section == 2]
    for r in s2.itertuples():
        q = "".join(w.capitalize() for w in r.quantity.replace("informed_18", "informedall").split("_"))
        mac(f"{KEY[r.fake]}{q}", one(r.estimate) + ("" if "minus" in r.quantity else "\\%"))
        mac(f"{KEY[r.fake]}{q}CI", f"[{one(r.ci95_low)}, {one(r.ci95_high)}]")
    (ROOT / "paper/numbers/addendum10.tex").write_text("\n".join(lines) + "\n")

    rows = []
    for fk in (*AIFACE, *OUTSIDE):
        v = s2[s2.fake == fk].set_index("quantity").estimate
        m = d[(d.section == 1) & (d.fake == fk) & (d.path == "png112_jpegq75") & (d.quantity == "apcer_matched")].set_index("real").estimate
        cells = [v["unchanged"], v["blind"], v["one_retry"], v["informed_mild"], v["informed_18"], m["imdb_wiki"], m["ffhq"]]
        rows.append(LABEL[fk] + " & " + " & ".join(one(c) for c in cells) + " \\\\")
    (ROOT / "paper/numbers/sp_policy_rows.tex").write_text("\n".join(rows) + "\n")
    ci_rows = []
    def cell(sel):
        r = sel.iloc[0]
        neg = lambda t: t.replace("-", "\\ensuremath{-}")  # typographic minus in text mode
        return neg(f"\\st{{{100 * r.estimate:+.1f}}}{{[{100 * r.ci95_low:.1f}, {100 * r.ci95_high:.1f}]}}")
    for fk in (*AIFACE, *OUTSIDE):
        c = [cell(s2[(s2.fake == fk) & (s2.quantity == q)]) for q in
             ("one_retry_minus_unchanged", "informed_mild_minus_unchanged", "informed_18_minus_unchanged")]
        for q in ("separability_component", "threshold_component"):
            for real in ("imdb_wiki", "ffhq"):
                c.append(cell(d[(d.section == 1) & (d.fake == fk) & (d.real == real) & (d.path == "png112_jpegq75") & (d.quantity == q)]))
        ci_rows.append(LABEL[fk] + " & " + " & ".join(c) + " \\\\[2pt]")
    (ROOT / "paper/numbers/sp_ci_rows.tex").write_text("\n".join(ci_rows) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
