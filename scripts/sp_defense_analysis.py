"""7B DINOv3-Linear detector: section 3 of docs/ADDENDUM_20261210.md (post hoc, exploratory).

Two intake defenses on the released checkpoint, each against the fixed deployment threshold:
  (a) width: one threshold for decoded width < 200 px and one for >= 200 px, each the 95th percentile of the
      group-6 validation reals pooled over the 18 named paths of that bin (equal weight per path);
  (b) canon: every input canonicalized (112 px, JPEG 90) before scoring; threshold = 95th percentile of the
      canonicalized original validation reals.
Thresholds are fixed; intervals capture image sampling (2000 draws, seed 2026; IMDB-WIKI and AI-Face fakes by
person_cluster, FFHQ and outside fakes by image), shared by both rules so differences are paired.

    .venv/bin/python scripts/sp_defense_analysis.py --features DIR [--features DIR ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/explore/sp_dinov3lin_20261210"
AIFACE = ("StableDiffusion1.5", "StableDiffusion_Inpainting", "commercial_tools", "stylegan3")
OUTSIDE = ("sdxl_turbo", "pixart_sigma_aligned")
NARROW = ("png64", "png96", "png112", "png160", "png112_jpegq75", "png160_jpegq85")
WIDE = ("unchanged", "jpeg244", "jpegq100", "jpegq90", "jpegq80", "jpegq70", "jpegq60", "jpegq50",
        "webpq90", "webpq75", "webpq50", "png200")
GRID18 = (*WIDE, *NARROW)
UNSEEN = {"jpegq85": "wide", "jpegq40": "wide", "webpq60": "wide", "webpq30": "wide",
          "png128": "narrow", "png128_jpegq65": "narrow"}
INFORMED = "png112_jpegq75"


def variant(source: str, path: str, canon: bool = False) -> str:
    if path == "unchanged":
        v = "png244" if source == "ffhq" else "orig"
    elif source == "imdb_wiki" and path == "jpeg244":
        v = "orig"
    else:
        v = path
    return f"canon__{v}" if canon else v


def load(dirs):
    parts = []
    for d in dirs:
        f = np.load(Path(d) / "feats.npy")
        ix = pd.read_csv(Path(d) / "index.csv.gz", usecols=["row", "image_id", "variant", "source"])
        ix["score"] = f[ix.row.to_numpy(), 0]
        parts.append(ix[["image_id", "variant", "source", "score"]])
    return pd.concat(parts).drop_duplicates(["image_id", "variant"])


def cluster_weights(clusters, rng, n):
    uniq, inv = np.unique(clusters, return_inverse=True)
    w = np.ones((n + 1, len(clusters)))
    w[1:] = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n)[:, inv]
    return w


def summarize(v):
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
    excluded = set(pd.read_csv(ROOT / "results/explore/ext_excluded.csv").image_id)
    t0 = float(pd.read_csv(ROOT / "results/explore/sp_dinov3lin_null/thresholds.csv").threshold.iloc[0])
    # canonicalized test scores exist (not only the validation reals)
    has_canon = ((df.source == "imdb_wiki") & (df.variant == "canon__orig") & ~df.image_id.isin(
        set(man.loc[man.fold_group == 6, "image_id"]))).any()

    # ---- thresholds from group-6 validation reals
    val_ids = man.loc[(man.fold_group == 6) & (man.label == 0), "image_id"].to_numpy()
    def val_scores(path, canon=False):
        v = s.reindex(pd.MultiIndex.from_arrays([val_ids, [variant("imdb_wiki", path, canon)] * len(val_ids)])).to_numpy()
        assert np.isfinite(v).all(), ("val", path, canon, np.isnan(v).sum())
        return v
    t_narrow = float(np.quantile(np.concatenate([val_scores(q) for q in NARROW]), 0.95))
    t_wide = float(np.quantile(np.concatenate([val_scores(q) for q in WIDE]), 0.95))
    t_canon = float(np.quantile(val_scores("unchanged", True), 0.95))
    thresholds = {"fixed": t0, "width_narrow": t_narrow, "width_wide": t_wide, "canon": t_canon}
    print(thresholds)

    # ---- populations (IMDB-WIKI restricted to the canonicalized subsample when it exists)
    test = man[man.fold_group.isin([1, 2, 3, 4])]
    imdb = test[test.generator == "imdb_wiki"]
    if has_canon:
        have = set(df.loc[(df.source == "imdb_wiki") & (df.variant == "canon__orig"), "image_id"])
        imdb = imdb[imdb.image_id.isin(have)]
    groups = {"imdb_wiki": (imdb.image_id.to_numpy(), imdb.person_cluster.to_numpy())}
    ff = np.array(sorted(df.loc[df.source == "ffhq", "image_id"].unique()))
    groups["ffhq"] = (ff, ff)
    for src in AIFACE:
        ids = np.array(sorted(df[(df.source == src) & (df.variant == "orig")].image_id.unique()))
        groups[src] = (ids, test.set_index("image_id").person_cluster.reindex(ids).to_numpy())
    for src in OUTSIDE:
        ids = np.array(sorted(i for i in df[df.source == src].image_id.unique() if i not in excluded))
        groups[src] = (ids, ids)
    rng = np.random.default_rng(2026)
    W = {g: cluster_weights(c, rng, n) for g, (_, c) in groups.items()}

    def scores(group, path, canon=False):
        ids = groups[group][0]
        return s.reindex(pd.MultiIndex.from_arrays([ids, [variant(group, path, canon)] * len(ids)])).to_numpy()

    def thr(rule, path):
        if rule == "fixed":
            return t0
        if rule == "canon":
            return t_canon
        band = "narrow" if (path in NARROW or UNSEEN.get(path) == "narrow") else "wide"
        return thresholds[f"width_{band}"]

    rules = ["fixed", "width"] + (["canon"] if has_canon else [])

    def accepted(group, rule, path):  # bool matrix of images accepted as real, or None if scores are missing
        x = scores(group, path, canon=(rule == "canon"))
        if not np.isfinite(x).all():
            return None
        return x <= thr(rule, path)

    def wmean(group, b):
        w = W[group]
        return (w * b[None, :]).sum(1) / w.sum(1)

    res = {}
    for rule in rules:
        q = {}
        for g in (*AIFACE, *OUTSIDE):
            q[f"apcer_unchanged:{g}"] = wmean(g, accepted(g, rule, "unchanged"))
            q[f"apcer_informed:{g}"] = wmean(g, accepted(g, rule, INFORMED))
            acc = np.zeros(len(groups[g][0]), bool)
            for path in GRID18:
                acc |= accepted(g, rule, path)
            q[f"any18:{g}"] = wmean(g, acc)
            if rule != "canon":
                un = [accepted(g, rule, u) for u in UNSEEN]
                if all(u is not None for u in un):
                    q[f"any_unseen:{g}"] = wmean(g, np.any(un, axis=0))
        for k in ("apcer_unchanged", "apcer_informed", "any18", "any_unseen"):
            parts = [q[f"{k}:{g}"] for g in AIFACE if f"{k}:{g}" in q]
            if len(parts) == len(AIFACE):
                q[f"{k}:aiface4"] = np.mean(parts, axis=0)
        for real in ("imdb_wiki", "ffhq"):
            # FFHQ has no canonicalized unchanged file (the design has no FFHQ original variant): its
            # canonicalized worst path is taken over the 17 other paths
            avail = [path for path in GRID18 if accepted(real, rule, path) is not None]
            if "unchanged" in avail:
                q[f"bpcer_unchanged:{real}"] = 1 - wmean(real, accepted(real, rule, "unchanged"))
            per = np.stack([1 - wmean(real, accepted(real, rule, path)) for path in avail])
            q[f"bpcer_worst:{real}"] = per.max(0)
            q[f"bpcer_worst_path:{real}"] = np.array([avail[int(per[:, 0].argmax())]])
            q[f"n_paths:{real}"] = np.full(per.shape[1], len(avail) / 100)
        res[rule] = q

    rows = []
    for rule in rules:
        for k, v in res[rule].items():
            if k.startswith("bpcer_worst_path"):
                rows.append(dict(rule=rule, quantity=k, estimate=v[0], ci95_low="", ci95_high=""))
                continue
            rows.append(dict(rule=rule, quantity=k, **dict(zip(("estimate", "ci95_low", "ci95_high"), summarize(v)))))
            if rule != "fixed" and k in res["fixed"]:
                rows.append(dict(rule=f"{rule}_minus_fixed", quantity=k,
                                 **dict(zip(("estimate", "ci95_low", "ci95_high"), summarize(v - res["fixed"][k])))))
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "defense.csv", index=False)
    pd.DataFrame([thresholds]).to_csv(OUT / "defense_thresholds.csv", index=False)
    for rule in [r for r in out.rule.unique() if "minus" in r]:
        name = rule.split("_")[0]
        a = out[(out.rule == rule) & (out.quantity == "any18:aiface4")].iloc[0]
        b = out[(out.rule == rule) & (out.quantity == "bpcer_worst:imdb_wiki")].iloc[0]
        closes = a.ci95_high < 0 and b.ci95_high < 0
        print(f"{name}: 18-path success {100 * a.estimate:+.1f} [{100 * a.ci95_low:.1f}, {100 * a.ci95_high:.1f}], "
              f"worst-path IMDB BPCER {100 * b.estimate:+.1f} [{100 * b.ci95_low:.1f}, {100 * b.ci95_high:.1f}] "
              f"-> {'closes the channel on known paths' if closes else 'trade or no change'}")
    write_tex(out)
    return 0


KEY = {"StableDiffusion1.5": "SdOne", "StableDiffusion_Inpainting": "SdInp", "commercial_tools": "Comm",
       "stylegan3": "Sgan", "sdxl_turbo": "Sdxl", "pixart_sigma_aligned": "Pixart", "aiface4": "Aiface",
       "imdb_wiki": "Imdb", "ffhq": "Ffhq"}


def write_tex(out: pd.DataFrame) -> None:
    lines = ["% generated by scripts/sp_defense_analysis.py (docs/ADDENDUM_20261210.md section 3); do not edit"]
    for r in out.itertuples():
        if r.quantity.startswith("bpcer_worst_path"):
            continue
        q, g = r.quantity.split(":")
        rule = "".join(w.capitalize() for w in r.rule.split("_"))
        name = "NtDef" + rule + "".join(w.capitalize() for w in q.split("_")).replace("Any18", "AnyEighteen") + KEY[g]
        diff = "minus" in r.rule
        lines.append(f"\\newcommand{{\\{name}}}{{{100 * r.estimate:.1f}{'' if diff else chr(92) + '%'}}}")
        lines.append(f"\\newcommand{{\\{name}CI}}{{[{100 * float(r.ci95_low):.1f}, {100 * float(r.ci95_high):.1f}]}}")
    (ROOT / "paper/numbers/addendum10_defense.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
