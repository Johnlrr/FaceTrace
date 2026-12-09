"""Path-matched recalibration of the 7B DINOv3-Linear detector (post hoc, reviewer round of 9 Dec 2026).

On one processing path, the threshold is reset to the 95th percentile of genuine IMDB-WIKI test faces
processed along that same path (an oracle calibration: an upper bound on what per-storage calibration
can recover), and outside-generator APCER is read at it. Compared with the fixed deployment threshold
and with unprocessed files. Cluster bootstrap: IMDB-WIKI faces by person_cluster, outside faces by image,
2000 draws, seed 2026; the threshold is re-estimated in every draw.

    .venv/bin/python scripts/sp_recalibration.py --features DIR [--features DIR ...]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/explore/sp_dinov3lin_null/recalibration.csv"
PATHS = {"unprocessed": ("orig", "orig"), "png112_jpegq75": ("png112_jpegq75", "png112_jpegq75")}
SOURCES = ("sdxl_turbo", "pixart_sigma_aligned")
# paths a high-assurance gate admits (>=200 px, JPEG/WebP >= 75), excluding the unchanged file
MILD = ("jpeg244", "jpegq100", "jpegq90", "jpegq80", "webpq90", "webpq75", "png200")


def load(dirs: list[str]) -> pd.DataFrame:
    parts = []
    for d in dirs:
        f = np.load(Path(d) / "feats.npy")
        ix = pd.read_csv(Path(d) / "index.csv.gz", usecols=["row", "image_id", "variant"])
        ix["score"] = f[ix.row.to_numpy(), 0]
        parts.append(ix[["image_id", "variant", "score"]])
    return pd.concat(parts).drop_duplicates(["image_id", "variant"]).set_index(["image_id", "variant"]).score


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--features", action="append", required=True)
    p.add_argument("--replicates", type=int, default=2000)
    args = p.parse_args()
    s = load(args.features)
    main_df = pd.read_csv(ROOT / "manifests/aiface_main.csv")
    reals = main_df[(main_df.generator == "imdb_wiki") & main_df.fold_group.isin([1, 2, 3, 4])]
    excluded = set(pd.read_csv(ROOT / "results/explore/ext_excluded.csv").image_id)
    t0 = float(pd.read_csv(ROOT / "results/explore/sp_dinov3lin_null/thresholds.csv").threshold.iloc[0])
    rng = np.random.default_rng(2026)
    clusters = reals.person_cluster.to_numpy()
    uniq = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in uniq}
    rows = []
    for source in SOURCES:
        ids = [i for i in s.index.get_level_values(0).unique() if str(i).startswith(source + "/") and i not in excluded]
        for name, (rv, fv) in PATHS.items():
            r = s.reindex(pd.MultiIndex.from_arrays([reals.image_id, [rv] * len(reals)])).to_numpy()
            f = s.reindex(pd.MultiIndex.from_arrays([ids, [fv] * len(ids)])).to_numpy()
            assert np.isfinite(r).all() and np.isfinite(f).all(), (source, name)

            def stats(rr, ff):
                t = np.quantile(rr, 0.95)
                return (ff <= t0).mean(), (ff <= t).mean(), (rr > t0).mean()

            point = stats(r, f)
            draws = []
            for _ in range(args.replicates):
                pick = np.concatenate([members[c] for c in rng.choice(uniq, len(uniq))])
                draws.append(stats(r[pick], f[rng.integers(0, len(f), len(f))]))
            draws = np.array(draws)
            for k, metric in enumerate(("apcer_fixed", "apcer_recalibrated", "imdb_bpcer_fixed")):
                rows.append(dict(source=source, path=name, metric=metric, estimate=point[k],
                                 ci95_low=np.quantile(draws[:, k], .025), ci95_high=np.quantile(draws[:, k], .975),
                                 n_fakes=len(f), n_reals=len(r)))
    # informed attacker under the mild-path policy: path worst on AI-Face test fakes, applied to outside fakes
    fakes = main_df[(main_df.generator != "imdb_wiki") & main_df.fold_group.isin([1, 2, 3, 4])].image_id
    af = {q: (s.reindex(pd.MultiIndex.from_arrays([fakes, [q] * len(fakes)])).dropna() <= t0).mean() for q in MILD}
    best = max(af, key=af.get)
    for source in SOURCES:
        ids = [i for i in s.index.get_level_values(0).unique() if str(i).startswith(source + "/") and i not in excluded]
        f = s.reindex(pd.MultiIndex.from_arrays([ids, [best] * len(ids)])).to_numpy()
        draws = [(f[rng.integers(0, len(f), len(f))] <= t0).mean() for _ in range(args.replicates)]
        rows.append(dict(source=source, path=f"mild_informed:{best}", metric="apcer_fixed", estimate=(f <= t0).mean(),
                         ci95_low=np.quantile(draws, .025), ci95_high=np.quantile(draws, .975),
                         n_fakes=len(f), n_reals=0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
