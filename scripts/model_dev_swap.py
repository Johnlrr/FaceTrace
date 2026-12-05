"""Dry run of the swap test on the development fold (PREREGISTRATION.md section 10).

Only fold 5 is touched: its heads are fit on their four training groups, and scores are
computed for fold 5 validation images (group 6) and the development FFHQ list. The trial
fake source is STARGAN (PNG 256); its jpeg244 comes from the separate development
extraction (kaggle_jobs/model_extract/kernel_dev_trial.yaml).

Purpose: check that every cell, quantity and score shift can be computed end to end and
measure run time. Not a result: one group, a trial source, development data only.

  .venv/bin/python scripts/model_dev_swap.py --features runs/experiments/exp_0007/artifacts \
      --trial <dev trial artifacts> --out .work/dev_swap
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.heads import FEATURE_OF_HEAD, FeatureStore, fit_fold  # noqa: E402
from src.swaptest.scores import DEV_FOLD, HEADS, TRAINING_VARIANT  # noqa: E402
from src.swaptest.variants import DEV_TRIAL_SOURCE  # noqa: E402

DEV_GROUP = 6
BOOTSTRAP = 2000
SEED = 2026
# (factor, real source): {level: variant}. R = benchmark-real level, F = benchmark-fake level.
FACTORS = {
    ("jpeg", "ffhq"): {"R": "jpeg244", "F": "png244"},
    ("size", "ffhq"): {"R": "png244", "F": "png112"},
    ("size", "imdb_wiki"): {"R": "png244", "F": "png112"},
}
FAKE_LEVELS = {"jpeg": {"R": "jpeg244", "F": "png244"}, "size": {"R": "png244", "F": "png112"}}


def load_store(features: Path, main: pd.DataFrame, ffhq: dict) -> FeatureStore:
    index = pd.read_csv(features / "index.csv.gz", dtype={"ffhq_list": "string"}, keep_default_na=False)
    return FeatureStore(np.load(features / "cls.npy"), np.load(features / "fourier.npy"), index, main, ffhq)


def auroc(real: np.ndarray, fake: np.ndarray) -> float:
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    return float(roc_auc_score(y, np.r_[real, fake]))


def quantities(logits: dict, real_idx: dict, fake_idx: np.ndarray) -> dict:
    """Cells, swap gap and the two sides for every head and factor, on given resample indices."""
    out = {}
    for head in HEADS:
        for (factor, real_source), levels in FACTORS.items():
            fake_levels = FAKE_LEVELS[factor]
            real = {lv: logits[head][(real_source, v)][real_idx[real_source]] for lv, v in levels.items()}
            fake = {lv: logits[head][("fake", v)][fake_idx] for lv, v in fake_levels.items()}
            a = {(x, y): auroc(real[x], fake[y]) for x in "RF" for y in "RF"}
            key = f"{head}|{factor}|{real_source}"
            out[f"{key}|A(R,R)"], out[f"{key}|A(F,F)"] = a["R", "R"], a["F", "F"]
            out[f"{key}|A(R,F)"], out[f"{key}|A(F,R)"] = a["R", "F"], a["F", "R"]
            out[f"{key}|swap_gap"] = a["R", "F"] - a["F", "R"]
            out[f"{key}|real_side"] = ((a["R", "F"] - a["F", "F"]) + (a["R", "R"] - a["F", "R"])) / 2
            out[f"{key}|fake_side_xR"] = a["R", "F"] - a["R", "R"]
            out[f"{key}|fake_side_xF"] = a["F", "F"] - a["F", "R"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    timing, start = {}, time.time()

    main_m = pd.read_csv(REPO_ROOT / "manifests/aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    ffhq = {name: pd.read_csv(REPO_ROOT / f"manifests/ffhq_{name}.csv") for name in ("prereg", "dev")}
    store = load_store(args.features, main_m, ffhq)
    trial = pd.read_csv(args.trial / "index.csv.gz", keep_default_na=False)
    trial_cls, trial_fourier = np.load(args.trial / "cls.npy"), np.load(args.trial / "fourier.npy")
    trial_row = dict(zip(trial["image_id"], trial["row"], strict=True))
    timing["load"] = time.time() - start

    start = time.time()
    heads = fit_fold(DEV_FOLD, main_m, folds, store)
    timing["fit_fold5"] = time.time() - start
    fits = {h: heads[h].info for h in HEADS}

    group6 = main_m[main_m["fold_group"] == DEV_GROUP]
    fakes = group6[group6["generator"] == DEV_TRIAL_SOURCE]
    imdb = group6[group6["generator"] == "imdb_wiki"]
    ffhq_ids = ffhq["dev"]["image_id"].to_numpy()

    start = time.time()
    logits: dict = {}
    for head in HEADS:
        kind, model = FEATURE_OF_HEAD[head], heads[head]
        arrays = {"cls": trial_cls, "fourier": trial_fourier}
        per = {}
        for variant in ("png244", "jpeg244", "png112"):
            per[("ffhq", variant)] = model.logit(store.features(kind, ffhq_ids, [variant] * len(ffhq_ids)))
        for variant in ("png244", "png112"):
            per[("imdb_wiki", variant)] = model.logit(store.features(kind, imdb["image_id"], [variant] * len(imdb)))
            per[("fake", variant)] = model.logit(store.features(kind, fakes["image_id"], [variant] * len(fakes)))
        rows = [trial_row[i] for i in fakes["image_id"]]
        per[("fake", "jpeg244")] = model.logit(arrays[kind][rows].astype(np.float64))
        val_real = model.logit(store.features(kind, imdb["image_id"], [TRAINING_VARIANT[head]] * len(imdb)))
        per["threshold"] = float(np.quantile(val_real, 0.95))
        logits[head] = per
    timing["score"] = time.time() - start

    # Point estimates.
    real_all = {"ffhq": np.arange(len(ffhq_ids)), "imdb_wiki": np.arange(len(imdb))}
    point = quantities(logits, real_all, np.arange(len(fakes)))

    # Score shifts on real images: logit(F version) - logit(R version), decisions at the threshold.
    shifts = {}
    for head in HEADS:
        threshold = logits[head]["threshold"]
        for (factor, real_source), levels in FACTORS.items():
            r, f = logits[head][(real_source, levels["R"])], logits[head][(real_source, levels["F"])]
            d = f - r
            shifts[f"{head}|{factor}|{real_source}"] = {
                "mean_shift": float(d.mean()), "share_positive": float((d > 0).mean()),
                "flips_real_to_fake": int(((r <= threshold) & (f > threshold)).sum()),
                "flips_fake_to_real": int(((r > threshold) & (f <= threshold)).sum()), "n": int(len(d))}

    # Bootstrap: within class, by the preregistered keys (FFHQ and STARGAN by image,
    # imdb_wiki by person_cluster); one index set shared by all heads, cells and factors.
    start = time.time()
    rng = np.random.default_rng(SEED)
    clusters = imdb["person_cluster"].to_numpy()
    unique, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    draws = []
    for _ in range(BOOTSTRAP):
        picked = rng.integers(0, len(unique), len(unique))
        idx = {"ffhq": rng.integers(0, len(ffhq_ids), len(ffhq_ids)),
               "imdb_wiki": np.concatenate([members[k] for k in picked])}
        draws.append(quantities(logits, idx, rng.integers(0, len(fakes), len(fakes))))
    timing["bootstrap"] = time.time() - start
    boot = pd.DataFrame(draws)
    summary = pd.DataFrame({
        "estimate": pd.Series(point),
        "ci95_low": boot.quantile(0.025), "ci95_high": boot.quantile(0.975),
        "ci90_low": boot.quantile(0.05), "ci90_high": boot.quantile(0.95)})
    summary.index.name = "head|factor|real_source|quantity"

    args.out.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(args.out / "dev_swap_quantities.csv")
    result = {"fold": DEV_FOLD, "fake_source": DEV_TRIAL_SOURCE, "n_fake": len(fakes), "n_ffhq_dev": len(ffhq_ids),
              "n_imdb_group6": len(imdb), "imdb_clusters": len(unique), "fits": fits,
              "thresholds": {h: logits[h]["threshold"] for h in HEADS}, "score_shifts_real": shifts,
              "timing_seconds": {k: round(v, 1) for k, v in timing.items()}}
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["timing_seconds"]), f"-> {args.out}")


if __name__ == "__main__":
    main()
