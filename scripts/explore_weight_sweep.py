"""Weight sweep of the size-label link (docs/ADDENDUM_20261207.md, sections 1 and 2).

For one backbone's features (cls.npy + index.csv.gz, row-aligned like the official
extraction), fit per fold 1-4:
  orig_head      original files, weight 1 (as section 5)
  w90 ... w10    png244 and png112 of every training image; real images weight w on the
                 244 version and 1-w on the 112 version, fakes the mirror (1-w, w).
                 w90 equals link_head and w50 equals balanced_head.
Score every variant of the fold's val and test images and the pre-registered FFHQ list,
then compute size cells (FFHQ, imdb_wiki) for every head and JPEG cells (FFHQ) for
orig_head, with one shared cluster bootstrap (2,000 draws, seed 2026).

  .venv/bin/python scripts/explore_weight_sweep.py --backbone dinov3_vitb16 \
      --features runs/experiments/exp_0007/artifacts --out results/explore/dinov3_vitb16 \
      --official-scores runs/experiments/exp_0010/artifacts/scores.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest import explore  # noqa: E402
from src.swaptest.heads import C, MAX_ITER, TOL, FeatureStore, standardization  # noqa: E402
from src.swaptest.scores import annotate, fold_roles, scoring_plan  # noqa: E402
from src.swaptest.stats import LEVELS, SOURCE_BY_GROUP  # noqa: E402

WEIGHTS = {"w90": 0.9, "w70": 0.7, "w50": 0.5, "w30": 0.3, "w10": 0.1}
HEADS = ("orig_head", *WEIGHTS)
TRAINING_VARIANT = {"orig_head": "orig", **{h: "png244" for h in WEIGHTS}}
OFFICIAL_TWIN = {"orig_head": "orig_head", "w90": "link_head", "w50": "balanced_head"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def training_rows(head: str, train: pd.DataFrame):
    ids = train.image_id.tolist()
    labels = train.label.astype(int).to_numpy()
    if head == "orig_head":
        return ids, ["orig"] * len(ids), labels, np.ones(len(ids))
    w = WEIGHTS[head]
    w244 = np.where(labels == 0, w, 1 - w)
    return ids + ids, ["png244"] * len(ids) + ["png112"] * len(ids), np.r_[labels, labels], np.r_[w244, 1 - w244]


def fit(head: str, fold: int, train: pd.DataFrame, store: FeatureStore) -> dict:
    ids, variants, labels, weights = training_rows(head, train)
    x = store.features("cls", ids, variants)
    if head == "orig_head":
        mean, scale = standardization(x)
    else:  # unweighted statistics of both versions, identical for every w (as the intervention heads)
        mean, scale = standardization(x)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit((x - mean) / scale, labels, sample_weight=weights)
    n_iter = int(np.max(model.n_iter_))
    converged = n_iter < MAX_ITER and not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return dict(head=head, fold=fold, mean=mean, scale=scale, model=model, n_iter=n_iter, converged=converged,
                train_rows=len(labels), weight_sum=float(weights.sum()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=REPO_ROOT / ".work/explore")
    parser.add_argument("--official-scores", type=Path)
    parser.add_argument("--folds", default="1,2,3,4")
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args()
    folds_to_fit = [int(f) for f in args.folds.split(",")]
    t0 = time.time()
    result: dict = {"backbone": args.backbone, "spec": "docs/ADDENDUM_20261207.md sections 1-2",
                    "input_sha256": {n: sha256(args.features / n) for n in ("cls.npy", "index.csv.gz")}}

    main_df = pd.read_csv(REPO_ROOT / "manifests/aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    ffhq = {n: pd.read_csv(REPO_ROOT / f"manifests/ffhq_{n}.csv") for n in ("prereg", "dev")}
    cls = np.load(args.features / "cls.npy")
    index = pd.read_csv(args.features / "index.csv.gz", dtype={"ffhq_list": "string"}, keep_default_na=False)
    store = FeatureStore(cls, cls[:, :1], index, main_df, ffhq)

    roles = fold_roles(folds)
    fits, fitted = [], {}
    for fold in folds_to_fit:
        train = main_df[main_df.fold_group.isin([g for g, r in roles[fold].items() if r == "train"])]
        for head in HEADS:
            t = time.time()
            f = fit(head, fold, train, store)
            fitted[head, fold] = f
            fits.append({k: f[k] for k in ("head", "fold", "n_iter", "converged", "train_rows", "weight_sum")}
                        | {"seconds": round(time.time() - t, 1)})
            print(f"fit {head} fold {fold}: {fits[-1]['seconds']} s, n_iter {f['n_iter']}", flush=True)
    fits = pd.DataFrame(fits)
    result["all_converged"] = bool(fits.converged.all())

    plan = scoring_plan(store.plan, main_df, folds)
    plan = plan[(plan["head"] == "link_head") & plan.fold.isin(folds_to_fit)].drop(columns="head")
    parts = []
    for (fold,), part in plan.groupby(["fold"]):
        x = store.features("cls", part.image_id, part.variant)
        for head in HEADS:
            f = fitted[head, fold]
            parts.append(part.assign(head=head, logit=f["model"].decision_function((x - f["mean"]) / f["scale"])))
    scores = pd.concat(parts, ignore_index=True)[["image_id", "variant", "head", "fold", "logit"]]
    args.work.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.work / f"scores_{args.backbone}.csv.gz", index=False)
    result["score_rows"] = len(scores)

    if args.official_scores:  # refits of the locked heads must reproduce the official logits
        official = pd.read_csv(args.official_scores)
        check = {}
        for head, twin in OFFICIAL_TWIN.items():
            mine = scores[scores["head"] == head].set_index(["image_id", "variant", "fold"]).logit
            ref = official[official["head"] == twin].set_index(["image_id", "variant", "fold"]).logit
            ref = ref.reindex(mine.index)
            check[head] = {"rows": int(ref.notna().sum()), "max_abs_diff": float(np.nanmax(np.abs(mine - ref)))}
        result["official_reproduction"] = check
        print(json.dumps(check), flush=True)

    annotated = annotate(scores, main_df, folds)
    thr = explore.thresholds(annotated, folds, TRAINING_VARIANT, HEADS, folds_to_fit)

    specs = [explore.swap_specs(h, "size", rs, LEVELS["size"], backbone=args.backbone)
             for h in HEADS for rs in ("ffhq", "imdb_wiki")]
    specs.append(explore.swap_specs("orig_head", "jpeg", "ffhq", LEVELS["jpeg"], backbone=args.backbone))
    specs = pd.concat(specs, ignore_index=True)
    pools = explore.populations(main_df, ffhq["prereg"])
    logits = scores.set_index(["image_id", "variant", "head", "fold"]).logit
    t = time.time()
    run = explore.auroc_cells(logits, specs, pools, replicates=args.replicates)
    result["bootstrap_seconds"] = round(time.time() - t, 1)

    summaries, blocks = [], {}
    for (head, factor, rs), _ in specs.groupby(["head", "factor", "real_source"], sort=False):
        mask = ((run.cells["head"] == head) & (run.cells.factor == factor) & (run.cells.real_source == rs)).to_numpy()
        p, d = explore.four_cells(run, mask, 4)
        blocks[head, factor, rs] = (p, d)
        for name, values in explore.quantities(p).items():
            summaries += explore.summarize(values, explore.quantities(d)[name], backbone=args.backbone,
                                           head=head, factor=factor, real_source=rs, quantity=name)
    # Primary: D = G(w90) - G(w10), and the adjacent steps, per real source.
    order = list(WEIGHTS)
    for rs in ("ffhq", "imdb_wiki"):
        g = {h: (explore.quantities(blocks[h, "size", rs][0])["swap_gap"],
                 explore.quantities(blocks[h, "size", rs][1])["swap_gap"]) for h in order}
        summaries += explore.summarize(g["w90"][0] - g["w10"][0], g["w90"][1] - g["w10"][1],
                                       backbone=args.backbone, head="w90-w10", factor="size",
                                       real_source=rs, quantity="D")
        steps = np.sum([g[a][0] > g[b][0] for a, b in zip(order, order[1:])], axis=0)
        result[f"steps_decreasing_{rs}"] = dict(zip(map(str, explore.GROUPS), steps.tolist()))
    summary = pd.DataFrame(summaries)

    cells = run.cells.assign(ci95_low=np.quantile(run.draws, .025, axis=0),
                             ci95_high=np.quantile(run.draws, .975, axis=0))
    thr_map = thr.set_index(["head", "fold"]).threshold
    op_rows = []
    for c in cells.itertuples(index=False):
        t_ = thr_map[c.head, c.fold]
        r = logits.reindex(pd.MultiIndex.from_arrays([pools[c.real_pop, c.real_group][0], [c.real_variant] * len(pools[c.real_pop, c.real_group][0]), [c.head] * len(pools[c.real_pop, c.real_group][0]), [c.fold] * len(pools[c.real_pop, c.real_group][0])])).to_numpy()
        f = logits.reindex(pd.MultiIndex.from_arrays([pools[c.fake_pop, c.fake_group][0], [c.fake_variant] * len(pools[c.fake_pop, c.fake_group][0]), [c.head] * len(pools[c.fake_pop, c.fake_group][0]), [c.fold] * len(pools[c.fake_pop, c.fake_group][0])])).to_numpy()
        op_rows.append(dict(head=c.head, factor=c.factor, real_source=c.real_source, fold_group=c.fold_group,
                            cell=c.cell, threshold=t_, apcer=float(np.mean(f <= t_)), bpcer=float(np.mean(r > t_))))
    operating = pd.DataFrame(op_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    fits.to_csv(args.out / "fits.csv", index=False)
    thr.to_csv(args.out / "thresholds.csv", index=False)
    cells.to_csv(args.out / "cells.csv", index=False)
    summary.to_csv(args.out / "quantities.csv", index=False)
    operating.to_csv(args.out / "operating.csv", index=False)
    np.save(args.work / f"draws_{args.backbone}.npy", run.draws)
    result["seconds"] = round(time.time() - t0, 1)
    (args.out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
