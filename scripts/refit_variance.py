"""Refit variance of the DINOv3 ViT-B/16 head results (docs/ADDENDUM_20261210.md section 9; post hoc).

Each replicate resamples the training images of every fold by person_cluster (multinomial cluster counts
used as sample weights), refits the original head, the linked head (w = 0.9) and the balanced head (w = 0.5),
rescores the fixed test cells, and draws one cluster bootstrap of the test images (seed = replicate). The
spread of the refit-only point estimates is the refit variance; the joint draws (refit and test resampling
together) give intervals that include it. Quantities, on FFHQ reals: original-head resolution and JPEG swap
gaps (equal mean over groups 1-4) and the intervention reduction G(linked) - G(balanced), per group and mean.

    .venv/bin/python scripts/refit_variance.py --features runs/experiments/exp_0007/artifacts --replicates 200 \
        [--start 0 --stop 200] --out results/explore/refit_dinov3_vitb16
"""
from __future__ import annotations

import argparse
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
from src.swaptest.scores import fold_roles, scoring_plan  # noqa: E402
from src.swaptest.stats import LEVELS  # noqa: E402

HEADS = {"orig_head": None, "w90": 0.9, "w50": 0.5}


def rows_for(head, train, counts):
    ids = train.image_id.tolist()
    labels = train.label.astype(int).to_numpy()
    if head == "orig_head":
        return ids, ["orig"] * len(ids), labels, counts.astype(float)
    w = HEADS[head]
    w244 = np.where(labels == 0, w, 1 - w)
    return (ids + ids, ["png244"] * len(ids) + ["png112"] * len(ids), np.r_[labels, labels],
            np.r_[w244 * counts, (1 - w244) * counts])


def fit(head, train, counts, store):
    ids, variants, labels, weights = rows_for(head, train, counts)
    x = store.features("cls", ids, variants)
    mean, scale = standardization(x)
    keep = weights > 0
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit((x[keep] - mean) / scale, labels[keep], sample_weight=weights[keep])
    return mean, scale, model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=200)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    args = p.parse_args()
    stop = args.stop if args.stop is not None else args.replicates
    main_df = pd.read_csv(REPO_ROOT / "manifests/aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    ffhq = {n: pd.read_csv(REPO_ROOT / f"manifests/ffhq_{n}.csv") for n in ("prereg", "dev")}
    cls = np.load(args.features / "cls.npy")
    index = pd.read_csv(args.features / "index.csv.gz", dtype={"ffhq_list": "string"}, keep_default_na=False)
    store = FeatureStore(cls, cls[:, :1], index, main_df, ffhq)
    roles = fold_roles(folds)
    plan = scoring_plan(store.plan, main_df, folds)
    plan = plan[(plan["head"] == "link_head") & plan.fold.isin([1, 2, 3, 4])].drop(columns="head")
    plan_x = {fold: (part, store.features("cls", part.image_id, part.variant)) for (fold,), part in plan.groupby(["fold"])}
    specs = pd.concat([explore.swap_specs(h, "size", "ffhq", LEVELS["size"]) for h in HEADS]
                      + [explore.swap_specs("orig_head", "jpeg", "ffhq", LEVELS["jpeg"])], ignore_index=True)
    pools = explore.populations(main_df, ffhq["prereg"])
    trains = {fold: main_df[main_df.fold_group.isin([g for g, r in roles[fold].items() if r == "train"])].reset_index(drop=True)
              for fold in (1, 2, 3, 4)}
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in range(args.start, stop):
        t0 = time.time()
        rng = np.random.default_rng(10_000 + rep)
        parts = []
        for fold in (1, 2, 3, 4):
            train = trains[fold]
            uniq, inv = np.unique(train.person_cluster.to_numpy(), return_inverse=True)
            counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))[inv] if rep > 0 else np.ones(len(train), int)
            part, x = plan_x[fold]
            for head in HEADS:
                mean, scale, model = fit(head, train, counts, store)
                parts.append(part.assign(head=head, logit=model.decision_function((x - mean) / scale)))
        scores = pd.concat(parts, ignore_index=True)
        logits = scores.set_index(["image_id", "variant", "head", "fold"]).logit
        run = explore.auroc_cells(logits, specs, pools, replicates=1, seed=20_000 + rep)
        out = {"replicate": rep}
        for kind, vals in (("refit", run.point), ("joint", run.draws[0])):
            gap = {}
            for head, factor in (("orig_head", "size"), ("w90", "size"), ("w50", "size"), ("orig_head", "jpeg")):
                mask = ((run.cells["head"] == head) & (run.cells.factor == factor)).to_numpy()
                idx = np.flatnonzero(mask)
                g = explore.quantities(vals[idx].reshape(4, 4))["swap_gap"]
                gap[head, factor] = g
            for i, grp in enumerate((1, 2, 3, 4)):
                out[f"{kind}_reduction_g{grp}"] = float(gap["w90", "size"][i] - gap["w50", "size"][i])
            out[f"{kind}_reduction_mean"] = float(np.mean(gap["w90", "size"] - gap["w50", "size"]))
            out[f"{kind}_orig_size_gap"] = float(np.mean(gap["orig_head", "size"]))
            out[f"{kind}_orig_jpeg_gap"] = float(np.mean(gap["orig_head", "jpeg"]))
            out[f"{kind}_linked_gap"] = float(np.mean(gap["w90", "size"]))
            out[f"{kind}_balanced_gap"] = float(np.mean(gap["w50", "size"]))
        rows.append(out)
        pd.DataFrame(rows).to_csv(args.out / f"replicates_{args.start}_{stop}.csv", index=False)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in out.items() if "refit" in k or k == "replicate"}),
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
