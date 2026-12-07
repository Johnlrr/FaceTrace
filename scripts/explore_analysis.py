"""Exploratory analyses of docs/ADDENDUM_20261207.md on one backbone or published detector.

Backbones (sections 1-4, 6): fit per fold 1-4 the heads below on frozen features, score the
val reals (thresholds), the swap cells and the 18 processing paths of the test populations,
then write swap quantities (size: FFHQ, imdb_wiki; JPEG: FFHQ), the weight-sweep contrast
D, per-path error rates with paired bootstrap intervals, and (if present) SDXL-Turbo cells.

  orig_head        original files, weight 1
  w90 ... w10      png244 / png112; real weight w on 244 and 1-w on 112, fakes mirrored
  joint_balanced   png244, jpeg244, png112, jpeg112, weight 0.25 each        (if extracted)
  canon_orig       canon__orig, weight 1; inputs canonicalized at test time  (if extracted)
  canon_joint      canon__ of the four joint variants, 0.25 each            (if extracted)

Detectors (section 5, --detector): the extracted fake logit is the score, the threshold is the
95th percentile on imdb_wiki group 6 (development) original files.

  .venv/bin/python scripts/explore_analysis.py --name dinov3_vitb16 \
      --features runs/experiments/exp_0007/artifacts:cls.npy --features .work/kaggle/out/explore-dinov3b:feats.npy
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
from src.swaptest.explore_variants import PATHS  # noqa: E402
from src.swaptest.heads import C, MAX_ITER, TOL, standardization  # noqa: E402
from src.swaptest.scores import fold_roles  # noqa: E402
from src.swaptest.stats import LEVELS, SOURCE_BY_GROUP, cluster_weights  # noqa: E402

GROUPS = explore.GROUPS
SWEEP = {"w90": 0.9, "w70": 0.7, "w50": 0.5, "w30": 0.3, "w10": 0.1}
JOINT = ("png244", "jpeg244", "png112", "jpeg112")


def head_specs(available: set[str]) -> dict[str, dict]:
    """name -> training rows [(variant, real weight, fake weight)], test prefix, threshold variant."""
    specs = {"orig_head": dict(train=[("orig", 1.0, 1.0)], prefix="", thr="orig")}
    for name, w in SWEEP.items():
        specs[name] = dict(train=[("png244", w, 1 - w), ("png112", 1 - w, w)], prefix="", thr="png244")
    if "jpeg112" in available:
        specs["joint_balanced"] = dict(train=[(v, .25, .25) for v in JOINT], prefix="", thr="png244")
    if "canon__orig" in available:
        specs["canon_orig"] = dict(train=[("canon__orig", 1.0, 1.0)], prefix="canon__", thr="canon__orig")
        specs["canon_joint"] = dict(train=[(f"canon__{v}", .25, .25) for v in JOINT], prefix="canon__",
                                    thr="canon__png244")
    return specs


class Store:
    """Rows of (image_id, variant) over several feature files; png244 of a native 244 px
    image (and its canonicalized form) falls back to the orig row (identical pixels)."""

    def __init__(self, parts: list[tuple[np.ndarray, pd.DataFrame]], native: set[str]) -> None:
        self.x = np.concatenate([a for a, _ in parts]).astype(np.float32, copy=False)
        offsets = np.cumsum([0] + [len(a) for a, _ in parts[:-1]])
        keys = pd.concat([ix[["image_id", "variant"]].assign(row=ix["row"].to_numpy() + o)
                          for (_, ix), o in zip(parts, offsets)], ignore_index=True)
        keys = keys.drop_duplicates(["image_id", "variant"], keep="first")
        self.row = pd.Series(keys.row.to_numpy(), index=pd.MultiIndex.from_frame(keys[["image_id", "variant"]]))
        self.native = native
        self.variants = set(keys.variant)

    def rows(self, ids, variants) -> np.ndarray:
        ids, variants = np.asarray(ids, dtype=object), np.asarray(variants, dtype=object)
        found = self.row.reindex(pd.MultiIndex.from_arrays([ids, variants])).to_numpy(dtype=float).copy()
        miss = np.isnan(found)
        if miss.any():  # fallback for native 244 px images
            alias = np.array([v.replace("png244", "orig") if i in self.native else v
                              for i, v in zip(ids[miss], variants[miss])], dtype=object)
            found[miss] = self.row.reindex(pd.MultiIndex.from_arrays([ids[miss], alias])).to_numpy(dtype=float)
        return found

    def get(self, ids, variants) -> tuple[np.ndarray, np.ndarray]:
        r = self.rows(ids, variants)
        ok = ~np.isnan(r)
        return self.x[r[ok].astype(np.int64)], ok


def fit_head(spec: dict, train: pd.DataFrame, store: Store):
    ids, variants, labels, weights = [], [], [], []
    y = train.label.astype(int).to_numpy()
    for variant, wr, wf in spec["train"]:
        ids += train.image_id.tolist()
        variants += [variant] * len(train)
        labels.append(y)
        weights.append(np.where(y == 0, wr, wf))
    x, ok = store.get(ids, variants)
    if not ok.all():
        raise KeyError(f"missing training features: {int((~ok).sum())} rows, e.g. "
                       f"{np.asarray(ids)[~ok][:2]} {np.asarray(variants)[~ok][:2]}")
    labels, weights = np.concatenate(labels), np.concatenate(weights)
    mean, scale = standardization(x)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit((x - mean) / scale, labels, sample_weight=weights)
    n_iter = int(np.max(model.n_iter_))
    return (mean, scale, model), dict(n_iter=n_iter, rows=len(labels), weight_sum=float(weights.sum()), converged=n_iter < MAX_ITER and not any(
        issubclass(w.category, ConvergenceWarning) for w in caught))


def _ratio(flag, w) -> float:
    """Weighted rate; a (numerator, denominator) pair is a conditional rate."""
    if isinstance(flag, tuple):
        den = np.dot(w, flag[1])
        return np.dot(w, flag[0]) / den if den > 0 else np.nan
    return np.dot(w, flag) / w.sum()


def rate_draws(flags: dict, pools: dict, keys: list, replicates: int, seed: int) -> np.ndarray:
    """Bootstrap draws of weighted means of 0/1 flag vectors; keys index (pop, group) pools."""
    rng = np.random.default_rng(seed)
    out = np.empty((replicates, len(keys)))
    for b in range(replicates):
        w = {k: cluster_weights(pools[k][1], rng) for k in sorted(pools)}
        out[b] = [_ratio(flags[i], w[pk]) for i, pk in enumerate(keys)]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--features", action="append", required=True, help="dir:file.npy (index.csv.gz beside it)")
    p.add_argument("--detector", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--replicates", type=int, default=2000)
    args = p.parse_args()
    out = args.out or REPO_ROOT / "results/explore" / args.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    result: dict = {"name": args.name, "spec": "docs/ADDENDUM_20261207.md", "inputs": {}}

    main_df = pd.read_csv(REPO_ROOT / "manifests/aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests/folds.csv")
    ffhq = pd.read_csv(REPO_ROOT / "manifests/ffhq_prereg.csv")
    parts = []
    for spec in args.features:
        d, name = spec.split(":")
        arr = np.load(Path(d) / name)
        ix = pd.read_csv(Path(d) / "index.csv.gz", usecols=["row", "image_id", "variant"])
        parts.append((arr, ix))
        result["inputs"][spec] = hashlib.sha256(open(Path(d) / name, "rb").read(1 << 24)).hexdigest()[:16]
    native = set(main_df.loc[(main_df.width == 244) & (main_df.height == 244), "image_id"])
    store = Store(parts, native)
    sdxl_ids = sorted(i for i in store.row.index.get_level_values(0).unique() if str(i).startswith("sdxl_turbo/"))
    store.native |= set(sdxl_ids)  # SDXL-Turbo orig is already the 244 px PNG
    pools = explore.populations(main_df, ffhq, {"sdxl_turbo": sdxl_ids} if sdxl_ids else None)
    roles = fold_roles(folds)

    # ---------------------------------------------------------------- scores
    score_parts, fits = [], []
    if args.detector:
        heads, fold_list = {"detector": dict(prefix="", thr="orig")}, [0]
    else:
        heads, fold_list = head_specs(store.variants), list(GROUPS)
    for fold in fold_list:
        if args.detector:
            val_reals = main_df[(main_df.fold_group == 6) & (main_df.label == 0)].image_id.to_numpy()
        else:
            val_g = [g for g, r in roles[fold].items() if r == "val"][0]
            val_reals = main_df[(main_df.fold_group == val_g) & (main_df.label == 0)].image_id.to_numpy()
            train = main_df[main_df.fold_group.isin([g for g, r in roles[fold].items() if r == "train"])]
        test_pops = [("ffhq", 0)] + ([("sdxl_turbo", 0)] if sdxl_ids else []) + (
            [(SOURCE_BY_GROUP[g], g) for g in GROUPS] + [("imdb_wiki", g) for g in GROUPS] if args.detector
            else [(SOURCE_BY_GROUP[fold], fold), ("imdb_wiki", fold)])
        for head, spec in heads.items():
            if args.detector:
                model = None
            else:
                model, info = fit_head(spec, train, store)
                fits.append(dict(head=head, fold=fold, **info))
                print(f"fit {head} fold {fold}: {info}", flush=True)
            req = [(val_reals, [spec["thr"]])] + [(pools[k][0], list(PATHS)) for k in test_pops]
            for ids, paths in req:
                for path in paths:
                    variant = spec["prefix"] + path if path != spec["thr"] else path
                    x, ok = store.get(ids, [variant] * len(ids))
                    if not ok.any():
                        continue
                    logit = x[:, 0] if model is None else model[2].decision_function((x - model[0]) / model[1])
                    score_parts.append(pd.DataFrame({"image_id": np.asarray(ids)[ok], "variant": path,
                                                     "head": head, "fold": fold, "logit": logit}))
    scores = pd.concat(score_parts, ignore_index=True).drop_duplicates(["image_id", "variant", "head", "fold"])
    logits = scores.set_index(["image_id", "variant", "head", "fold"]).logit
    result["score_rows"] = len(scores)
    if fits:
        fits = pd.DataFrame(fits)
        fits.to_csv(out / "fits.csv", index=False)
        result["all_converged"] = bool(fits.converged.all())

    # ---------------------------------------------------------------- thresholds
    thr = {}
    for (head, fold), _ in scores.groupby(["head", "fold"]):
        spec = heads[head]
        if args.detector:
            ids = main_df[(main_df.fold_group == 6) & (main_df.label == 0)].image_id.to_numpy()
        else:
            val_g = [g for g, r in roles[fold].items() if r == "val"][0]
            ids = main_df[(main_df.fold_group == val_g) & (main_df.label == 0)].image_id.to_numpy()
        v = logits.reindex(pd.MultiIndex.from_arrays([ids, [spec["thr"]] * len(ids), [head] * len(ids),
                                                      [fold] * len(ids)])).dropna().to_numpy()
        thr[head, fold] = float(np.quantile(v, explore.THRESHOLD_QUANTILE))
    pd.Series(thr).rename_axis(["head", "fold"]).rename("threshold").to_csv(out / "thresholds.csv")
    if args.detector:  # addendum 8.1: scores within 2e-4 of the threshold (twice the adapter deviation)
        t_all = scores.apply(lambda r: thr[r["head"], r["fold"]], axis=1).to_numpy()
        result["near_threshold_2e-4"] = int((np.abs(scores.logit.to_numpy() - t_all) < 2e-4).sum())
        result["scored_rows"] = len(scores)

    # ---------------------------------------------------------------- swap cells
    fold_of = (lambda g: 0) if args.detector else None
    specs = []
    for head in heads:
        for rs in ("ffhq", "imdb_wiki"):
            specs.append(explore.swap_specs(head, "size", rs, LEVELS["size"], fold_of_group=fold_of, name=args.name))
        specs.append(explore.swap_specs(head, "jpeg", "ffhq", LEVELS["jpeg"], fold_of_group=fold_of, name=args.name))
        if sdxl_ids:
            for factor in ("size", "jpeg"):
                specs.append(explore.swap_specs(head, factor, "ffhq", LEVELS[factor], groups=fold_list,
                                                fold_of_group=lambda g: g, fake_pop_of_group=lambda g: ("sdxl_turbo", 0),
                                                name=args.name, fake="sdxl_turbo"))
    specs = pd.concat(specs, ignore_index=True)
    specs["fake"] = specs.get("fake", pd.Series(index=specs.index, dtype=object)).fillna("aiface4")
    run = explore.auroc_cells(logits, specs, pools, replicates=args.replicates)
    summ, blocks = [], {}
    for (head, factor, rs, fake), _ in specs.groupby(["head", "factor", "real_source", "fake"], sort=False):
        mask = ((run.cells["head"] == head) & (run.cells.factor == factor) & (run.cells.real_source == rs)
                & (run.cells.fake == fake)).to_numpy()
        grp = fold_list if fake == "sdxl_turbo" else list(GROUPS)
        pt, dr = explore.four_cells(run, mask, len(grp))
        blocks[head, factor, rs, fake] = (pt, dr)
        qp, qd = explore.quantities(pt), explore.quantities(dr)
        for qn in qp:
            summ += explore.summarize(qp[qn], qd[qn], grp, name=args.name, head=head, factor=factor,
                                      real_source=rs, fake=fake, quantity=qn)
    if not args.detector:
        for rs in ("ffhq", "imdb_wiki"):
            g90 = [explore.quantities(x)["swap_gap"] for x in blocks["w90", "size", rs, "aiface4"]]
            g10 = [explore.quantities(x)["swap_gap"] for x in blocks["w10", "size", rs, "aiface4"]]
            summ += explore.summarize(g90[0] - g10[0], g90[1] - g10[1], name=args.name, head="w90-w10",
                                      factor="size", real_source=rs, fake="aiface4", quantity="D")
    pd.DataFrame(summ).to_csv(out / "quantities.csv", index=False)
    run.cells.assign(ci95_low=np.quantile(run.draws, .025, axis=0),
                     ci95_high=np.quantile(run.draws, .975, axis=0)).to_csv(out / "cells.csv", index=False)

    # ---------------------------------------------------------------- per-path error rates
    flags, keys, meta, mats = [], [], [], {}
    for head in heads:
        for fold in fold_list:
            t = thr[head, fold]
            fake_pops = [(SOURCE_BY_GROUP[g], g) for g in GROUPS] if args.detector else [(SOURCE_BY_GROUP[fold], fold)]
            if sdxl_ids:
                fake_pops.append(("sdxl_turbo", 0))
            real_pops = [("ffhq", 0)] + ([("imdb_wiki", g) for g in GROUPS] if args.detector else [("imdb_wiki", fold)])
            for pop in fake_pops + real_pops:
                ids = pools[pop][0]
                mat = np.full((len(ids), len(PATHS)), np.nan)
                for j, path in enumerate(PATHS):
                    mat[:, j] = logits.reindex(pd.MultiIndex.from_arrays(
                        [ids, [path] * len(ids), [head] * len(ids), [fold] * len(ids)])).to_numpy()
                is_fake = pop[0] != "ffhq" and pop[0] != "imdb_wiki"
                group = pop[1] if pop[1] else fold
                mats[head, fold, pop] = mat
                for factor, lv in LEVELS.items():  # addendum 8.1: paired logit shift F - R per class
                    jr, jf = PATHS.index(lv["R"]), PATHS.index(lv["F"])
                    both = ~np.isnan(mat[:, jr]) & ~np.isnan(mat[:, jf])
                    if not both.all():
                        continue
                    r_, f_ = mat[:, jr], mat[:, jf]
                    for metric, values in (("shift_mean", f_ - r_), ("to_fake", ((r_ <= t) & (f_ > t)).astype(float)),
                                           ("to_real", ((r_ > t) & (f_ <= t)).astype(float))):
                        flags.append(values); keys.append(pop)
                        meta.append(dict(head=head, fold=fold, group=group, pop=pop[0], path=factor, metric=metric))
                for j, path in enumerate(PATHS):
                    if np.isnan(mat[:, j]).all():
                        continue
                    err = (mat[:, j] <= t) if is_fake else (mat[:, j] > t)
                    flags.append(err.astype(float)); keys.append(pop)
                    meta.append(dict(head=head, fold=fold, group=group, pop=pop[0], path=path,
                                     metric="apcer" if is_fake else "bpcer"))
                if is_fake:
                    base = mat[:, 0] > t  # detected at png244
                    for j, path in enumerate(PATHS[1:], start=1):
                        flip = base & (mat[:, j] <= t)
                        flags.append((flip.astype(float), base.astype(float))); keys.append(pop)
                        meta.append(dict(head=head, fold=fold, group=group, pop=pop[0], path=path, metric="flip_to_accept"))
                    acc = np.nan_to_num(mat, nan=np.inf) <= t
                    for k in range(1, len(PATHS) + 1):
                        flags.append(acc[:, :k].any(axis=1).astype(float)); keys.append(pop)
                        meta.append(dict(head=head, fold=fold, group=group, pop=pop[0], path=f"any_first_{k}",
                                         metric="any_accept"))
    if "orig_head" in heads:  # addendum 8.1: per-image best of 18 paths, on fakes both heads catch at png244
        for head in heads:
            if head == "orig_head":
                continue
            for (h, fold, pop), mat in list(mats.items()):
                if h != head or pop[0] in ("ffhq", "imdb_wiki"):
                    continue
                ref, t, t0_ = mats["orig_head", fold, pop], thr[head, fold], thr["orig_head", fold]
                both = (mat[:, 0] > t) & (ref[:, 0] > t0_)
                ev_h = (np.nan_to_num(mat, nan=np.inf) <= t).any(axis=1) & both
                ev_o = (np.nan_to_num(ref, nan=np.inf) <= t0_).any(axis=1) & both
                for name, ev in ((head, ev_h), (f"orig_head|vs:{head}", ev_o)):
                    flags.append((ev.astype(float), both.astype(float))); keys.append(pop)
                    meta.append(dict(head=name, fold=fold, group=pop[1] if pop[1] else fold, pop=pop[0],
                                     path=f"vs:{head}", metric="evade_given_both_detected"))
    point = np.array([_ratio(f, np.ones(len(f[0] if isinstance(f, tuple) else f))) for f in flags])
    draws = rate_draws(flags, pools, keys, args.replicates, 2026)
    rates = pd.DataFrame(meta).assign(estimate=point, ci95_low=np.nanquantile(draws, .025, axis=0),
                                      ci95_high=np.nanquantile(draws, .975, axis=0))
    rates.to_csv(out / "rates.csv", index=False)
    # group means over the four AI-Face sources (or folds for SDXL / FFHQ / imdb), and worst path
    agg = []
    meta_df = pd.DataFrame(meta)
    for (head, pop_kind, metric), sub in meta_df.assign(
            pop_kind=np.where(meta_df["pop"].isin(["ffhq", "imdb_wiki", "sdxl_turbo"]), meta_df["pop"], "aiface4")
    ).groupby(["head", "pop_kind", "metric"], sort=False):
        paths = list(dict.fromkeys(sub.path))
        mean_pt, mean_dr = [], []
        for path in paths:
            idx = sub.index[sub.path == path].to_numpy()
            mean_pt.append(point[idx].mean())
            mean_dr.append(draws[:, idx].mean(axis=1))
            agg.append(dict(head=head, pop=pop_kind, metric=metric, path=path, estimate=mean_pt[-1],
                            ci95_low=np.quantile(mean_dr[-1], .025), ci95_high=np.quantile(mean_dr[-1], .975)))
        if metric in ("apcer", "bpcer"):
            worst_pt, worst_dr = np.max(mean_pt), np.max(np.stack(mean_dr), axis=0)
            agg.append(dict(head=head, pop=pop_kind, metric=metric, path="worst", estimate=worst_pt,
                            ci95_low=np.quantile(worst_dr, .025), ci95_high=np.quantile(worst_dr, .975),
                            worst_path=paths[int(np.argmax(mean_pt))]))
            if head != "orig_head" and "orig_head" in heads:
                ref = meta_df.index[(meta_df["head"] == "orig_head") & (meta_df.metric == metric) & (
                    np.where(meta_df["pop"].isin(["ffhq", "imdb_wiki", "sdxl_turbo"]), meta_df["pop"], "aiface4") == pop_kind)]
                ref_paths = list(dict.fromkeys(meta_df.loc[ref, "path"]))
                ref_dr = np.max(np.stack([draws[:, ref[meta_df.loc[ref, "path"].to_numpy() == q]].mean(axis=1)
                                          for q in ref_paths]), axis=0)
                ref_pt = max(point[ref[meta_df.loc[ref, "path"].to_numpy() == q]].mean() for q in ref_paths)
                diff = worst_dr - ref_dr
                agg.append(dict(head=f"{head}-orig_head", pop=pop_kind, metric=metric, path="worst",
                                estimate=worst_pt - ref_pt, ci95_low=np.quantile(diff, .025),
                                ci95_high=np.quantile(diff, .975)))
    kind = np.where(meta_df["pop"].isin(["ffhq", "imdb_wiki", "sdxl_turbo"]), meta_df["pop"], "aiface4")
    meta_df = meta_df.assign(pop_kind=kind, unit=meta_df["fold"].astype(str) + "/" + meta_df["pop"])

    def per_source_worst(head, pop_kind, metric):
        sub = meta_df[(meta_df["head"] == head) & (meta_df.pop_kind == pop_kind) & (meta_df.metric == metric)]
        pts, drs = [], []
        for _, u in sub.groupby("unit"):
            idx = u.index.to_numpy()
            pts.append(point[idx].max()); drs.append(draws[:, idx].max(axis=1))
        return (np.mean(pts), np.mean(drs, axis=0)) if pts else (None, None)

    for (head, pop_kind, metric), _ in meta_df[meta_df.metric.isin(["apcer", "bpcer"])].groupby(
            ["head", "pop_kind", "metric"], sort=False):  # addendum 8.1 (ii)
        pt, dr = per_source_worst(head, pop_kind, metric)
        agg.append(dict(head=head, pop=pop_kind, metric=metric, path="worst_per_source", estimate=pt,
                        ci95_low=np.quantile(dr, .025), ci95_high=np.quantile(dr, .975)))
        if head != "orig_head" and "orig_head" in heads:
            rpt, rdr = per_source_worst("orig_head", pop_kind, metric)
            agg.append(dict(head=f"{head}-orig_head", pop=pop_kind, metric=metric, path="worst_per_source",
                            estimate=pt - rpt, ci95_low=np.quantile(dr - rdr, .025), ci95_high=np.quantile(dr - rdr, .975)))
    ev = meta_df[meta_df.metric == "evade_given_both_detected"]
    for (path, pop_kind), sub in ev.groupby(["path", "pop_kind"], sort=False):
        head = path[3:]
        a = sub.index[sub["head"] == head].to_numpy(); b = sub.index[sub["head"] == f"orig_head|vs:{head}"].to_numpy()
        da, db = np.nanmean(draws[:, a], axis=1), np.nanmean(draws[:, b], axis=1)
        agg.append(dict(head=f"{head}-orig_head", pop=pop_kind, metric="evade_given_both_detected", path=path,
                        estimate=np.nanmean(point[a]) - np.nanmean(point[b]), ci95_low=np.nanquantile(da - db, .025),
                        ci95_high=np.nanquantile(da - db, .975)))
    pd.DataFrame(agg).to_csv(out / "rates_mean.csv", index=False)

    # ---------------------------------------------------------------- AUROC on the same path (addendum 8.1)
    def present(pop, path, head, fold):
        ids = pools[pop][0]
        v = logits.reindex(pd.MultiIndex.from_arrays([ids, [path] * len(ids), [head] * len(ids), [fold] * len(ids)]))
        return bool(np.isfinite(v.to_numpy(dtype=float)).all())

    prows = []
    for head in heads:
        for path in PATHS:
            for g in GROUPS:
                fold = 0 if args.detector else g
                fake = (SOURCE_BY_GROUP[g], g)
                for rs, rg in (("imdb_wiki", g), ("ffhq", 0)):
                    if present(fake, path, head, fold) and present((rs, rg), path, head, fold):
                        prows.append(dict(head=head, path=path, real_source=rs, fold_group=g, fold=fold,
                                          real_pop=rs, real_group=rg, real_variant=path, fake_pop=fake[0],
                                          fake_group=g, fake_variant=path))
    pspecs = pd.DataFrame(prows)
    prun = explore.auroc_cells(logits, pspecs, pools, replicates=args.replicates)
    pagg = []
    for (head, path, rs), sub in prun.cells.groupby(["head", "path", "real_source"], sort=False):
        if len(sub) != len(GROUPS):
            continue
        idx = sub.index.to_numpy()
        pt, dr = prun.point[idx].mean(), prun.draws[:, idx].mean(axis=1)
        row = dict(head=head, path=path, real_source=rs, auroc=pt, ci95_low=np.quantile(dr, .025),
                   ci95_high=np.quantile(dr, .975))
        ref = prun.cells.index[(prun.cells["head"] == "orig_head") & (prun.cells.path == path)
                               & (prun.cells.real_source == rs)].to_numpy()
        if head != "orig_head" and len(ref) == len(GROUPS):
            d = dr - prun.draws[:, ref].mean(axis=1)
            row.update(diff_vs_orig=pt - prun.point[ref].mean(), diff_ci95_low=np.quantile(d, .025),
                       diff_ci95_high=np.quantile(d, .975))
        pagg.append(row)
    pd.DataFrame(pagg).to_csv(out / "path_auroc.csv", index=False)
    result["seconds"] = round(time.time() - t0, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
