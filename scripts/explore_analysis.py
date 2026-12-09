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

  canon224_orig    as canon_orig at 224 px (docs/ADDENDUM_20261208.md)     (if extracted)
  canon224_joint   as canon_joint at 224 px                                 (if extracted)
  aug18            all 18 processing paths, weight 1/18 each, both classes  (--aug; docs/ADDENDUM_20261209.md)

Detectors (section 5, --detector): the extracted fake logit is the score, the threshold is the
95th percentile on imdb_wiki group 6 (development) original files.

Addendum 08/12 (docs/ADDENDUM_20261208.md, post hoc), written to rates_mean.csv and extras:
external sources (sdxl_turbo, sdxl_turbo_aligned, pixart_sigma_aligned) as found; mild-path worst
rates and adaptive success (MILD); success within the first k paths of a target-blind order
(--path-order); alternative thresholds (90/99 percent, pooled val variants, ffhq_dev); paired
differences between head pairs (PAIRS) with shared bootstrap draws; per-group same-path AUROC.

Addendum 09/12 (docs/ADDENDUM_20261209.md, post hoc): with --aug, the aug18 head and the pooled18
threshold rule (95th percentile of val reals pooled over all 18 paths) for orig_head and aug18;
for every run, the share of fakes detected unprocessed that are accepted on at least one other path
(accept_given_detected) and the largest per-source rate (suffix _maxsrc) next to the source means.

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
from src.swaptest.explore_variants import EXTERNAL_SOURCES, NULL, PATHS, UNSEEN  # noqa: E402
from src.swaptest.heads import C, MAX_ITER, TOL, standardization  # noqa: E402
from src.swaptest.scores import fold_roles  # noqa: E402
from src.swaptest.stats import LEVELS, SOURCE_BY_GROUP, cluster_weights  # noqa: E402

GROUPS = explore.GROUPS
SWEEP = {"w90": 0.9, "w70": 0.7, "w50": 0.5, "w30": 0.3, "w10": 0.1}
JOINT = ("png244", "jpeg244", "png112", "jpeg112")
MILD = ("png244", "jpeg244", "jpegq100", "jpegq90", "jpegq80", "webpq90", "webpq75", "png200")
PAIRS = (("w50", "w90"), ("joint_balanced", "w90"), ("joint_balanced", "w50"), ("canon_orig", "orig_head"),
         ("canon_joint", "orig_head"), ("canon224_orig", "orig_head"), ("canon224_joint", "orig_head"),
         ("canon224_orig", "canon_orig"), ("canon224_joint", "canon_joint"), ("w90", "orig_head"),
         ("w50", "orig_head"), ("joint_balanced", "orig_head"),
         ("aug18", "orig_head"), ("aug18", "w90"), ("aug18", "joint_balanced"))  # aug18: addendum 09/12
ALT_THRESHOLDS = ("q90", "q99", "pooled", "ffhqdev", "pooled18")
ALT_HEADS = ("orig_head", "detector", "aug18")


def head_specs(available: set[str], aug: bool = False) -> dict[str, dict]:
    """name -> training rows [(variant, real weight, fake weight)], test prefix, threshold variant."""
    specs = {"orig_head": dict(train=[("orig", 1.0, 1.0)], prefix="", thr="orig")}
    if aug:  # addendum 09/12: train on all 18 paths of every training image, threshold on original files
        specs["aug18"] = dict(train=[(q, 1 / len(PATHS), 1 / len(PATHS)) for q in PATHS], prefix="", thr="png244")
    for name, w in SWEEP.items():
        specs[name] = dict(train=[("png244", w, 1 - w), ("png112", 1 - w, w)], prefix="", thr="png244")
    if "jpeg112" in available:
        specs["joint_balanced"] = dict(train=[(v, .25, .25) for v in JOINT], prefix="", thr="png244")
    if "canon__orig" in available:
        specs["canon_orig"] = dict(train=[("canon__orig", 1.0, 1.0)], prefix="canon__", thr="canon__orig")
        specs["canon_joint"] = dict(train=[(f"canon__{v}", .25, .25) for v in JOINT], prefix="canon__",
                                    thr="canon__png244")
    if "canon224__orig" in available:
        specs["canon224_orig"] = dict(train=[("canon224__orig", 1.0, 1.0)], prefix="canon224__", thr="canon224__orig")
        specs["canon224_joint"] = dict(train=[(f"canon224__{v}", .25, .25) for v in JOINT], prefix="canon224__",
                                       thr="canon224__png244")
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
    p.add_argument("--external", action="store_true", help="score the external sources found in the features")
    p.add_argument("--path-order", default="", help="comma list: target-blind path order (addendum 08/12 section 3)")
    p.add_argument("--aug", action="store_true", help="add the aug18 head and pooled18 thresholds (addendum 09/12)")
    p.add_argument("--heads", default="", help="comma list: keep only these heads (default: all available)")
    p.add_argument("--extra", action="store_true",
                   help="score the null set and unseen storage paths where present (addendum 09/12 section 6)")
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
    all_ids = store.row.index.get_level_values(0).unique()
    ext = {src: sorted(i for i in all_ids if str(i).startswith(src + "/")) for src in EXTERNAL_SOURCES}
    ext = {src: ids for src, ids in ext.items() if ids and (args.external or src == "sdxl_turbo")}
    excluded_path = REPO_ROOT / "results/explore/ext_excluded.csv"  # addendum 08/12 section 6: alignment geometry only
    if excluded_path.exists():
        excluded = set(pd.read_csv(excluded_path).image_id)
        ext = {src: [i for i in ids if i not in excluded] for src, ids in ext.items()}
        ext = {src: ids for src, ids in ext.items() if len(ids) >= 100}
    result["external_images"] = {src: len(ids) for src, ids in ext.items()}
    for ids in ext.values():
        store.native |= set(ids)  # external orig is already the 244 px PNG
    sdxl_ids = [i for ids in ext.values() for i in ids]
    pools = explore.populations(main_df, ffhq, ext or None)
    ext_pops = [(src, 0) for src in ext]
    kinds = ["ffhq", "imdb_wiki", *ext]
    result["external"] = {src: len(ids) for src, ids in ext.items()}
    ffhq_dev_ids = pd.read_csv(REPO_ROOT / "manifests/ffhq_dev.csv").image_id.to_numpy()
    order = [q for q in args.path_order.split(",") if q]
    if order and sorted(order) != sorted(PATHS):
        raise ValueError(f"--path-order must permute the 18 paths, got {order}")
    result["path_order"] = order
    roles = fold_roles(folds)

    # ---------------------------------------------------------------- scores
    score_parts, fits = [], []
    if args.detector:
        heads, fold_list = {"detector": dict(prefix="", thr="orig")}, [0]
    else:
        heads, fold_list = head_specs(store.variants, args.aug), list(GROUPS)
        if args.heads:
            keep = args.heads.split(",")
            heads = {h: s for h, s in heads.items() if h in keep}
            if sorted(heads) != sorted(keep):
                raise ValueError(f"unknown heads in --heads: {sorted(set(keep) - set(heads))}")
    result["heads"] = list(heads)
    extra = [v for v in (*NULL, *UNSEEN) if v in store.variants] if args.extra else []
    result["extra_paths"] = extra
    for fold in fold_list:
        if args.detector:
            val_reals = main_df[(main_df.fold_group == 6) & (main_df.label == 0)].image_id.to_numpy()
        else:
            val_g = [g for g, r in roles[fold].items() if r == "val"][0]
            val_reals = main_df[(main_df.fold_group == val_g) & (main_df.label == 0)].image_id.to_numpy()
            train = main_df[main_df.fold_group.isin([g for g, r in roles[fold].items() if r == "train"])]
        test_pops = [("ffhq", 0)] + ext_pops + (
            [(SOURCE_BY_GROUP[g], g) for g in GROUPS] + [("imdb_wiki", g) for g in GROUPS] if args.detector
            else [(SOURCE_BY_GROUP[fold], fold), ("imdb_wiki", fold)])
        for head, spec in heads.items():
            if args.detector:
                model = None
            else:
                model, info = fit_head(spec, train, store)
                fits.append(dict(head=head, fold=fold, **info))
                print(f"fit {head} fold {fold}: {info}", flush=True)
            thr_variants = [spec["thr"]]
            if spec["thr"] in ("orig", "png244") and not args.detector:  # addendum 08/12 section 4 (b)
                thr_variants = list(dict.fromkeys([spec["thr"], "orig", "png244", "jpeg244", "png112"]))
                if args.aug and head in ALT_HEADS:  # addendum 09/12: val reals on every path (pooled18)
                    thr_variants = list(dict.fromkeys(thr_variants + list(PATHS)))
            req = [(val_reals, thr_variants), (ffhq_dev_ids, ["png244"])] + [(pools[k][0], list(PATHS) + extra) for k in test_pops]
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
    def val_ids(fold):
        if args.detector:
            return main_df[(main_df.fold_group == 6) & (main_df.label == 0)].image_id.to_numpy()
        val_g = [g for g, r in roles[fold].items() if r == "val"][0]
        return main_df[(main_df.fold_group == val_g) & (main_df.label == 0)].image_id.to_numpy()

    def head_logits(ids, variant, head, fold):
        return logits.reindex(pd.MultiIndex.from_arrays([ids, [variant] * len(ids), [head] * len(ids),
                                                         [fold] * len(ids)])).dropna().to_numpy()

    thr, alt_thr, alt_n = {}, {}, {}
    for (head, fold), _ in scores.groupby(["head", "fold"]):
        spec, ids = heads[head], val_ids(fold)
        v = head_logits(ids, spec["thr"], head, fold)
        thr[head, fold] = float(np.quantile(v, explore.THRESHOLD_QUANTILE))
        if head not in ALT_HEADS:
            continue
        alt_thr["q90", head, fold] = float(np.quantile(v, 0.90))  # addendum 08/12 section 4
        alt_thr["q99", head, fold] = float(np.quantile(v, 0.99))
        alt_n["q90", head, fold] = alt_n["q99", head, fold] = len(v)
        pooled = [head_logits(ids, q, head, fold) for q in ("orig", "png244", "jpeg244", "png112")]
        if not args.detector and all(len(x) for x in pooled):
            alt_thr["pooled", head, fold] = float(np.quantile(np.concatenate(pooled), explore.THRESHOLD_QUANTILE))
            alt_n["pooled", head, fold] = sum(len(x) for x in pooled)
        if args.aug:  # addendum 09/12: 95th percentile over val reals on all 18 paths
            pooled18 = [head_logits(ids, q, head, fold) for q in PATHS]
            if all(len(x) == len(ids) for x in pooled18):
                alt_thr["pooled18", head, fold] = float(np.quantile(np.concatenate(pooled18), explore.THRESHOLD_QUANTILE))
                alt_n["pooled18", head, fold] = sum(len(x) for x in pooled18)
            else:
                print(f"pooled18 skipped for {head}/{fold}: {[len(x) for x in pooled18]} of {len(ids)}", flush=True)
        dev = head_logits(ffhq_dev_ids, "png244", head, fold)
        if len(dev) == len(ffhq_dev_ids):  # every development image, or no FFHQ-dev threshold at all
            alt_thr["ffhqdev", head, fold] = float(np.quantile(dev, explore.THRESHOLD_QUANTILE))
            alt_n["ffhqdev", head, fold] = len(dev)
        elif len(dev):
            print(f"ffhqdev threshold skipped for {head}/{fold}: {len(dev)} of {len(ffhq_dev_ids)} images", flush=True)
    pd.Series(thr).rename_axis(["head", "fold"]).rename("threshold").to_csv(out / "thresholds.csv")
    if alt_thr:
        pd.DataFrame({"threshold": pd.Series(alt_thr), "n_images": pd.Series(alt_n)}).rename_axis(
            ["rule", "head", "fold"]).to_csv(out / "thresholds_alt.csv")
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
        for src in ext:
            for factor in ("size", "jpeg"):
                specs.append(explore.swap_specs(head, factor, "ffhq", LEVELS[factor], groups=fold_list,
                                                fold_of_group=lambda g: g, fake_pop_of_group=lambda g, s=src: (s, 0),
                                                name=args.name, fake=src))
    specs = pd.concat(specs, ignore_index=True)
    specs["fake"] = specs.get("fake", pd.Series(index=specs.index, dtype=object)).fillna("aiface4")
    run = explore.auroc_cells(logits, specs, pools, replicates=args.replicates)
    summ, blocks = [], {}
    for (head, factor, rs, fake), _ in specs.groupby(["head", "factor", "real_source", "fake"], sort=False):
        mask = ((run.cells["head"] == head) & (run.cells.factor == factor) & (run.cells.real_source == rs)
                & (run.cells.fake == fake)).to_numpy()
        grp = fold_list if fake in ext else list(GROUPS)
        pt, dr = explore.four_cells(run, mask, len(grp))
        blocks[head, factor, rs, fake] = (pt, dr)
        qp, qd = explore.quantities(pt), explore.quantities(dr)
        for qn in qp:
            summ += explore.summarize(qp[qn], qd[qn], grp, name=args.name, head=head, factor=factor,
                                      real_source=rs, fake=fake, quantity=qn)
    if not args.detector and "w90" in heads and "w10" in heads:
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
    mild_cols = [PATHS.index(q) for q in MILD]
    order_cols = [PATHS.index(q) for q in order]

    def add(values, key, **m):
        flags.append(values); keys.append(key); meta.append(m)

    def threshold_rules(head, fold):
        rules = [("", thr[head, fold])]
        return rules + [(f"@{r}", alt_thr[r, head, fold]) for r in ALT_THRESHOLDS if (r, head, fold) in alt_thr]

    for head in heads:
        for fold in fold_list:
            fake_pops = ([(SOURCE_BY_GROUP[g], g) for g in GROUPS] if args.detector else [(SOURCE_BY_GROUP[fold], fold)])
            fake_pops = fake_pops + ext_pops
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
                base_meta = dict(fold=fold, group=group, pop=pop[0])
                for suffix, t in threshold_rules(head, fold):
                    hname = head + suffix
                    if not suffix:
                        for factor, lv in LEVELS.items():  # addendum 8.1: paired logit shift F - R per class
                            jr, jf = PATHS.index(lv["R"]), PATHS.index(lv["F"])
                            both = ~np.isnan(mat[:, jr]) & ~np.isnan(mat[:, jf])
                            if not both.all():
                                continue
                            r_, f_ = mat[:, jr], mat[:, jf]
                            for metric, values in (("shift_mean", f_ - r_), ("to_fake", ((r_ <= t) & (f_ > t)).astype(float)),
                                                   ("to_real", ((r_ > t) & (f_ <= t)).astype(float))):
                                add(values, pop, head=hname, path=factor, metric=metric, **base_meta)
                    for j, path in enumerate(PATHS):
                        if np.isnan(mat[:, j]).all():
                            continue
                        err = (mat[:, j] <= t) if is_fake else (mat[:, j] > t)
                        add(err.astype(float), pop, head=hname, path=path, metric="apcer" if is_fake else "bpcer", **base_meta)
                    if not is_fake:
                        continue
                    acc = np.nan_to_num(mat, nan=np.inf) <= t
                    if not suffix:
                        base = mat[:, 0] > t  # detected at png244
                        for j, path in enumerate(PATHS[1:], start=1):
                            flip = base & (mat[:, j] <= t)
                            add((flip.astype(float), base.astype(float)), pop, head=hname, path=path,
                                metric="flip_to_accept", **base_meta)
                        gain = base & acc[:, 1:].any(axis=1)  # addendum 09/12: attack gain on detected fakes
                        add((gain.astype(float), base.astype(float)), pop, head=hname, path="any_first_18",
                            metric="accept_given_detected", **base_meta)
                        for k in range(1, len(PATHS) + 1):
                            add(acc[:, :k].any(axis=1).astype(float), pop, head=hname, path=f"any_first_{k}",
                                metric="any_accept", **base_meta)
                        if order and head in ("orig_head", "detector"):  # addendum 08/12 section 3
                            for k in range(1, len(order_cols) + 1):
                                add(acc[:, order_cols[:k]].any(axis=1).astype(float), pop, head=hname,
                                    path=f"order_{k}", metric="any_accept", **base_meta)
                    else:
                        add(acc.any(axis=1).astype(float), pop, head=hname, path="any_first_18", metric="any_accept",
                            **base_meta)
                    add(acc[:, mild_cols].any(axis=1).astype(float), pop, head=hname, path="any_mild",
                        metric="any_accept", **base_meta)  # addendum 08/12 section 2
                if extra:  # addendum 09/12 section 6: null search and unseen paths, primary threshold
                    t = thr[head, fold]
                    xm = {q: logits.reindex(pd.MultiIndex.from_arrays(
                        [ids, [q] * len(ids), [head] * len(ids), [fold] * len(ids)])).to_numpy() for q in extra}
                    sets = {"null": [q for q in NULL if q in xm and not np.isnan(xm[q]).all()],
                            "unseen": [q for q in UNSEEN if q in xm and not np.isnan(xm[q]).all()]}
                    kind = "apcer" if is_fake else "bpcer"
                    if is_fake:
                        hit0 = mat[:, 0] <= t
                        hit_paths = (np.nan_to_num(mat, nan=np.inf) <= t)
                    else:
                        hit0 = mat[:, 0] > t
                        hit_paths = (np.nan_to_num(mat, nan=-np.inf) > t)
                        add(hit_paths.any(axis=1).astype(float), pop, head=head, path="any_first_18",
                            metric="any_reject", **base_meta)
                    any_metric = "any_accept" if is_fake else "any_reject"
                    for name, qs in sets.items():
                        if not qs:
                            continue
                        xs = np.stack([xm[q] for q in qs], axis=1)
                        hits = (np.nan_to_num(xs, nan=np.inf) <= t) if is_fake else (np.nan_to_num(xs, nan=-np.inf) > t)
                        for j, q in enumerate(qs):
                            if not np.isnan(xs[:, j]).all():
                                add(hits[:, j].astype(float), pop, head=head, path=q, metric=f"{kind}_{name}", **base_meta)
                        tag = f"any_{name}_{len(qs) + 1}"
                        add((hit0 | hits.any(axis=1)).astype(float), pop, head=head, path=tag, metric=any_metric,
                            **base_meta)
                        if is_fake:
                            det = ~hit0
                            add(((det & hits.any(axis=1)).astype(float), det.astype(float)), pop, head=head, path=tag,
                                metric="accept_given_detected", **base_meta)
    pairs = [(a, b) for a, b in PAIRS if a in heads and b in heads]
    if "orig_head" in heads:  # addendum 8.1 and 08/12 section 1: per-image best of 18 paths, on fakes both heads catch
        refs = [("orig_head", h) for h in heads if h != "orig_head"] + [(b, a) for a, b in pairs if b != "orig_head"]
        for ref_head, head in refs:
            for (h, fold, pop), mat in list(mats.items()):
                if h != head or pop[0] in ("ffhq", "imdb_wiki"):
                    continue
                ref, t, t0_ = mats[ref_head, fold, pop], thr[head, fold], thr[ref_head, fold]
                both = (mat[:, 0] > t) & (ref[:, 0] > t0_)
                ev_h = (np.nan_to_num(mat, nan=np.inf) <= t).any(axis=1) & both
                ev_o = (np.nan_to_num(ref, nan=np.inf) <= t0_).any(axis=1) & both
                tag = "" if ref_head == "orig_head" else f"|ref:{ref_head}"
                for name, ev in ((head, ev_h), (f"{ref_head}|vs:{head}", ev_o)):
                    add((ev.astype(float), both.astype(float)), pop, head=name + tag, fold=fold,
                        group=pop[1] if pop[1] else fold, pop=pop[0], path=f"vs:{head}{tag}",
                        metric="evade_given_both_detected")
    point = np.array([_ratio(f, np.ones(len(f[0] if isinstance(f, tuple) else f))) for f in flags])
    draws = rate_draws(flags, pools, keys, args.replicates, 2026)
    rates = pd.DataFrame(meta).assign(estimate=point, ci95_low=np.nanquantile(draws, .025, axis=0),
                                      ci95_high=np.nanquantile(draws, .975, axis=0))
    rates.to_csv(out / "rates.csv", index=False)

    # ---------------------------------------------------------------- aggregates over sources / folds
    meta_df = pd.DataFrame(meta)
    meta_df = meta_df.assign(pop_kind=np.where(meta_df["pop"].isin(kinds), meta_df["pop"], "aiface4"),
                             unit=meta_df["fold"].astype(str) + "/" + meta_df["pop"])
    index = {k: g.index.to_numpy() for k, g in meta_df.groupby(["head", "pop_kind", "metric", "path"], sort=False)}
    by_hpm = {k: g for k, g in meta_df.groupby(["head", "pop_kind", "metric"], sort=False)}

    def stat(head, pop_kind, metric, kind):
        """(point, draws) of a mean rate over units; kind = path name, worst*, worst_per_source*;
        a kind ending in _maxsrc takes the largest unit (source) instead of the mean (addendum 09/12)."""
        sub = by_hpm.get((head, pop_kind, metric))
        if sub is None:
            return None
        if kind.endswith("_maxsrc"):
            inner = kind[:-len("_maxsrc")]
            pts, drs = [], []
            for _, u in sub.groupby("unit"):
                idx = u.index.to_numpy()
                if inner == "worst_per_source":
                    pts.append(point[idx].max()); drs.append(draws[:, idx].max(axis=1))
                else:
                    hit = u.index[u.path == inner].to_numpy()
                    if len(hit):
                        pts.append(point[hit].mean()); drs.append(draws[:, hit].mean(axis=1))
            if not pts:
                return None
            k = int(np.argmax(pts))
            return pts[k], np.max(np.stack(drs), axis=0)
        mild = kind.endswith("_mild")
        paths = [q for q in dict.fromkeys(sub.path) if not mild or q in MILD]
        if kind.startswith("worst_per_source"):
            pts, drs = [], []
            for _, u in sub[sub.path.isin(paths)].groupby("unit"):
                idx = u.index.to_numpy()
                pts.append(point[idx].max()); drs.append(draws[:, idx].max(axis=1))
            return (np.mean(pts), np.mean(drs, axis=0)) if pts else None
        if kind.startswith("worst"):
            ms = [stat(head, pop_kind, metric, q) for q in paths]
            ms = [(m, q) for m, q in zip(ms, paths) if m is not None]
            if not ms:
                return None
            k = int(np.argmax([m[0][0] for m in ms]))
            return ms[k][0][0], np.max(np.stack([m[0][1] for m in ms]), axis=0), ms[k][1]
        idx = index.get((head, pop_kind, metric, kind))
        if idx is None:
            return None
        return np.nanmean(point[idx]), np.nanmean(draws[:, idx], axis=1)

    def row(head, pop_kind, metric, path, pt, dr, **extra):
        return dict(head=head, pop=pop_kind, metric=metric, path=path, estimate=pt,
                    ci95_low=np.nanquantile(dr, .025), ci95_high=np.nanquantile(dr, .975), **extra)

    agg = []
    for (head, pop_kind, metric), sub in by_hpm.items():
        for path in dict.fromkeys(sub.path):
            pt, dr = stat(head, pop_kind, metric, path)
            agg.append(row(head, pop_kind, metric, path, pt, dr))
        if metric == "any_accept" and pop_kind == "aiface4":  # addendum 09/12: largest source
            w = stat(head, pop_kind, metric, "any_first_18_maxsrc")
            if w is not None:
                agg.append(row(head, pop_kind, metric, "any_first_18_maxsrc", w[0], w[1]))
        if metric not in ("apcer", "bpcer", "apcer_null", "bpcer_null", "apcer_unseen", "bpcer_unseen"):
            continue
        for kind in ("worst", "worst_mild"):
            w = stat(head, pop_kind, metric, kind)
            if w is not None:
                agg.append(row(head, pop_kind, metric, kind, w[0], w[1], worst_path=w[2]))
        for kind in ("worst_per_source", "worst_per_source_mild"):
            w = stat(head, pop_kind, metric, kind)
            if w is not None:
                agg.append(row(head, pop_kind, metric, kind, w[0], w[1]))
        if metric == "apcer" and pop_kind == "aiface4":  # addendum 09/12: largest source, as ISO/IEC 30107-3
            for kind in ("png244_maxsrc", "worst_per_source_maxsrc"):
                w = stat(head, pop_kind, metric, kind)
                if w is not None:
                    agg.append(row(head, pop_kind, metric, kind, w[0], w[1]))
        base = head.split("@")[0]
        if base != "orig_head" and "orig_head" in heads and "@" not in head:  # paired difference to the original head
            for kind in ("worst", "worst_per_source"):
                a, b = stat(head, pop_kind, metric, kind), stat("orig_head", pop_kind, metric, kind)
                if a is not None and b is not None:
                    agg.append(row(f"{head}-orig_head", pop_kind, metric, kind, a[0] - b[0], a[1] - b[1]))
    ev = meta_df[meta_df.metric == "evade_given_both_detected"]
    for (path, pop_kind), sub in ev.groupby(["path", "pop_kind"], sort=False):
        head, _, ref = path[3:].partition("|ref:")
        ref = ref or "orig_head"
        tag = "" if ref == "orig_head" else f"|ref:{ref}"
        a = sub.index[sub["head"] == head + tag].to_numpy(); b = sub.index[sub["head"] == f"{ref}|vs:{head}{tag}"].to_numpy()
        da, db = np.nanmean(draws[:, a], axis=1), np.nanmean(draws[:, b], axis=1)
        agg.append(row(f"{head}-{ref}", pop_kind, "evade_given_both_detected", path,
                       np.nanmean(point[a]) - np.nanmean(point[b]), da - db))
    # addendum 08/12 section 1: paired differences between head pairs
    pair_stats = [("aiface4", "apcer", "png244"), ("aiface4", "apcer", "worst"), ("aiface4", "apcer", "worst_per_source"),
                  ("aiface4", "apcer", "worst_mild"), ("aiface4", "any_accept", "any_first_18"),
                  ("aiface4", "any_accept", "any_mild"), ("imdb_wiki", "bpcer", "worst"),
                  ("imdb_wiki", "bpcer", "worst_mild"), ("ffhq", "bpcer", "worst"), ("imdb_wiki", "bpcer", "png244"),
                  ("ffhq", "bpcer", "png244"), ("aiface4", "accept_given_detected", "any_first_18")]
    pair_stats += [("aiface4", "any_accept", "any_unseen_7"), ("aiface4", "accept_given_detected", "any_unseen_7"),
                   ("aiface4", "apcer_unseen", "worst_per_source"), ("imdb_wiki", "bpcer_unseen", "worst"),
                   ("ffhq", "bpcer_unseen", "worst"), ("imdb_wiki", "any_reject", "any_unseen_7"),
                   ("aiface4", "any_accept", "any_null_18"), ("imdb_wiki", "any_reject", "any_first_18"),
                   ("imdb_wiki", "any_reject", "any_null_18")]  # addendum 09/12 section 6
    pair_stats += [(src, m, k) for src in ext for m, k in (("apcer", "png244"), ("apcer", "worst"),
                                                           ("any_accept", "any_first_18"), ("any_accept", "any_mild"),
                                                           ("any_accept", "any_unseen_7"), ("any_accept", "any_null_18"))]
    for a_head, b_head in pairs:
        for pop_kind, metric, kind in pair_stats:
            a, b = stat(a_head, pop_kind, metric, kind), stat(b_head, pop_kind, metric, kind)
            if a is not None and b is not None:
                agg.append(row(f"{a_head}-{b_head}", pop_kind, metric, kind, a[0] - b[0], a[1] - b[1]))
    if extra:  # addendum 09/12 section 6: storage search minus null search, within a head (shared draws)
        contrasts = [("aiface4", "any_accept", "any_first_18", "any_accept", "any_null_18"),
                     ("aiface4", "accept_given_detected", "any_first_18", "accept_given_detected", "any_null_18"),
                     ("aiface4", "apcer", "worst_per_source", "apcer_null", "worst_per_source"),
                     ("imdb_wiki", "any_reject", "any_first_18", "any_reject", "any_null_18"),
                     ("ffhq", "any_reject", "any_first_18", "any_reject", "any_null_18"),
                     ("imdb_wiki", "bpcer", "worst", "bpcer_null", "worst"),
                     ("ffhq", "bpcer", "worst", "bpcer_null", "worst")]
        contrasts += [(src, m1, "any_first_18", m1, "any_null_18") for src in ext  # addendum 09/12 section 7
                      for m1 in ("any_accept", "accept_given_detected")]
        contrasts += [(src, "apcer", "worst", "apcer_null", "worst") for src in ext]
        for head in heads:
            for pop_kind, m1, k1, m2, k2 in contrasts:
                a, b = stat(head, pop_kind, m1, k1), stat(head, pop_kind, m2, k2)
                if a is not None and b is not None:
                    agg.append(row(f"{head}|storage-null", pop_kind, m1, k1, a[0] - b[0], a[1] - b[1]))
    pd.DataFrame(agg).drop_duplicates(["head", "pop", "metric", "path"]).to_csv(out / "rates_mean.csv", index=False)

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
                for fake_kind, fake in [("aiface4", (SOURCE_BY_GROUP[g], g))] + [(src, (src, 0)) for src in ext]:
                    reals = (("imdb_wiki", g), ("ffhq", 0)) if fake_kind == "aiface4" else (("ffhq", 0),)
                    for rs, rg in reals:
                        if present(fake, path, head, fold) and present((rs, rg), path, head, fold):
                            prows.append(dict(head=head, path=path, real_source=rs, fake_kind=fake_kind, fold_group=g,
                                              fold=fold, real_pop=rs, real_group=rg, real_variant=path,
                                              fake_pop=fake[0], fake_group=fake[1], fake_variant=path))
    pspecs = pd.DataFrame(prows)
    prun = explore.auroc_cells(logits, pspecs, pools, replicates=args.replicates)
    prun.cells.assign(ci95_low=np.quantile(prun.draws, .025, axis=0), ci95_high=np.quantile(prun.draws, .975, axis=0)
                      ).to_csv(out / "path_auroc_cells.csv", index=False)  # addendum 08/12 section 5: per group
    pagg = []
    groups_of = {k: g.index.to_numpy() for k, g in prun.cells.groupby(["head", "path", "real_source", "fake_kind"], sort=False)}
    for (head, path, rs, fk), idx in groups_of.items():
        if len(idx) != len(GROUPS):
            continue
        pt, dr = prun.point[idx].mean(), prun.draws[:, idx].mean(axis=1)
        r = dict(head=head, path=path, real_source=rs, fake=fk, auroc=pt, ci95_low=np.quantile(dr, .025),
                 ci95_high=np.quantile(dr, .975))
        for ref_head, col in (("orig_head", "orig"), ("w90", "w90")):
            ref = groups_of.get((ref_head, path, rs, fk))
            if head != ref_head and ref is not None and len(ref) == len(GROUPS):
                d = dr - prun.draws[:, ref].mean(axis=1)
                r.update({f"diff_vs_{col}": pt - prun.point[ref].mean(), f"diff_vs_{col}_ci95_low": np.quantile(d, .025),
                          f"diff_vs_{col}_ci95_high": np.quantile(d, .975)})
        pagg.append(r)
    pd.DataFrame(pagg).to_csv(out / "path_auroc.csv", index=False)
    result["seconds"] = round(time.time() - t0, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
