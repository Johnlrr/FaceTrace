"""Paired swap-test statistics (PREREGISTRATION.md sections 2 and 6–8).

Consumes saved logits only; never fits a detector. The CLI owns the implementation
freeze guard. This module checks score populations and the development embargo.
The 160 main cells and 48 exploratory Local cells are deliberately separate.
Bootstrap intervals condition on the fitted heads and these fixed source groups.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Collection

import numpy as np
import pandas as pd

from .scores import COLUMNS, HEADS, fold_roles
from .variants import CLEAN_FAKE_SOURCES, VARIANTS

JOIN_KEYS = ("head", "factor", "cell", "fake_source", "real_source", "fold_group")
STATS_COLUMNS = (*JOIN_KEYS, "auroc", "ci_low", "ci_high", "n_real", "n_fake")
CELLS = {"same_R": ("R", "R"), "same_F": ("F", "F"),
         "benchmark": ("R", "F"), "reversed": ("F", "R")}
LEVELS = {"jpeg": {"R": "jpeg244", "F": "png244"},
          "size": {"R": "png244", "F": "png112"}}
SOURCE_BY_GROUP = dict(zip(range(1, 5), CLEAN_FAKE_SOURCES, strict=True))


class AUROCKernel:
    """Tie-aware weighted Mann–Whitney AUROC, with score ordering cached once."""

    def __init__(self, real: np.ndarray, fake: np.ndarray):
        real, fake = np.asarray(real, dtype=float), np.asarray(fake, dtype=float)
        if not len(real) or not len(fake) or not np.isfinite(np.r_[real, fake]).all():
            raise ValueError("AUROC needs nonempty finite real and fake scores")
        levels = np.unique(np.r_[real, fake])
        self.real_groups = np.searchsorted(levels, real)
        self.fake_groups = np.searchsorted(levels, fake)
        self.n_levels = len(levels)

    def __call__(self, real_weights: np.ndarray, fake_weights: np.ndarray) -> float:
        real_weights, fake_weights = np.asarray(real_weights), np.asarray(fake_weights)
        if (real_weights.shape != self.real_groups.shape or fake_weights.shape != self.fake_groups.shape
                or not np.isfinite(np.r_[real_weights, fake_weights]).all()
                or (real_weights < 0).any() or (fake_weights < 0).any()
                or real_weights.sum() <= 0 or fake_weights.sum() <= 0):
            raise ValueError("AUROC weights must be finite, nonnegative and have positive totals")
        r = np.bincount(self.real_groups, weights=real_weights, minlength=self.n_levels)
        f = np.bincount(self.fake_groups, weights=fake_weights, minlength=self.n_levels)
        return float(np.dot(f, np.cumsum(r) - .5 * r) / (r.sum() * f.sum()))


def cluster_weights(keys: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample K of K clusters with replacement; keep all members of each draw."""
    unique, inverse = np.unique(keys, return_inverse=True)
    if not len(unique):
        raise ValueError("empty bootstrap population")
    counts = np.bincount(rng.integers(len(unique), size=len(unique)), minlength=len(unique))
    return counts[inverse]


def classify_effect(estimate: float, ci95_low: float, ci95_high: float,
                    ci90_low: float, ci90_high: float,
                    n_positive: int, n_negative: int, n_groups: int) -> str:
    """Ordered rules of section 6.3; the ±0.05 equivalence bounds are strict."""
    required = 3  # 3/4 in the main analysis; 3/3 in the sensitivity analysis
    if n_groups not in (3, 4):
        return "descriptive"
    if estimate >= .05 and ci95_low > 0 and n_positive >= required:
        return "relies"
    if estimate <= -.05 and ci95_high < 0 and n_negative >= required:
        return "reverse"
    if ci90_low > -.05 and ci90_high < .05:
        return "small_net_difference"
    return "inconclusive"


def validate_inputs(scores: pd.DataFrame, main: pd.DataFrame, folds: pd.DataFrame,
                    ffhq: dict[str, pd.DataFrame], mode: str, head_set: str) -> pd.DataFrame:
    """Reject unknown IDs before annotation, and reject forbidden dev rows before filtering."""
    if mode not in ("dev", "official") or head_set not in ("main", "local"):
        raise ValueError("mode must be dev/official and head_set must be main/local")
    needed = {"image_id", "generator", "label", "fold_group", "person_cluster"}
    if not needed.issubset(main.columns) or main.empty:
        raise ValueError(f"main manifest requires {sorted(needed)}")
    if main.image_id.isna().any() or main.image_id.duplicated().any():
        raise ValueError("main image IDs must be present and unique")
    if main[list(needed)].isna().any().any() or (main.person_cluster.astype(str).str.strip() == "").any():
        raise ValueError("manifest metadata and bootstrap keys must be present")
    for column, values in (("label", (0, 1)), ("fold_group", range(1, 7))):
        if not main[column].isin(values).all():
            raise ValueError(f"invalid manifest {column}")
    if not {"fold", "fold_group", "role"}.issubset(folds.columns):
        raise ValueError("fold table requires fold, fold_group, role")
    if (folds.duplicated(["fold", "fold_group"]).any()
            or not folds.fold.isin(range(1, 7)).all()
            or not folds.fold_group.isin(range(1, 7)).all()):
        raise ValueError("invalid fold table")
    roles = fold_roles(folds)
    for fold in range(1, 7):
        expected = {g: "test" if g == fold else "val" if g == fold % 6 + 1 else "train"
                    for g in range(1, 7)}
        if roles.get(fold) != expected:
            raise ValueError("fold table differs from the six registered rotating folds")
    lists = {}
    for name in ("dev", "prereg"):
        table = ffhq.get(name)
        if table is None or "image_id" not in table or table.empty or table.image_id.isna().any():
            raise ValueError(f"invalid FFHQ {name} list")
        lists[name] = table.image_id.tolist()
    all_ids = main.image_id.tolist() + lists["dev"] + lists["prereg"]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("main and FFHQ lists must have unique disjoint image IDs")
    if tuple(scores.columns) != COLUMNS or scores.empty:
        raise ValueError(f"score columns must be {COLUMNS}, with at least one row")
    if scores[list(COLUMNS)].isna().any().any() or scores.duplicated(list(COLUMNS[:-1])).any():
        raise ValueError("scores contain missing values or duplicate keys")
    if not scores.image_id.isin(all_ids).all():
        raise ValueError("unknown image ID in scores")
    heads = ("local_head",) if head_set == "local" else HEADS
    if set(scores["head"]) != set(heads):
        raise ValueError(f"expected exactly the {head_set} heads: {heads}")
    if not scores.variant.isin(VARIANTS).all() or not scores.fold.isin(range(1, 7)).all():
        raise ValueError("invalid score variant or fold")
    if not np.isfinite(pd.to_numeric(scores.logit, errors="coerce").to_numpy()).all():
        raise ValueError("logits must be finite numbers")
    annotated = scores.join(main.set_index("image_id")[list(needed - {"image_id"})], on="image_id")
    in_main = annotated.image_id.isin(main.image_id)
    ffhq_dev = annotated.image_id.isin(lists["dev"])
    # Verify roles without treating an unknown ID as an FFHQ image.
    allowed_main = np.array([roles[int(f)][int(g)] in ("val", "test") if known else False
                             for f, g, known in zip(annotated.fold, annotated.fold_group, in_main, strict=True)])
    allowed_ffhq = (~in_main) & ((ffhq_dev & (annotated.fold == 5)) |
                                (~ffhq_dev & annotated.fold.isin(range(1, 5))))
    if mode == "dev":
        allowed = ((in_main & (annotated.fold_group == 6)) | ffhq_dev) & (annotated.fold == 5)
        if not allowed.all():
            raise ValueError("development embargo: only fold 5 validation and ffhq_dev are permitted")
    elif not (allowed_main | allowed_ffhq).all():
        raise ValueError("scores contain training images or an invalid FFHQ/fold combination")
    annotated.loc[~in_main, "generator"] = "ffhq"
    annotated.loc[~in_main, "label"] = 0
    annotated.loc[~in_main, "person_cluster"] = annotated.loc[~in_main, "image_id"]
    annotated["logit"] = pd.to_numeric(annotated.logit)
    return annotated


@dataclass
class StatsResult:
    cells: pd.DataFrame
    quantities: pd.DataFrame
    intervention: pd.DataFrame
    cell_draws: np.ndarray
    report: dict


def cell_quantities(a: np.ndarray) -> dict[str, np.ndarray]:
    """Last axis is same_R, same_F, benchmark, reversed, in that order."""
    rr, ff, rf, fr = np.moveaxis(a, -1, 0)
    return {"swap_gap": rf - fr, "real_side_yF": rf - ff, "real_side_yR": rr - fr,
            "real_side": (rf - ff + rr - fr) / 2,
            "fake_side_xR": rf - rr, "fake_side_xF": ff - fr}


def intervention_quantities(link: np.ndarray, balanced: np.ndarray) -> dict[str, np.ndarray]:
    """Section 7.1: absolute gaps first, then subtraction, before group averaging."""
    return {"sensitivity_reduction": np.abs(link[..., 2] - link[..., 3]) -
            np.abs(balanced[..., 2] - balanced[..., 3]),
            "detection_retention": (balanced[..., 0] + balanced[..., 1] -
                                    link[..., 0] - link[..., 1]) / 2}


def _summary(values: np.ndarray, draws: np.ndarray, groups: list[int]) -> list[dict]:
    """Percentile intervals per fixed group and for the equally weighted group mean."""
    rows = []
    for i, group in enumerate([*groups, 0]):
        point = float(values[i]) if group else float(values.mean())
        samples = draws[:, i] if group else draws.mean(axis=1)
        lo95, lo90, hi90, hi95 = np.quantile(samples, [.025, .05, .95, .975])
        rows.append(dict(fold_group=group, estimate=point, ci95_low=lo95, ci95_high=hi95,
                         ci90_low=lo90, ci90_high=hi90, n_groups=1 if group else len(groups),
                         n_positive=int(values[i] > 0) if group else int((values > 0).sum()),
                         n_negative=int(values[i] < 0) if group else int((values < 0).sum())))
    return rows


def _rule(row: dict) -> str:
    return classify_effect(*(row[k] for k in ("estimate", "ci95_low", "ci95_high", "ci90_low",
                                              "ci90_high", "n_positive", "n_negative", "n_groups")))


def analyze_scores(scores: pd.DataFrame, main: pd.DataFrame, folds: pd.DataFrame,
                   ffhq: dict[str, pd.DataFrame], *, mode: str = "dev", head_set: str = "main",
                   replicates: int = 2000, seed: int = 2026,
                   excluded_ids: Collection[str] = (), omit_inpainting: bool = False,
                   progress: Callable[[int, int], None] | None = None) -> StatsResult:
    """Compute cells and paired quantities. Official callers must enforce the freeze.

    Validates all incoming rows before applying sensitivity filters. ``excluded_ids``
    is the pilot-v1 image-ID set; it is applied to both classes without any refitting.
    """
    if not isinstance(replicates, int) or isinstance(replicates, bool) or replicates < 2:
        raise ValueError("replicates must be an integer >= 2")
    annotated = validate_inputs(scores, main, folds, ffhq, mode, head_set)
    if mode == "dev" and (omit_inpainting or len(excluded_ids)):
        raise ValueError("sensitivity filtering is only defined for the official four-source design")
    groups = [6] if mode == "dev" else [1, 2, 3] if omit_inpainting else [1, 2, 3, 4]
    heads = ("local_head",) if head_set == "local" else HEADS
    selected = main.loc[~main.image_id.isin(excluded_ids)]
    list_name = "dev" if mode == "dev" else "prereg"
    pools, pool_ids = {}, {}
    for group in groups:
        source = "STARGAN" if mode == "dev" else SOURCE_BY_GROUP[group]
        for name, label in ((source, 1), ("imdb_wiki", 0)):
            population = selected[(selected.fold_group == group) & (selected.generator == name)]
            population = population.sort_values("image_id")
            if population.empty or not (population.label == label).all():
                raise ValueError(f"empty or mislabeled population {name}, group {group}")
            pool_ids[name, group] = population.image_id.to_numpy()
            pools[name, group] = population.person_cluster.to_numpy()
    ffhq_ids = ffhq[list_name].loc[~ffhq[list_name].image_id.isin(excluded_ids), "image_id"].sort_values().to_numpy()
    if not len(ffhq_ids):
        raise ValueError("empty FFHQ population")
    pool_ids["ffhq", 0] = ffhq_ids
    pools["ffhq", 0] = ffhq_ids
    indexed = annotated.set_index(["image_id", "variant", "head", "fold"])["logit"]

    def panel(pop, variant, head, fold):
        index = pd.MultiIndex.from_arrays([pool_ids[pop], [variant] * len(pool_ids[pop]),
                                           [head] * len(pool_ids[pop]), [fold] * len(pool_ids[pop])])
        values = indexed.reindex(index).to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"missing paired scores: {pop}, {variant}, {head}, fold {fold}")
        return values

    rows, kernels = [], []
    for head in heads:
        for factor in ("jpeg", "size"):
            if factor == "jpeg" and head not in ("orig_head", "fourier", "local_head"):
                continue
            for real_source in (("ffhq",) if factor == "jpeg" else ("ffhq", "imdb_wiki")):
                for group in groups:
                    fold = 5 if mode == "dev" else group
                    fake_source = "STARGAN" if mode == "dev" else SOURCE_BY_GROUP[group]
                    rp, fp = (real_source, 0 if real_source == "ffhq" else group), (fake_source, group)
                    for cell, (rlevel, flevel) in CELLS.items():
                        r = panel(rp, LEVELS[factor][rlevel], head, fold)
                        f = panel(fp, LEVELS[factor][flevel], head, fold)
                        rows.append(dict(head=head, factor=factor, cell=cell, fake_source=fake_source,
                                         real_source=real_source, fold_group=group, n_real=len(r), n_fake=len(f)))
                        kernels.append((AUROCKernel(r, f), rp, fp))
    cells = pd.DataFrame(rows)
    unit = {key: np.ones(len(ids)) for key, ids in pool_ids.items()}
    point = np.array([kernel(unit[rp], unit[fp]) for kernel, rp, fp in kernels])
    draws = np.empty((replicates, len(kernels)))
    rng = np.random.default_rng(seed)
    for b in range(replicates):
        # Exactly one draw per population, shared by all heads/factors/cells. FFHQ
        # is a single population for all four folds, never four independent draws.
        weights = {key: cluster_weights(pools[key], rng) for key in sorted(pools)}
        draws[b] = [kernel(weights[rp], weights[fp]) for kernel, rp, fp in kernels]
        if progress is not None and ((b + 1) % max(1, replicates // 20) == 0 or b == replicates - 1):
            progress(b + 1, replicates)
    cells["auroc"] = point
    cells["ci_low"], cells["ci_high"] = np.quantile(draws, [.025, .975], axis=0)
    quantities = []
    blocks = {}
    for (head, factor, real_source), block in cells.groupby(["head", "factor", "real_source"], sort=False):
        pos = np.array([block.index[(block.fold_group == group) & (block.cell == cell)][0]
                        for group in groups for cell in CELLS]).reshape(len(groups), 4)
        blocks[head, factor, real_source] = point[pos], draws[:, pos]
        for quantity, values in cell_quantities(point[pos]).items():
            boot = cell_quantities(draws[:, pos])[quantity]
            for summary in _summary(values, boot, groups):
                decision = "development_only" if mode == "dev" else "exploratory" if head_set == "local" else "descriptive"
                if mode == "official" and head_set == "main" and summary["fold_group"] == 0:
                    if head in ("orig_head", "fourier") and quantity in ("swap_gap", "real_side"):
                        decision = _rule(summary)
                quantities.append(dict(head=head, factor=factor, real_source=real_source,
                                       quantity=quantity, **summary, decision=decision))
    q = pd.DataFrame(quantities)
    # Fourier is a sensitivity control. A small net CLS difference cannot be a
    # confirmatory statement unless Fourier responds in either direction.
    if mode == "official" and head_set == "main":
        for factor, real_source in cells[["factor", "real_source"]].drop_duplicates().itertuples(index=False, name=None):
            control = q[(q["head"] == "fourier") & (q.factor == factor) & (q.real_source == real_source) &
                        (q.fold_group == 0) & (q.quantity == "swap_gap")].iloc[0]
            if control.decision not in ("relies", "reverse"):
                mask = (q["head"] == "orig_head") & (q.factor == factor) & (q.real_source == real_source) & (q.fold_group == 0)
                q.loc[mask & (q.decision == "small_net_difference"), "decision"] = "descriptive_small_net_difference"
    interventions = []
    if head_set == "main":
        for real_source in ("ffhq", "imdb_wiki"):
            lp, ld = blocks["link_head", "size", real_source]
            bp, bd = blocks["balanced_head", "size", real_source]
            for quantity, values in intervention_quantities(lp, bp).items():
                boot = intervention_quantities(ld, bd)[quantity]
                for summary in _summary(values, boot, groups):
                    decision = "development_only" if mode == "dev" else "descriptive"
                    if mode == "official" and summary["fold_group"] == 0:
                        if quantity == "detection_retention":
                            decision = "retained" if summary["ci90_low"] > -.02 else "not_demonstrated"
                        else:
                            reduced = summary["estimate"] >= .05 and summary["ci95_low"] > 0 and summary["n_positive"] >= 3
                            balanced = q[(q["head"] == "balanced_head") & (q.factor == "size") &
                                         (q.real_source == real_source) & (q.fold_group == 0) & (q.quantity == "swap_gap")].iloc[0]
                            decision = ("dependence_removed" if _rule(balanced) == "small_net_difference" else "reduced") if reduced else "not_demonstrated"
                    interventions.append(dict(real_source=real_source, quantity=quantity, **summary, decision=decision))
    return StatsResult(cells[list(STATS_COLUMNS)], q, pd.DataFrame(interventions), draws,
                       dict(mode=mode, head_set=head_set, replicates=replicates, seed=seed,
                            numpy_version=np.__version__,
                            groups=groups, cells=len(cells), shared_ffhq_draw=True,
                            omitted_inpainting=omit_inpainting, excluded_ids=len(excluded_ids),
                            interval_scope="image/cluster sample conditional on fitted heads and fixed groups"))
