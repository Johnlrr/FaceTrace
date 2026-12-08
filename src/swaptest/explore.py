"""Exploratory analyses of docs/ADDENDUM_20261207.md, on score tables with any head names.

The locked analysis (`stats.analyze_scores`) only knows the four pre-registered heads. This
module reuses its pieces (AUROC kernel, cluster bootstrap, percentile summaries) for any
set of heads, backbones and processing paths, with the same conventions:

- populations: the fake source of each group 1-4 and the imdb_wiki reals of that group
  (bootstrap key `person_cluster`), the pre-registered FFHQ list (key = image), plus any
  extra population passed in (key = image);
- one bootstrap draw per population per replicate, in sorted population order, from
  `np.random.default_rng(seed)`, shared by every cell of the run. With the same
  population set this reproduces the draws of the official run exactly;
- thresholds: 95th percentile of the fake-class logit of the fold's real val images in
  the variant the head was trained on; `logit > t` means fake.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .scores import fold_roles
from .stats import CELLS, SOURCE_BY_GROUP, AUROCKernel, _summary, cluster_weights

GROUPS = (1, 2, 3, 4)
THRESHOLD_QUANTILE = 0.95


def populations(main: pd.DataFrame, ffhq_prereg: pd.DataFrame,
                extra: dict[str, Iterable[str]] | None = None) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """{(name, group): (sorted image ids, bootstrap keys)}; FFHQ and extras use group 0."""
    pools = {}
    for group in GROUPS:
        for name, label in ((SOURCE_BY_GROUP[group], 1), ("imdb_wiki", 0)):
            pop = main[(main.fold_group == group) & (main.generator == name)].sort_values("image_id")
            if pop.empty or not (pop.label == label).all():
                raise ValueError(f"empty or mislabeled population {name}, group {group}")
            pools[name, group] = (pop.image_id.to_numpy(), pop.person_cluster.to_numpy())
    ids = np.sort(ffhq_prereg.image_id.to_numpy())
    pools["ffhq", 0] = (ids, ids)
    for name, members in (extra or {}).items():
        ids = np.sort(np.asarray(list(members)))
        pools[name, 0] = (ids, ids)
    return pools


@dataclass
class CellRun:
    cells: pd.DataFrame          # one row per cell spec, with point AUROC
    point: np.ndarray            # (n_cells,)
    draws: np.ndarray            # (replicates, n_cells)


def auroc_cells(logits: pd.Series, specs: pd.DataFrame, pools: dict, *, replicates: int = 2000,
                seed: int = 2026) -> CellRun:
    """AUROC of every spec row with shared cluster-bootstrap draws.

    `logits` is indexed by (image_id, variant, head, fold). Each spec row needs the columns
    head, fold, real_pop, real_group, real_variant, fake_pop, fake_group, fake_variant;
    other columns are carried through.
    """
    def values(pop, group, variant, head, fold):
        ids = pools[pop, group][0]
        index = pd.MultiIndex.from_arrays([ids, [variant] * len(ids), [head] * len(ids), [fold] * len(ids)])
        out = logits.reindex(index).to_numpy(dtype=float)
        if not np.isfinite(out).all():
            raise ValueError(f"missing scores: {pop} g{group} {variant} {head} fold {fold}: "
                             f"{int((~np.isfinite(out)).sum())} of {len(out)}")
        return out

    kernels = []
    for s in specs.itertuples(index=False):
        r = values(s.real_pop, s.real_group, s.real_variant, s.head, s.fold)
        f = values(s.fake_pop, s.fake_group, s.fake_variant, s.head, s.fold)
        kernels.append((AUROCKernel(r, f), (s.real_pop, s.real_group), (s.fake_pop, s.fake_group)))
    unit = {key: np.ones(len(ids)) for key, (ids, _) in pools.items()}
    point = np.array([k(unit[rp], unit[fp]) for k, rp, fp in kernels])
    draws = np.empty((replicates, len(kernels)))
    rng = np.random.default_rng(seed)
    for b in range(replicates):
        weights = {key: cluster_weights(pools[key][1], rng) for key in sorted(pools)}
        draws[b] = [k(weights[rp], weights[fp]) for k, rp, fp in kernels]
    cells = specs.reset_index(drop=True).assign(auroc=point)
    return CellRun(cells, point, draws)


def swap_specs(head: str, factor: str, real_source: str, levels: dict[str, str],
               groups: Iterable[int] = GROUPS, fold_of_group=None, fake_pop_of_group=None,
               **labels) -> pd.DataFrame:
    """Four cells (same_R, same_F, benchmark, reversed) per group, in that order."""
    rows = []
    for group in groups:
        fold = fold_of_group(group) if fold_of_group else group
        fake_pop, fake_group = fake_pop_of_group(group) if fake_pop_of_group else (SOURCE_BY_GROUP[group], group)
        real_group = 0 if real_source == "ffhq" else group
        for cell, (rl, fl) in CELLS.items():
            rows.append(dict(head=head, factor=factor, real_source=real_source, fold_group=group, cell=cell,
                             fold=fold, real_pop=real_source, real_group=real_group, real_variant=levels[rl],
                             fake_pop=fake_pop, fake_group=fake_group, fake_variant=levels[fl], **labels))
    return pd.DataFrame(rows)


def four_cells(run: CellRun, mask: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Point (groups, 4) and draws (replicates, groups, 4) of a spec block built by swap_specs."""
    idx = np.flatnonzero(mask)
    if len(idx) != 4 * n_groups:
        raise ValueError(f"expected {4 * n_groups} cells, got {len(idx)}")
    return run.point[idx].reshape(n_groups, 4), run.draws[:, idx].reshape(-1, n_groups, 4)


def quantities(a: np.ndarray) -> dict[str, np.ndarray]:
    """Last axis same_R, same_F, benchmark, reversed (as stats.cell_quantities)."""
    rr, ff, rf, fr = np.moveaxis(a, -1, 0)
    return {"swap_gap": rf - fr, "real_side": (rf - ff + rr - fr) / 2, "fake_side": (rf - rr + ff - fr) / 2,
            "matched_mean": (rr + ff) / 2}


def summarize(values: np.ndarray, draws: np.ndarray, groups: Iterable[int] = GROUPS, **labels) -> list[dict]:
    """_summary rows (per group and equal group mean, group 0) with labels attached."""
    return [{**labels, **row} for row in _summary(values, draws, list(groups))]


def thresholds(annotated: pd.DataFrame, folds: pd.DataFrame, training_variant: dict[str, str],
               heads: Iterable[str], fold_list: Iterable[int] = GROUPS) -> pd.DataFrame:
    """Per (head, fold): 95th percentile of the fake logit of real val images in the training variant."""
    roles = fold_roles(folds)
    rows = []
    for fold in fold_list:
        val_group = [g for g, role in roles[fold].items() if role == "val"]
        if len(val_group) != 1:
            raise ValueError(f"fold {fold}: expected one val group, got {val_group}")
        for head in heads:
            sub = annotated[(annotated.fold == fold) & (annotated["head"] == head) & (annotated.role == "val")
                            & (annotated.label == 0) & (annotated.variant == training_variant[head])]
            if sub.empty:
                raise ValueError(f"no val reals: head {head}, fold {fold}")
            logits = sub.logit.to_numpy(dtype=float)
            t = float(np.quantile(logits, THRESHOLD_QUANTILE))
            rows.append(dict(head=head, fold=fold, val_group=val_group[0], n_real_val=len(logits),
                             threshold=t, val_bpcer=float(np.mean(logits > t))))
    return pd.DataFrame(rows)
