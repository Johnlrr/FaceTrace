"""The four detector heads of PREREGISTRATION.md section 5, fit per fold on frozen features.

  orig_head      DINOv3 CLS of the original files, weight 1 per image
  fourier        radial Fourier spectrum (192) of the original files, weight 1 per image
  link_head      CLS of the 244 and 112 versions (section 3.3); real 0.9 / 0.1, fake 0.1 / 0.9
  balanced_head  CLS of the 244 and 112 versions; 0.5 / 0.5 for every image

Common: logistic regression, L2, C = 1 fixed, lbfgs (tol 1e-8, see TOL). Features are standardized with the
mean and (population) standard deviation of the head's training rows; for the two
intervention heads both versions of every training image count equally in those
statistics. Nothing is chosen on validation data.

Features come from the extraction kernel (kaggle_jobs/model_extract): cls.npy and
fourier.npy, row-aligned with index.csv.gz. `FeatureStore` resolves a logical
(image, variant) pair to its feature row through variants.extraction_plan, so pairs that
reuse another variant's pixels (png244 of a native 244 px image) read the orig row.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .scores import HEADS, fold_roles
from .variants import extraction_plan

C = 1.0
MAX_ITER = 10_000  # cap only; convergence (n_iter < cap, no warning) is checked and reported
# Tight stopping tolerance (sklearn default 1e-4): the Fourier problem is ill-conditioned and
# at 1e-4 lbfgs stops at points that differ across BLAS builds (logits up to 0.16 apart).
TOL = 1e-8
INTERVENTION_WEIGHTS = {
    # head: {label: (weight of the 244 version, weight of the 112 version)}
    "link_head": {0: (0.9, 0.1), 1: (0.1, 0.9)},
    "balanced_head": {0: (0.5, 0.5), 1: (0.5, 0.5)},
}
FEATURE_OF_HEAD = {"orig_head": "cls", "fourier": "fourier", "link_head": "cls", "balanced_head": "cls"}


class FeatureStore:
    """Feature rows of logical (image_id, variant) pairs."""

    def __init__(self, cls: np.ndarray, fourier: np.ndarray, index: pd.DataFrame,
                 main: pd.DataFrame, ffhq: dict[str, pd.DataFrame]) -> None:
        if len(cls) != len(index) or len(fourier) != len(index):
            raise ValueError("feature arrays and index differ in length")
        if not np.array_equal(index["row"].to_numpy(), np.arange(len(index))):
            raise ValueError("index rows must be 0..n-1 in order")
        self.arrays = {"cls": cls, "fourier": fourier}
        extracted = pd.Series(index["row"].to_numpy(), index=pd.MultiIndex.from_frame(index[["image_id", "variant"]]))
        if extracted.index.duplicated().any():
            raise ValueError("an (image_id, variant) pair was extracted twice")
        plan = extraction_plan(main, ffhq)
        keys = pd.MultiIndex.from_frame(plan[["image_id", "extract_as"]])
        rows = extracted.reindex(keys)
        self.plan = plan.assign(feature_row=rows.to_numpy())
        self._row = pd.Series(self.plan["feature_row"].to_numpy(),
                              index=pd.MultiIndex.from_frame(self.plan[["image_id", "variant"]]))

    def rows(self, image_ids, variants) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([np.asarray(image_ids), np.asarray(variants)])
        found = self._row.reindex(keys)
        if found.isna().any():
            missing = keys[found.isna().to_numpy()][:5].tolist()
            raise KeyError(f"no features for {int(found.isna().sum())} pairs, e.g. {missing}")
        return found.to_numpy().astype(np.int64)

    def features(self, kind: str, image_ids, variants) -> np.ndarray:
        return self.arrays[kind][self.rows(image_ids, variants)].astype(np.float64)


@dataclass
class Head:
    name: str
    fold: int
    mean: np.ndarray
    scale: np.ndarray
    model: LogisticRegression
    info: dict = field(default_factory=dict)

    def logit(self, features: np.ndarray) -> np.ndarray:
        return self.model.decision_function((features - self.mean) / self.scale)


def training_rows(head: str, train: pd.DataFrame) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """(image_ids, variants, labels, sample weights) of a head's training rows."""
    ids = train["image_id"].tolist()
    labels = train["label"].astype(int).to_numpy()
    if head in ("orig_head", "fourier"):
        return ids, ["orig"] * len(ids), labels, np.ones(len(ids))
    weights = INTERVENTION_WEIGHTS[head]
    w244 = np.array([weights[label][0] for label in labels])
    w112 = np.array([weights[label][1] for label in labels])
    return (ids + ids, ["png244"] * len(ids) + ["png112"] * len(ids),
            np.concatenate([labels, labels]), np.concatenate([w244, w112]))


def standardization(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted mean and population std of the training rows; constant columns get scale 1."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def fit_head(head: str, fold: int, train: pd.DataFrame, store: FeatureStore) -> Head:
    ids, variants, labels, weights = training_rows(head, train)
    features = store.features(FEATURE_OF_HEAD[head], ids, variants)
    mean, scale = standardization(features)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit((features - mean) / scale, labels, sample_weight=weights)
    n_iter = int(np.max(model.n_iter_))
    converged = n_iter < MAX_ITER and not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    info = {"head": head, "fold": fold, "train_images": len(train), "train_rows": len(labels),
            "weight_sum": float(weights.sum()), "n_iter": n_iter, "converged": converged}
    return Head(head, fold, mean, scale, model, info)


def fit_fold(fold: int, main: pd.DataFrame, folds: pd.DataFrame, store: FeatureStore) -> dict[str, Head]:
    """The four heads of one fold, trained on the fold's four training groups."""
    roles = fold_roles(folds)[fold]
    train_groups = [g for g, role in roles.items() if role == "train"]
    train = main[main["fold_group"].isin(train_groups)]
    return {head: fit_head(head, fold, train, store) for head in HEADS}


def score_rows(rows: pd.DataFrame, heads: dict[int, dict[str, Head]], store: FeatureStore) -> pd.DataFrame:
    """Logits for rows (image_id, variant, head, fold) of scores.scoring_plan."""
    out = []
    for (fold, head), part in rows.groupby(["fold", "head"], sort=True):
        fitted = heads[int(fold)][head]
        features = store.features(FEATURE_OF_HEAD[head], part["image_id"], part["variant"])
        out.append(part.assign(logit=fitted.logit(features)))
    scored = pd.concat(out).loc[rows.index]
    return scored[["image_id", "variant", "head", "fold", "logit"]]
