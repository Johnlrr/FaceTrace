"""Metadata-only detectors: they never look at pixels, only at file properties.

Four baselines, each fitted on the train split:
  extension   P(AI | file extension) estimated on train (a lookup table)
  file_size   logistic regression on log file size
  size_tree   depth-2 decision tree on width and height
  metadata_tree  depth-3 decision tree on every metadata column

The decision threshold is fixed on validation (best balanced accuracy), never on test.
Results are reported per generator: real images of a split against one generator.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

BASELINES = ("extension", "file_size", "size_tree", "metadata_tree")
_FORMAT_CODES = {"jpeg": 0, "png": 1, "webp": 2, "gif": 3, "bmp": 4}
_SUBSAMPLING_CODES = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


def metadata_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Numeric view of the metadata columns (missing JPEG fields become -1)."""
    return pd.DataFrame(
        {
            "is_png": (frame["true_format"] == "png").astype(float),
            "format_code": frame["true_format"].map(_FORMAT_CODES).fillna(9).astype(float),
            "width": frame["width"].astype(float),
            "height": frame["height"].astype(float),
            "log_bytes": np.log(frame["file_bytes"].astype(float)),
            "bytes_per_pixel": frame["bytes_per_pixel"].astype(float),
            "jpeg_quality": frame["jpeg_quality"].astype(float).fillna(-1.0),
            "subsampling": frame["jpeg_subsampling"].map(_SUBSAMPLING_CODES).astype(float).fillna(-1.0),
            "has_exif": frame["has_exif"].astype(float),
        },
        index=frame.index,
    )


@dataclass
class FittedBaseline:
    name: str
    score: Callable[[pd.DataFrame], np.ndarray]
    description: str


def _fit_extension(train: pd.DataFrame) -> FittedBaseline:
    rates = train.groupby("extension")["label"].agg(["sum", "count"])
    table = ((rates["sum"] + 1) / (rates["count"] + 2)).to_dict()  # Laplace smoothing
    return FittedBaseline(
        "extension",
        lambda frame: frame["extension"].map(table).fillna(0.5).to_numpy(float),
        "P(AI | extension): " + ", ".join(f"{k}={v:.3f}" for k, v in sorted(table.items())),
    )


def _fit_sklearn(name: str, model, columns: list[str], train: pd.DataFrame) -> FittedBaseline:
    model.fit(metadata_features(train)[columns].to_numpy(), train["label"].to_numpy())
    return FittedBaseline(
        name,
        lambda frame: model.predict_proba(metadata_features(frame)[columns].to_numpy())[:, 1],
        f"{type(model).__name__} on {', '.join(columns)}",
    )


def fit_baselines(train: pd.DataFrame, seed: int = 0) -> dict[str, FittedBaseline]:
    all_columns = list(metadata_features(train.head(1)).columns)
    return {
        "extension": _fit_extension(train),
        "file_size": _fit_sklearn("file_size", LogisticRegression(), ["log_bytes"], train),
        "size_tree": _fit_sklearn(
            "size_tree", DecisionTreeClassifier(max_depth=2, random_state=seed), ["width", "height"], train
        ),
        "metadata_tree": _fit_sklearn(
            "metadata_tree", DecisionTreeClassifier(max_depth=3, random_state=seed), all_columns, train
        ),
    }


def balanced_accuracy(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    predicted = scores >= threshold
    positives, negatives = labels == 1, labels == 0
    tpr = predicted[positives].mean() if positives.any() else np.nan
    tnr = (~predicted[negatives]).mean() if negatives.any() else np.nan
    return float(np.nanmean([tpr, tnr]))


def select_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold with the best balanced accuracy (ties: the lowest such threshold)."""
    candidates = np.unique(np.concatenate([scores, [0.5]]))
    values = [balanced_accuracy(labels, scores, t) for t in candidates]
    return float(candidates[int(np.nanargmax(values))])


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan")


def per_generator_metrics(frame: pd.DataFrame, score_column: str, threshold: float) -> pd.DataFrame:
    """Real images of the split against each AI generator separately, plus the pooled row."""
    real = frame[frame["label"] == 0]
    rows = []
    for generator, fake in frame[frame["label"] == 1].groupby("generator"):
        both = pd.concat([real, fake])
        labels, scores = both["label"].to_numpy(), both[score_column].to_numpy()
        rows.append(
            {
                "generator": generator,
                "auroc": _auroc(labels, scores),
                "bacc": balanced_accuracy(labels, scores, threshold),
                "fake_detected": float((fake[score_column] >= threshold).mean()),
                "n_real": len(real),
                "n_fake": len(fake),
            }
        )
    labels, scores = frame["label"].to_numpy(), frame[score_column].to_numpy()
    rows.append(
        {
            "generator": "ALL",
            "auroc": _auroc(labels, scores),
            "bacc": balanced_accuracy(labels, scores, threshold),
            "fake_detected": float((frame.loc[frame["label"] == 1, score_column] >= threshold).mean()),
            "n_real": int((labels == 0).sum()),
            "n_fake": int((labels == 1).sum()),
        }
    )
    return pd.DataFrame(rows)


def run_baselines(data: pd.DataFrame, split_column: str = "split") -> tuple[pd.DataFrame, dict[str, str]]:
    """Fit on train, fix threshold on val, report per-generator metrics on every split."""
    train = data[data[split_column] == "train"]
    val = data[data[split_column] == "val"]
    fitted = fit_baselines(train)
    results, descriptions = [], {}
    for name, baseline in fitted.items():
        scored = data.assign(score=baseline.score(data))
        val_scored = scored[scored[split_column] == "val"]
        threshold = select_threshold(val_scored["label"].to_numpy(), val_scored["score"].to_numpy()) if len(val) else 0.5
        descriptions[name] = f"{baseline.description}; threshold={threshold:.4g}"
        for split, part in scored.groupby(split_column):
            metrics = per_generator_metrics(part, "score", threshold)
            metrics.insert(0, "split", split)
            metrics.insert(0, "baseline", name)
            metrics["threshold"] = threshold
            results.append(metrics)
    return pd.concat(results, ignore_index=True), descriptions
