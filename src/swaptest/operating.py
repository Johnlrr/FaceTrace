"""Operating-point evaluation, score validation, and table merge for FaceTrace v2.

Implements the preregistered operating-point contract (PREREGISTRATION.md sections 5, 6.2,
10 and PLAN.md):
  - Schema, uniqueness, completeness, and pre-step-2-lock embargo validation of `scores.csv`.
  - Per-fold, per-head 95th-percentile threshold on validation real images in the variant
    each head was trained on (`orig` for orig_head/fourier, `png244` for intervention heads).
    A score strictly greater than the threshold is predicted "fake" (`logit > threshold`).
  - Per-cell APCER, BPCER, threshold, and sample counts (`n_real`, `n_fake`).
  - Per-image paired score shifts and decision flips across swapped variants.
  - Strict merge of statistics (`auroc`, `ci_low`, `ci_high`) and operating-point outputs
    into the 14-column `results/swap/swap_cells.csv` schema.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .scores import (
    COLUMNS,
    DEV_FOLD,
    FOLDS,
    HEADS,
    SWAP_FOLDS,
    TRAINING_VARIANT,
    annotate,
    fold_roles,
    scoring_plan,
)
from .variants import CLEAN_FAKE_SOURCES, FFHQ_SOURCE, VARIANTS, extraction_plan
from .protocol import step_two_locked as _protocol_step_two_locked

FACTORS = ("jpeg", "size")
CELLS = ("same_R", "same_F", "benchmark", "reversed")
# (R, F) where R is the benchmark real-like variant and F is the benchmark fake-like variant.
FACTOR_LEVELS = {
    "jpeg": ("jpeg244", "png244"),
    "size": ("png244", "png112"),
}
# (real_variant, fake_variant) per (factor, cell).
CELL_VARIANTS = {
    factor: {
        "same_R": (real_level, real_level),
        "same_F": (fake_level, fake_level),
        "benchmark": (real_level, fake_level),
        "reversed": (fake_level, real_level),
    }
    for factor, (real_level, fake_level) in FACTOR_LEVELS.items()
}
CLEAN_FAKE_BY_GROUP = dict(zip(SWAP_FOLDS, CLEAN_FAKE_SOURCES, strict=True))
DEV_VAL_GROUP = 6
DEV_FAKE_SOURCE = "STARGAN"
THRESHOLD_QUANTILE = 0.95
# PREREGISTRATION.md section 7.1 & EXPERIMENTAL_DESIGN.md section 8.2:
# intervention heads are evaluated on the size factor; jpeg evaluates orig_head and fourier.
DEFAULT_HEADS_BY_FACTOR: dict[str, tuple[str, ...]] = {
    "jpeg": ("orig_head", "fourier"),
    "size": ("orig_head", "fourier", "link_head", "balanced_head"),
}
EXPLORATORY_HEADS_BY_FACTOR: dict[str, tuple[str, ...]] = {
    "jpeg": HEADS,
    "size": HEADS,
}

JOIN_KEYS = ("head", "factor", "cell", "fake_source", "real_source", "fold_group")
OPERATING_COLUMNS = (
    "head",
    "factor",
    "cell",
    "fake_source",
    "real_source",
    "fold_group",
    "apcer",
    "bpcer",
    "threshold",
    "n_real",
    "n_fake",
)
STATS_REQUIRED_COLUMNS = (
    "head",
    "factor",
    "cell",
    "fake_source",
    "real_source",
    "fold_group",
    "auroc",
    "ci_low",
    "ci_high",
    "n_real",
    "n_fake",
)
SWAP_CELL_COLUMNS = (
    "head",
    "factor",
    "cell",
    "fake_source",
    "real_source",
    "fold_group",
    "auroc",
    "ci_low",
    "ci_high",
    "apcer",
    "bpcer",
    "threshold",
    "n_real",
    "n_fake",
)
THRESHOLD_COLUMNS = (
    "fold",
    "head",
    "training_variant",
    "val_group",
    "n_real_val",
    "threshold",
    "val_bpcer",
)
SHIFT_COLUMNS = (
    "head",
    "factor",
    "side",
    "source",
    "fold_group",
    "fold",
    "variant_from",
    "variant_to",
    "threshold",
    "n_images",
    "mean_shift",
    "median_shift",
    "std_shift",
    "frac_positive_shift",
    "n_flip_real_to_fake",
    "n_flip_fake_to_real",
    "n_flip_total",
    "flip_rate_real_to_fake",
    "flip_rate_fake_to_real",
    "flip_rate_total",
)

_HEAD_ORDER = {name: idx for idx, name in enumerate(HEADS)}
_FACTOR_ORDER = {name: idx for idx, name in enumerate(FACTORS)}
_CELL_ORDER = {name: idx for idx, name in enumerate(CELLS)}
_REAL_SOURCE_ORDER = {FFHQ_SOURCE: 0, "imdb_wiki": 1}


def step_two_locked(prereg_path: Path) -> bool:
    """Require the Section 11 implementation-lock timestamp and commit hash."""
    return _protocol_step_two_locked(prereg_path)


def expected_scores_plan(
    main: pd.DataFrame,
    folds: pd.DataFrame,
    ffhq: dict[str, pd.DataFrame],
    mode: str = "official",
    *,
    include_dev_trial_jpeg: bool = False,
) -> pd.DataFrame:
    """Expected `(image_id, variant, head, fold)` rows for `official` or `dev` mode."""
    if mode not in ("dev", "official"):
        raise ValueError(f"unknown mode {mode!r}; expected 'dev' or 'official'")
    plan = extraction_plan(main, ffhq)
    rows = scoring_plan(plan, main, folds)
    if mode == "dev":
        annotated = annotate(rows.assign(logit=0.0), main, folds)
        keep = (annotated["fold"] == DEV_FOLD) & annotated["role"].isin(["val", "ffhq"])
        rows = rows.loc[keep.to_numpy()].reset_index(drop=True)
        if include_dev_trial_jpeg:
            ids = main.loc[(main["generator"] == DEV_FAKE_SOURCE) &
                           (main["fold_group"] == DEV_VAL_GROUP), ["image_id"]]
            extra = ids.assign(variant="jpeg244", fold=DEV_FOLD).merge(
                pd.DataFrame({"head": HEADS}), how="cross")
            rows = pd.concat([rows, extra[rows.columns]], ignore_index=True)
    return rows


def _sample_tuples(frame: pd.DataFrame, cols: list[str], limit: int = 5) -> list[list]:
    return [list(row) for row in frame[cols].head(limit).itertuples(index=False, name=None)]


def validate_scores(
    scores: pd.DataFrame,
    main: pd.DataFrame,
    folds: pd.DataFrame,
    ffhq: dict[str, pd.DataFrame],
    mode: str = "official",
    *,
    raise_on_error: bool = True,
) -> dict:
    """Validate schema, values, uniqueness, completeness, and dev-mode embargo on `scores.csv`.

    Raises ValueError on any violation when `raise_on_error=True`.
    """
    if mode not in ("dev", "official"):
        raise ValueError(f"unknown mode {mode!r}; expected 'dev' or 'official'")

    errors: list[str] = []
    report: dict = {
        "valid": False,
        "mode": mode,
        "rows": int(len(scores)),
        "expected_rows": 0,
        "columns_match": tuple(scores.columns) == COLUMNS,
        "missing_image_ids": 0,
        "invalid_heads": [],
        "invalid_variants": [],
        "invalid_folds": [],
        "non_finite_logits": 0,
        "duplicates": 0,
        "missing": 0,
        "extra": 0,
        "embargo_violations": 0,
        "embargo_details": [],
        "errors": errors,
    }

    if not report["columns_match"]:
        errors.append(f"columns {tuple(scores.columns)} != {COLUMNS}")
        if raise_on_error:
            raise ValueError(f"score validation failed: {'; '.join(errors)}")
        return report

    missing_image_ids = int(scores["image_id"].isna().sum() + (scores["image_id"].astype(str) == "").sum())
    report["missing_image_ids"] = missing_image_ids
    if missing_image_ids:
        errors.append(f"{missing_image_ids} rows have empty/NaN image_id")

    invalid_heads = sorted({str(v) for v in scores["head"].dropna().unique() if v not in HEADS})
    if scores["head"].isna().any():
        invalid_heads.append("<NaN>")
    report["invalid_heads"] = invalid_heads
    if invalid_heads:
        errors.append(f"unexpected head values: {invalid_heads}")

    invalid_variants = sorted({str(v) for v in scores["variant"].dropna().unique() if v not in VARIANTS})
    if scores["variant"].isna().any():
        invalid_variants.append("<NaN>")
    report["invalid_variants"] = invalid_variants
    if invalid_variants:
        errors.append(f"unexpected variant values: {invalid_variants}")

    fold_numeric = pd.to_numeric(scores["fold"], errors="coerce")
    bad_fold_mask = fold_numeric.isna() | (fold_numeric != np.floor(fold_numeric)) | (~fold_numeric.isin(FOLDS))
    if bad_fold_mask.any():
        bad_vals = sorted({str(v) for v in scores.loc[bad_fold_mask, "fold"].unique()})
        report["invalid_folds"] = bad_vals
        errors.append(f"unexpected fold values: {bad_vals}")

    logit_numeric = pd.to_numeric(scores["logit"], errors="coerce").to_numpy(dtype=np.float64)
    non_finite = int((~np.isfinite(logit_numeric)).sum())
    report["non_finite_logits"] = non_finite
    if non_finite:
        errors.append(f"{non_finite} non-finite logit values")

    key = ["image_id", "variant", "head", "fold"]
    dup_mask = scores.duplicated(key, keep=False)
    duplicates = int(scores.duplicated(key).sum())
    report["duplicates"] = duplicates
    if duplicates:
        report["duplicate_examples"] = _sample_tuples(scores.loc[dup_mask], key)
        errors.append(f"{duplicates} duplicate (image_id, variant, head, fold) keys")

    if mode == "dev":
        embargo_details: list[str] = []
        non_dev_fold = int((fold_numeric != DEV_FOLD).sum())
        if non_dev_fold:
            embargo_details.append(f"{non_dev_fold} rows have fold != {DEV_FOLD}")

        prereg_ids = set(ffhq["prereg"]["image_id"].astype(str)) if "prereg" in ffhq else set()
        dev_ffhq_ids = set(ffhq["dev"]["image_id"].astype(str)) if "dev" in ffhq else set()
        in_prereg = int(scores["image_id"].astype(str).isin(prereg_ids).sum())
        if in_prereg:
            embargo_details.append(f"{in_prereg} rows belong to embargoed ffhq_prereg.csv")

        main_group = main.set_index("image_id")["fold_group"].astype(int)
        mapped_group = scores["image_id"].map(main_group)
        is_main = mapped_group.notna()
        bad_main_group = int((is_main & (mapped_group != DEV_VAL_GROUP)).sum())
        if bad_main_group:
            offending_groups = sorted(mapped_group[is_main & (mapped_group != DEV_VAL_GROUP)].astype(int).unique().tolist())
            embargo_details.append(
                f"{bad_main_group} AI-Face rows outside fold 5 val group {DEV_VAL_GROUP}: groups {offending_groups}"
            )

        unknown_ids = int((~is_main & ~scores["image_id"].astype(str).isin(dev_ffhq_ids) & ~scores["image_id"].astype(str).isin(prereg_ids)).sum())
        if unknown_ids:
            embargo_details.append(f"{unknown_ids} rows have unknown image_id outside main/ffhq_dev")

        embargo_count = non_dev_fold + in_prereg + bad_main_group + unknown_ids
        report["embargo_violations"] = embargo_count
        report["embargo_details"] = embargo_details
        if embargo_count:
            errors.append("dev-mode embargo violation: " + "; ".join(embargo_details))

    trial_ids = main.loc[(main["generator"] == DEV_FAKE_SOURCE) &
                        (main["fold_group"] == DEV_VAL_GROUP), "image_id"]
    has_dev_trial = mode == "dev" and bool(((scores["variant"] == "jpeg244") &
                                           scores["image_id"].isin(trial_ids)).any())
    report["include_dev_trial_jpeg"] = has_dev_trial
    expected = expected_scores_plan(main, folds, ffhq, mode=mode, include_dev_trial_jpeg=has_dev_trial)
    report["expected_rows"] = int(len(expected))

    if not bad_fold_mask.any():
        scores_keys = scores[key].copy()
        scores_keys["fold"] = fold_numeric.astype(int)
        scores_keys_unique = scores_keys.drop_duplicates(key)
        merged = expected.merge(scores_keys_unique, on=key, how="outer", indicator=True)
        missing_df = merged.loc[merged["_merge"] == "left_only", key]
        extra_df = merged.loc[merged["_merge"] == "right_only", key]
        report["missing"] = int(len(missing_df))
        report["extra"] = int(len(extra_df))
        if len(missing_df):
            report["missing_examples"] = _sample_tuples(missing_df, key)
            errors.append(f"{len(missing_df)} missing expected keys")
        if len(extra_df):
            report["extra_examples"] = _sample_tuples(extra_df, key)
            errors.append(f"{len(extra_df)} unexpected extra keys")

    if not errors:
        counts = (
            scores.assign(fold=fold_numeric.astype(int))
            .groupby(["head", "fold"], sort=True)
            .size()
            .reset_index(name="rows")
            .to_dict("records")
        )
        report["counts_by_head_fold"] = counts
        report["valid"] = True
    elif raise_on_error:
        raise ValueError(f"score validation failed: {'; '.join(errors)}")

    return report


def compute_thresholds(
    annotated: pd.DataFrame,
    folds: pd.DataFrame,
    *,
    quantile: float = THRESHOLD_QUANTILE,
) -> pd.DataFrame:
    """Compute per-fold, per-head threshold (PREREGISTRATION.md section 5).

    For each (fold, head), computes the `quantile` (default 0.95) of the fake-class logit
    on validation real images (`role == 'val'`, `label == 0`) in `TRAINING_VARIANT[head]`
    (`orig` for orig_head and fourier; `png244` for link_head and balanced_head).
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    roles = fold_roles(folds)
    present_folds = sorted(int(f) for f in annotated["fold"].unique())
    present_heads = [h for h in HEADS if h in set(annotated["head"].unique())]

    rows = []
    for fold in present_folds:
        val_groups = [g for g, role in roles[fold].items() if role == "val"]
        if len(val_groups) != 1:
            raise ValueError(f"expected exactly 1 val group for fold {fold}, found {val_groups}")
        val_group = val_groups[0]
        for head in present_heads:
            variant = TRAINING_VARIANT[head]
            sub = annotated.loc[
                (annotated["fold"] == fold)
                & (annotated["head"] == head)
                & (annotated["role"] == "val")
                & (annotated["label"] == 0)
                & (annotated["variant"] == variant)
            ]
            if sub.empty:
                raise ValueError(
                    f"no val real images for threshold: fold={fold}, head={head}, variant={variant}"
                )
            logits = sub["logit"].to_numpy(dtype=np.float64)
            if not np.isfinite(logits).all():
                raise ValueError(f"non-finite val logits for fold={fold}, head={head}")
            threshold = float(np.quantile(logits, quantile))
            val_bpcer = float(np.mean(logits > threshold))
            rows.append(
                {
                    "fold": fold,
                    "head": head,
                    "training_variant": variant,
                    "val_group": int(val_group),
                    "n_real_val": int(len(logits)),
                    "threshold": threshold,
                    "val_bpcer": val_bpcer,
                }
            )
    return pd.DataFrame(rows, columns=THRESHOLD_COLUMNS)


def evaluate_cell_operating(
    real_logits: np.ndarray,
    fake_logits: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Compute APCER and BPCER at a fixed threshold (`logit > threshold` means fake)."""
    real = np.asarray(real_logits, dtype=np.float64)
    fake = np.asarray(fake_logits, dtype=np.float64)
    if real.size == 0 or fake.size == 0:
        raise ValueError(f"empty class in cell: n_real={real.size}, n_fake={fake.size}")
    if not (np.isfinite(real).all() and np.isfinite(fake).all() and np.isfinite(threshold)):
        raise ValueError("non-finite logits or threshold in operating evaluation")
    # PREREGISTRATION.md section 5: "Điểm lớn hơn ngưỡng là 'giả'."
    bpcer = float(np.mean(real > threshold))
    apcer = float(np.mean(fake <= threshold))
    return {
        "apcer": apcer,
        "bpcer": bpcer,
        "threshold": float(threshold),
        "n_real": int(real.size),
        "n_fake": int(fake.size),
    }


def _assert_dev_embargo_on_annotated(annotated: pd.DataFrame) -> None:
    if (annotated["fold"] != DEV_FOLD).any():
        bad = sorted(annotated.loc[annotated["fold"] != DEV_FOLD, "fold"].unique().tolist())
        raise ValueError(f"dev-mode embargo violation: non-dev folds present: {bad}")
    if (annotated["role"] == "test").any():
        raise ValueError("dev-mode embargo violation: test-role rows present")
    aiface = annotated.loc[annotated["role"] != "ffhq"]
    if not aiface.empty and (aiface["fold_group"] != DEV_VAL_GROUP).any():
        bad = sorted(aiface.loc[aiface["fold_group"] != DEV_VAL_GROUP, "fold_group"].dropna().unique().tolist())
        raise ValueError(f"dev-mode embargo violation: AI-Face groups outside {DEV_VAL_GROUP}: {bad}")


def _threshold_map(thresholds: pd.DataFrame) -> dict[tuple[int, str], float]:
    return {
        (int(row["fold"]), str(row["head"])): float(row["threshold"])
        for row in thresholds.to_dict("records")
    }


def _resolve_heads_by_factor(
    annotated: pd.DataFrame,
    heads_by_factor: dict[str, tuple[str, ...]] | None,
) -> dict[str, tuple[str, ...]]:
    present = set(annotated["head"].unique())
    if heads_by_factor is None:
        return {
            factor: tuple(h for h in DEFAULT_HEADS_BY_FACTOR[factor] if h in present)
            for factor in FACTORS
        }
    resolved: dict[str, tuple[str, ...]] = {}
    for factor, heads in heads_by_factor.items():
        if factor not in FACTORS:
            raise ValueError(f"unknown factor {factor!r}")
        for h in heads:
            if h not in HEADS:
                raise ValueError(f"unknown head {h!r}")
        resolved[factor] = tuple(heads)
    return resolved


def compute_swap_operating(
    annotated: pd.DataFrame,
    thresholds: pd.DataFrame,
    mode: str = "official",
    *,
    heads_by_factor: dict[str, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    """Compute operating-point metrics (`apcer`, `bpcer`, `threshold`, `n_real`, `n_fake`) per cell."""
    if mode not in ("dev", "official"):
        raise ValueError(f"unknown mode {mode!r}; expected 'dev' or 'official'")
    if mode == "dev":
        _assert_dev_embargo_on_annotated(annotated)
        fold_specs = [(DEV_FOLD, DEV_VAL_GROUP, DEV_FAKE_SOURCE, "val")]
        factor_real_specs = [("size", FFHQ_SOURCE), ("size", "imdb_wiki")]
        if ((annotated["source"] == DEV_FAKE_SOURCE) & (annotated["variant"] == "jpeg244")).any():
            factor_real_specs.insert(0, ("jpeg", FFHQ_SOURCE))
    else:
        fold_specs = [(k, k, CLEAN_FAKE_BY_GROUP[k], "test") for k in SWAP_FOLDS]
        factor_real_specs = [("jpeg", FFHQ_SOURCE), ("size", FFHQ_SOURCE), ("size", "imdb_wiki")]

    tau_map = _threshold_map(thresholds)
    head_scope = _resolve_heads_by_factor(annotated, heads_by_factor)

    rows = []
    for factor, real_source in factor_real_specs:
        for head in head_scope.get(factor, ()):
            for fold, fold_group, fake_source, fake_role in fold_specs:
                if (fold, head) not in tau_map:
                    raise ValueError(f"missing threshold for fold={fold}, head={head}")
                threshold = tau_map[(fold, head)]
                for cell in CELLS:
                    real_var, fake_var = CELL_VARIANTS[factor][cell]
                    if real_source == FFHQ_SOURCE:
                        real_mask = (
                            (annotated["fold"] == fold)
                            & (annotated["head"] == head)
                            & (annotated["role"] == "ffhq")
                            & (annotated["source"] == FFHQ_SOURCE)
                            & (annotated["label"] == 0)
                            & (annotated["variant"] == real_var)
                        )
                    else:
                        real_mask = (
                            (annotated["fold"] == fold)
                            & (annotated["head"] == head)
                            & (annotated["role"] == fake_role)
                            & (annotated["fold_group"] == fold_group)
                            & (annotated["source"] == real_source)
                            & (annotated["label"] == 0)
                            & (annotated["variant"] == real_var)
                        )
                    fake_mask = (
                        (annotated["fold"] == fold)
                        & (annotated["head"] == head)
                        & (annotated["role"] == fake_role)
                        & (annotated["fold_group"] == fold_group)
                        & (annotated["source"] == fake_source)
                        & (annotated["label"] == 1)
                        & (annotated["variant"] == fake_var)
                    )
                    metrics = evaluate_cell_operating(
                        annotated.loc[real_mask, "logit"].to_numpy(dtype=np.float64),
                        annotated.loc[fake_mask, "logit"].to_numpy(dtype=np.float64),
                        threshold,
                    )
                    rows.append(
                        {
                            "head": head,
                            "factor": factor,
                            "cell": cell,
                            "fake_source": fake_source,
                            "real_source": real_source,
                            "fold_group": int(fold_group),
                            **metrics,
                        }
                    )

    out = pd.DataFrame(rows, columns=OPERATING_COLUMNS)
    return _sort_swap_table(out)


def _paired_shift_metrics(
    sub_from: pd.DataFrame,
    sub_to: pd.DataFrame,
    threshold: float,
    context: str,
) -> dict[str, float | int]:
    if sub_from.empty or sub_to.empty:
        raise ValueError(f"empty paired variant slice for {context}")
    if sub_from["image_id"].duplicated().any() or sub_to["image_id"].duplicated().any():
        raise ValueError(f"duplicate image_id in paired variant slice for {context}")

    paired = sub_from[["image_id", "logit"]].merge(
        sub_to[["image_id", "logit"]],
        on="image_id",
        how="outer",
        suffixes=("_from", "_to"),
        indicator=True,
    )
    if (paired["_merge"] != "both").any():
        unmatched = int((paired["_merge"] != "both").sum())
        raise ValueError(f"{unmatched} unpaired images for {context}")

    logit_from = paired["logit_from"].to_numpy(dtype=np.float64)
    logit_to = paired["logit_to"].to_numpy(dtype=np.float64)
    if not (np.isfinite(logit_from).all() and np.isfinite(logit_to).all() and np.isfinite(threshold)):
        raise ValueError(f"non-finite values in paired shift for {context}")

    shift = logit_to - logit_from
    pred_from = logit_from > threshold
    pred_to = logit_to > threshold
    n_images = int(len(shift))
    n_flip_real_to_fake = int(np.sum((~pred_from) & pred_to))
    n_flip_fake_to_real = int(np.sum(pred_from & (~pred_to)))
    n_flip_total = n_flip_real_to_fake + n_flip_fake_to_real

    return {
        "n_images": n_images,
        "mean_shift": float(np.mean(shift)),
        "median_shift": float(np.median(shift)),
        "std_shift": float(np.std(shift, ddof=0)),
        "frac_positive_shift": float(np.mean(shift > 0.0)),
        "n_flip_real_to_fake": n_flip_real_to_fake,
        "n_flip_fake_to_real": n_flip_fake_to_real,
        "n_flip_total": n_flip_total,
        "flip_rate_real_to_fake": float(n_flip_real_to_fake / n_images),
        "flip_rate_fake_to_real": float(n_flip_fake_to_real / n_images),
        "flip_rate_total": float(n_flip_total / n_images),
    }


def compute_score_shifts(
    annotated: pd.DataFrame,
    thresholds: pd.DataFrame,
    mode: str = "official",
    *,
    heads_by_factor: dict[str, tuple[str, ...]] | None = None,
) -> pd.DataFrame:
    """Compute per-image score shifts and decision flips (PREREGISTRATION.md section 6.2).

    Sign conventions:
      - real side: logit(F) - logit(R), flips from R -> F.
      - fake side: logit(R) - logit(F), flips from F -> R.
    """
    if mode not in ("dev", "official"):
        raise ValueError(f"unknown mode {mode!r}; expected 'dev' or 'official'")
    if mode == "dev":
        _assert_dev_embargo_on_annotated(annotated)
        fold_specs = [(DEV_FOLD, DEV_VAL_GROUP, DEV_FAKE_SOURCE, "val")]
        side_specs = [
            ("jpeg", "real", FFHQ_SOURCE),
            ("size", "real", FFHQ_SOURCE),
            ("size", "real", "imdb_wiki"),
            ("size", "fake", DEV_FAKE_SOURCE),
        ]
        if ((annotated["source"] == DEV_FAKE_SOURCE) & (annotated["variant"] == "jpeg244")).any():
            side_specs.insert(1, ("jpeg", "fake", DEV_FAKE_SOURCE))
    else:
        fold_specs = [(k, k, CLEAN_FAKE_BY_GROUP[k], "test") for k in SWAP_FOLDS]
        side_specs = [
            ("jpeg", "real", FFHQ_SOURCE),
            ("jpeg", "fake", None),
            ("size", "real", FFHQ_SOURCE),
            ("size", "real", "imdb_wiki"),
            ("size", "fake", None),
        ]

    tau_map = _threshold_map(thresholds)
    head_scope = _resolve_heads_by_factor(annotated, heads_by_factor)

    rows = []
    for factor, side, fixed_source in side_specs:
        real_level, fake_level = FACTOR_LEVELS[factor]
        if side == "real":
            variant_from, variant_to = real_level, fake_level
            label = 0
        else:
            variant_from, variant_to = fake_level, real_level
            label = 1

        for head in head_scope.get(factor, ()):
            for fold, fold_group, fake_source, fake_role in fold_specs:
                source = fake_source if fixed_source is None else fixed_source
                if (fold, head) not in tau_map:
                    raise ValueError(f"missing threshold for fold={fold}, head={head}")
                threshold = tau_map[(fold, head)]

                if source == FFHQ_SOURCE:
                    base_mask = (
                        (annotated["fold"] == fold)
                        & (annotated["head"] == head)
                        & (annotated["role"] == "ffhq")
                        & (annotated["source"] == FFHQ_SOURCE)
                        & (annotated["label"] == label)
                    )
                else:
                    base_mask = (
                        (annotated["fold"] == fold)
                        & (annotated["head"] == head)
                        & (annotated["role"] == fake_role)
                        & (annotated["fold_group"] == fold_group)
                        & (annotated["source"] == source)
                        & (annotated["label"] == label)
                    )

                sub_from = annotated.loc[base_mask & (annotated["variant"] == variant_from)]
                sub_to = annotated.loc[base_mask & (annotated["variant"] == variant_to)]
                ctx = f"head={head}, factor={factor}, side={side}, source={source}, fold={fold}"
                metrics = _paired_shift_metrics(sub_from, sub_to, threshold, ctx)
                rows.append(
                    {
                        "head": head,
                        "factor": factor,
                        "side": side,
                        "source": source,
                        "fold_group": int(fold_group),
                        "fold": int(fold),
                        "variant_from": variant_from,
                        "variant_to": variant_to,
                        "threshold": threshold,
                        **metrics,
                    }
                )

    out = pd.DataFrame(rows, columns=SHIFT_COLUMNS)
    if out.empty:
        return out
    return out.sort_values(
        by=["head", "factor", "side", "source", "fold_group"],
        key=lambda col: col.map(_HEAD_ORDER)
        if col.name == "head"
        else col.map(_FACTOR_ORDER)
        if col.name == "factor"
        else col,
    ).reset_index(drop=True)


def _sort_swap_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    order = pd.DataFrame(
        {
            "_head": df["head"].map(_HEAD_ORDER).fillna(999),
            "_factor": df["factor"].map(_FACTOR_ORDER).fillna(999),
            "_real": df["real_source"].map(_REAL_SOURCE_ORDER).fillna(999),
            "_group": df["fold_group"].astype(int),
            "_cell": df["cell"].map(_CELL_ORDER).fillna(999),
        },
        index=df.index,
    )
    return df.loc[order.sort_values(["_head", "_factor", "_real", "_group", "_cell"]).index].reset_index(drop=True)


def _parse_exact_nonneg_int_series(series: pd.Series, col_name: str) -> pd.Series:
    """Parse a Series as exact non-negative integers, rejecting bools, floats with fractions, NaN/inf, negatives."""
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(f"{col_name} must be exact non-negative integers, got boolean dtype")
    if pd.api.types.is_integer_dtype(series):
        if (series < 0).any():
            raise ValueError(f"{col_name} must be exact non-negative integers (found negative values)")
        return series.astype(np.int64)
    if series.dtype == object:
        for val in series:
            if isinstance(val, (bool, np.bool_)):
                raise ValueError(f"{col_name} must be exact non-negative integers (found boolean value {val!r})")
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise ValueError(f"{col_name} must be exact non-negative integers (found non-numeric or missing values)")
    arr = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{col_name} must be exact non-negative integers (found non-finite values)")
    if (arr != np.floor(arr)).any():
        raise ValueError(f"{col_name} must be exact non-negative integers (found fractional values)")
    if (arr < 0).any():
        raise ValueError(f"{col_name} must be exact non-negative integers (found negative values)")
    return pd.Series(arr.astype(np.int64), index=series.index)


def merge_swap_tables(stats_df: pd.DataFrame, operating_df: pd.DataFrame) -> pd.DataFrame:
    """Merge statistics and operating-point cell tables into `results/swap/swap_cells.csv`.

    Enforces exact 1-to-1 join keys, exact agreement on `n_real`/`n_fake`, domain validity,
    and outputs the exact 14-column schema defined in PLAN.md.
    """
    missing_stats_cols = [c for c in STATS_REQUIRED_COLUMNS if c not in stats_df.columns]
    if missing_stats_cols:
        raise ValueError(f"stats table missing required columns: {missing_stats_cols}")
    missing_op_cols = [c for c in OPERATING_COLUMNS if c not in operating_df.columns]
    if missing_op_cols:
        raise ValueError(f"operating table missing required columns: {missing_op_cols}")

    stats = stats_df[list(STATS_REQUIRED_COLUMNS)].copy()
    operating = operating_df[list(OPERATING_COLUMNS)].copy()

    for name, frame in (("stats", stats), ("operating", operating)):
        if frame.empty:
            raise ValueError(f"{name} table is empty")
        frame["fold_group"] = pd.to_numeric(frame["fold_group"], errors="raise").astype(int)
        dup = frame.duplicated(list(JOIN_KEYS))
        if dup.any():
            examples = _sample_tuples(frame.loc[dup], list(JOIN_KEYS))
            raise ValueError(f"{name} table has {int(dup.sum())} duplicate join keys, e.g. {examples}")
        bad_heads = sorted(set(frame["head"]) - set(HEADS))
        if bad_heads:
            raise ValueError(f"{name} table has invalid head values: {bad_heads}")
        bad_factors = sorted(set(frame["factor"]) - set(FACTORS))
        if bad_factors:
            raise ValueError(f"{name} table has invalid factor values: {bad_factors}")
        bad_cells = sorted(set(frame["cell"]) - set(CELLS))
        if bad_cells:
            raise ValueError(f"{name} table has invalid cell values: {bad_cells}")

    merged = stats.merge(
        operating,
        on=list(JOIN_KEYS),
        how="outer",
        suffixes=("_stats", "_operating"),
        indicator=True,
    )
    only_stats = merged.loc[merged["_merge"] == "left_only"]
    only_operating = merged.loc[merged["_merge"] == "right_only"]
    if not only_stats.empty or not only_operating.empty:
        parts = []
        if not only_stats.empty:
            parts.append(
                f"{len(only_stats)} keys only in stats (e.g. {_sample_tuples(only_stats, list(JOIN_KEYS))})"
            )
        if not only_operating.empty:
            parts.append(
                f"{len(only_operating)} keys only in operating (e.g. {_sample_tuples(only_operating, list(JOIN_KEYS))})"
            )
        raise ValueError("join key mismatch between stats and operating tables: " + "; ".join(parts))

    for count_col in ("n_real", "n_fake"):
        s_col = f"{count_col}_stats"
        o_col = f"{count_col}_operating"
        s_vals = _parse_exact_nonneg_int_series(merged[s_col], s_col)
        o_vals = _parse_exact_nonneg_int_series(merged[o_col], o_col)
        mismatch = s_vals != o_vals
        if mismatch.any():
            bad_rows = merged.loc[mismatch, list(JOIN_KEYS) + [s_col, o_col]].head(5).to_dict("records")
            raise ValueError(
                f"inconsistent {count_col} across {int(mismatch.sum())} rows, e.g. {bad_rows}"
            )
        if (s_vals <= 0).any():
            raise ValueError(f"{count_col} must be positive")
        merged[count_col] = s_vals

    numeric_cols = ("auroc", "ci_low", "ci_high", "apcer", "bpcer", "threshold")
    for col in numeric_cols:
        vals = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"non-finite values in merged column {col!r}")
        merged[col] = vals

    for prob_col in ("auroc", "ci_low", "ci_high", "apcer", "bpcer"):
        vals = merged[prob_col].to_numpy(dtype=np.float64)
        if ((vals < -1e-9) | (vals > 1.0 + 1e-9)).any():
            raise ValueError(f"column {prob_col!r} has values outside [0, 1]")

    ci_low = merged["ci_low"].to_numpy(dtype=np.float64)
    ci_high = merged["ci_high"].to_numpy(dtype=np.float64)
    if (ci_low > ci_high + 1e-9).any():
        raise ValueError("merged table violates ci_low <= ci_high")

    out = merged[list(SWAP_CELL_COLUMNS)].copy()
    return _sort_swap_table(out)
