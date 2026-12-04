"""Interface of the per-image score file shared by scoring, statistics and operating points.

`scores.csv` (Kaggle output, never committed) has one row per image, variant, head and fold:

  image_id  manifest image id (AI-Face: manifests/aiface_main.csv; FFHQ: the two FFHQ lists)
  variant   orig | png244 | jpeg244 | png112 (src/swaptest/variants.py)
  head      orig_head | fourier | link_head | balanced_head
  fold      1..6, the fold whose heads produced the score
  logit     log-odds of "fake" (decision function of the logistic regression)

`scoring_plan` lists exactly the rows the official run writes, so the completeness check
and the mock use the same definition. `annotate` adds what the statistics need.
"""

from __future__ import annotations

import pandas as pd

from .variants import FFHQ_SOURCE

COLUMNS = ("image_id", "variant", "head", "fold", "logit")
HEADS = ("orig_head", "fourier", "link_head", "balanced_head")
FOLDS = (1, 2, 3, 4, 5, 6)
SWAP_FOLDS = (1, 2, 3, 4)
DEV_FOLD = 5
# Variant a head was trained on: the threshold uses real val images in this variant.
TRAINING_VARIANT = {"orig_head": "orig", "fourier": "orig", "link_head": "png244", "balanced_head": "png244"}


def fold_roles(folds: pd.DataFrame) -> dict[int, dict[int, str]]:
    """{fold: {fold_group: role}} from manifests/folds.csv."""
    return {int(f): dict(zip(g["fold_group"].astype(int), g["role"], strict=True)) for f, g in folds.groupby("fold")}


def scoring_plan(plan: pd.DataFrame, main: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Rows (image_id, variant, head, fold) of the official score file.

    `plan` is variants.extraction_plan. For each fold, every head scores every variant of
    the fold's test and val images. The pre-registered FFHQ list is scored by the heads of
    folds 1-4; the development FFHQ list by the heads of fold 5 only.
    """
    group = main.set_index("image_id")["fold_group"].astype(int)
    roles = fold_roles(folds)
    aiface = plan[plan["source"] != FFHQ_SOURCE].assign(fold_group=lambda d: d["image_id"].map(group))
    parts = []
    for fold in FOLDS:
        scored = {g for g, role in roles[fold].items() if role in ("test", "val")}
        parts.append(aiface.loc[aiface["fold_group"].isin(scored), ["image_id", "variant"]].assign(fold=fold))
        ffhq_list = "prereg" if fold in SWAP_FOLDS else "dev" if fold == DEV_FOLD else None
        if ffhq_list:
            parts.append(plan.loc[plan["ffhq_list"] == ffhq_list, ["image_id", "variant"]].assign(fold=fold))
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.merge(pd.DataFrame({"head": HEADS}), how="cross")
    return rows[["image_id", "variant", "head", "fold"]]


def check_scores(scores: pd.DataFrame, expected: pd.DataFrame) -> dict:
    """Uniqueness and completeness against scoring_plan; raises on any problem."""
    if tuple(scores.columns) != COLUMNS:
        raise ValueError(f"columns {tuple(scores.columns)} != {COLUMNS}")
    key = ["image_id", "variant", "head", "fold"]
    duplicates = int(scores.duplicated(key).sum())
    merged = expected.merge(scores[key], on=key, how="outer", indicator=True)
    missing = int((merged["_merge"] == "left_only").sum())
    extra = int((merged["_merge"] == "right_only").sum())
    non_finite = int((~pd.to_numeric(scores["logit"], errors="coerce").between(-1e300, 1e300)).sum())
    report = {"rows": len(scores), "duplicates": duplicates, "missing": missing, "extra": extra,
              "non_finite": non_finite}
    if duplicates or missing or extra or non_finite:
        raise ValueError(f"score file check failed: {report}")
    return report


def annotate(scores: pd.DataFrame, main: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Add source, label, fold_group, role (test / val / ffhq) and the bootstrap key.

    Bootstrap key (PREREGISTRATION.md section 2): `person_cluster` for every AI-Face image
    (for real images the merged person key; for fakes it equals `identity` where one
    exists, otherwise `image_id`); the image itself for FFHQ.
    """
    info = main.set_index("image_id")[["generator", "label", "fold_group", "person_cluster"]]
    out = scores.join(info, on="image_id")
    ffhq = out["generator"].isna()
    out.loc[ffhq, "generator"] = FFHQ_SOURCE
    out.loc[ffhq, "label"] = 0
    out.loc[ffhq, "person_cluster"] = out.loc[ffhq, "image_id"]
    roles = fold_roles(folds)
    out["role"] = [
        "ffhq" if pd.isna(g) else roles[int(f)][int(g)] for f, g in zip(out["fold"], out["fold_group"], strict=True)
    ]
    out = out.rename(columns={"generator": "source", "person_cluster": "boot_key"})
    out["label"] = out["label"].astype(int)
    out["fold_group"] = out["fold_group"].astype("Int64")
    return out
