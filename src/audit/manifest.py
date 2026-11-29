"""Shared manifest columns and the generator-group fold rule (see manifests/README.md)."""

from __future__ import annotations

import pandas as pd

MANIFEST_COLUMNS = [
    "image_id",
    "package",
    "path",
    "dataset",
    "generator",
    "source_generator",
    "family",
    "label",
    "identity",
    "fold_group",
    "seen_in_v1_test",
    "true_format",
    "extension",
    "width",
    "height",
    "file_bytes",
    "bytes_per_pixel",
    "jpeg_quality",
    "jpeg_subsampling",
    "has_exif",
]

SEEN_IN_V1_TEST = {"STARGAN", "StableDiffusion_Inpainting"}
COMMERCIAL_TOOLS = {"dalle2", "if", "midjourney"}
N_GROUPS = 6


def finalize_manifest(table: pd.DataFrame) -> pd.DataFrame:
    """Fill derived columns and order them; extra columns (e.g. v1_split) are kept at the end."""
    table = table.copy()
    if "source_generator" not in table:
        table["source_generator"] = table["generator"]
    table["generator"] = table["source_generator"].where(
        ~table["source_generator"].isin(COMMERCIAL_TOOLS), "commercial_tools"
    )
    table["seen_in_v1_test"] = table["generator"].isin(SEEN_IN_V1_TEST)
    if "fold_group" not in table:
        table["fold_group"] = pd.NA
    extra = [column for column in table.columns if column not in MANIFEST_COLUMNS]
    keep = [column for column in extra if column in {"v1_split", "design"}]
    return table[MANIFEST_COLUMNS + keep]


def fold_roles(n_groups: int = N_GROUPS) -> pd.DataFrame:
    """Fold k: group k is test, group k+1 (wrapping) is val, the rest are train."""
    rows = []
    for fold in range(1, n_groups + 1):
        val = fold % n_groups + 1
        for group in range(1, n_groups + 1):
            role = "test" if group == fold else "val" if group == val else "train"
            rows.append({"fold": fold, "fold_group": group, "role": role})
    return pd.DataFrame(rows)


def split_for_fold(manifest: pd.DataFrame, fold: int, n_groups: int = N_GROUPS) -> pd.Series:
    roles = fold_roles(n_groups)
    mapping = roles[roles["fold"] == fold].set_index("fold_group")["role"]
    return manifest["fold_group"].map(mapping)


def format_balanced_reals(fakes: pd.DataFrame, reals: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Format-balanced design: inside every fold group, real images have the same
    JPEG/PNG counts as the AI images of that group, so format says nothing about the label.

    `reals` must already carry `fold_group`. When a group lacks enough real images of a
    format, the AI images of that format in the group are subsampled to match.
    Returns (fakes, reals) of the design.
    """
    kept_fakes, kept_reals = [], []
    for group, group_fakes in fakes.groupby("fold_group", sort=True):
        group_reals = reals[reals["fold_group"] == group]
        for fmt, fmt_fakes in group_fakes.groupby("true_format", sort=True):
            pool = group_reals[group_reals["true_format"] == fmt]
            n = min(len(fmt_fakes), len(pool))
            if n == 0:
                continue
            # Shuffle, then take n: each generator keeps about the same share.
            picked = fmt_fakes.sample(frac=1.0, random_state=seed).head(n)
            kept_fakes.append(picked)
            kept_reals.append(pool.sample(n=len(picked), random_state=seed))
    return pd.concat(kept_fakes, ignore_index=True), pd.concat(kept_reals, ignore_index=True)
