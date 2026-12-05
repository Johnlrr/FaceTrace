"""Exploratory Local head on frozen DINOv3 patch poolings (PREREGISTRATION.md section 12).

Features come from `kaggle_jobs/model_extract/kernel_local.yaml`: `local.npy` with shape
`(N, 5, D)` aligned with `index.csv.gz`, where axis 1 follows `LOCAL_POOLINGS` in simplicity
order: mean, max, topk8, topk32, cls_attention.

Training follows the exact convention of `orig_head` in `src/swaptest/heads.py`: logistic
regression (L2, C = 1.0, lbfgs, tol = 1e-8, max_iter = 10_000) fit on original files of each
fold's training groups, standardized with unweighted training mean and population std.

Pooling selection is restricted strictly to development data (fold 5 validation STARGAN vs
`ffhq_dev`) using only the mean AUROC across the three same-style cells (png244, jpeg244,
png112), with the preregistered 0.005 AUROC simplicity tie-break and no use of swap_gap.
"""

from __future__ import annotations

import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .heads import C, MAX_ITER, TOL, Head, standardization
from .scores import COLUMNS as SCORE_COLUMNS
from .scores import DEV_FOLD, annotate, check_scores, fold_roles, scoring_plan
from .variants import DEV_TRIAL_SOURCE, dev_trial_jobs, extraction_plan

LOCAL_POOLINGS: tuple[str, ...] = ("mean", "max", "topk8", "topk32", "cls_attention")
LOCAL_HEAD_NAME = "local_head"
TIE_BREAK_DELTA = 0.005
DEV_GROUP = 6
DEV_SAME_STYLE_VARIANTS: tuple[str, ...] = ("png244", "jpeg244", "png112")
DEFAULT_EXPECTED_DIM = 768
REGISTERED_MANIFEST_SHA256: dict[str, str] = {
    "aiface_main.csv": "4ffd695db2a7c3390dfb63ac9e9f0b5cfb27dd403af1cf9f9745be5469b0637d",
    "ffhq_prereg.csv": "342e291f30cef3084d313db5a1b69a10d47f4bd497132c8c1905af595440746e",
}

_COMMIT_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_SECTION_HEADING_RE = re.compile(r"^##\s+(\d+)\.\s*(.*)$")
_POOLING_SELECTION_PATTERNS = (
    re.compile(r"selected_pooling\s*=\s*`?([a-zA-Z0-9_]+)`?", re.IGNORECASE),
    re.compile(r"cách gộp đã chọn\s*:\s*\*{0,2}\s*`?(?!selected_pooling\s*=)([a-zA-Z0-9_]+)`?", re.IGNORECASE),
    re.compile(
        r"chọn cách gộp đầu local(?:\s*\([^)]*\))?\s*:\s*\*{0,2}\s*`?(?!selected_pooling\s*=)([a-zA-Z0-9_]+)`?",
        re.IGNORECASE,
    ),
)


class ProtocolLockError(ValueError):
    """Raised when an official Local run violates the preregistration lock guards."""


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_all_finite(array: np.ndarray, chunk_size: int = 8192) -> bool:
    """Memory-bounded finiteness check suitable for large float16 feature arrays."""
    for start in range(0, len(array), chunk_size):
        if not np.isfinite(array[start : start + chunk_size]).all():
            return False
    return True


class LocalFeatureStore:
    """Pooled DINOv3 patch features for logical (image_id, variant) pairs."""

    def __init__(
        self,
        local: np.ndarray,
        index: pd.DataFrame,
        main: pd.DataFrame,
        ffhq: dict[str, pd.DataFrame],
        poolings: tuple[str, ...] = LOCAL_POOLINGS,
        expected_dim: int | None = None,
        local_sha256: str | None = None,
        index_sha256: str | None = None,
    ) -> None:
        if local.ndim != 3:
            raise ValueError(f"local.npy must be 3D [N, P, D], got shape {local.shape}")
        if local.shape[1] != len(poolings):
            raise ValueError(f"expected {len(poolings)} poolings on axis 1, got shape {local.shape}")
        if local.shape[2] < 1:
            raise ValueError(f"feature dimension must be positive, got shape {local.shape}")
        if expected_dim is not None and local.shape[2] != expected_dim:
            raise ValueError(f"expected feature dim {expected_dim}, got {local.shape[2]}")
        if not np.issubdtype(local.dtype, np.floating):
            raise ValueError(f"local features must be floating point, got dtype {local.dtype}")
        if len(local) != len(index):
            raise ValueError(f"local features ({len(local)}) and index ({len(index)}) differ in length")
        if not np.array_equal(index["row"].to_numpy(), np.arange(len(index))):
            raise ValueError("index rows must be 0..n-1 in order")
        if not _check_all_finite(local):
            raise ValueError("local features contain NaN or Inf")

        extracted = pd.Series(
            index["row"].to_numpy(),
            index=pd.MultiIndex.from_frame(index[["image_id", "variant"]]),
        )
        if extracted.index.duplicated().any():
            raise ValueError("an (image_id, variant) pair was extracted twice")

        self.local = local
        self.poolings = tuple(poolings)
        self._pooling_idx = {name: i for i, name in enumerate(self.poolings)}
        self.local_sha256 = local_sha256
        self.index_sha256 = index_sha256

        plan = extraction_plan(main, ffhq)
        keys = pd.MultiIndex.from_frame(plan[["image_id", "extract_as"]])
        rows = extracted.reindex(keys)
        self.plan = plan.assign(feature_row=rows.to_numpy())

        lookup_plan = self.plan[["image_id", "variant", "feature_row"]]
        dev_trial = dev_trial_jobs(main)
        if not dev_trial.empty:
            trial_keys = pd.MultiIndex.from_frame(dev_trial[["image_id", "variant"]])
            existing_keys = pd.MultiIndex.from_frame(lookup_plan[["image_id", "variant"]])
            extra_mask = ~trial_keys.isin(existing_keys)
            if extra_mask.any():
                extra = dev_trial.loc[extra_mask, ["image_id", "variant"]].copy()
                extra_rows = extracted.reindex(pd.MultiIndex.from_frame(extra[["image_id", "variant"]]))
                extra["feature_row"] = extra_rows.to_numpy()
                lookup_plan = pd.concat([lookup_plan, extra], ignore_index=True)

        self._row = pd.Series(
            lookup_plan["feature_row"].to_numpy(),
            index=pd.MultiIndex.from_frame(lookup_plan[["image_id", "variant"]]),
        )

    @classmethod
    def from_dir(
        cls,
        features_dir: Path,
        main: pd.DataFrame,
        ffhq: dict[str, pd.DataFrame],
        expected_local_sha256: str | None = None,
        expected_index_sha256: str | None = None,
        poolings: tuple[str, ...] = LOCAL_POOLINGS,
        expected_dim: int | None = None,
    ) -> "LocalFeatureStore":
        local_path = features_dir / "local.npy"
        index_path = features_dir / "index.csv.gz"
        if not local_path.is_file():
            raise FileNotFoundError(f"missing {local_path}")
        if not index_path.is_file():
            raise FileNotFoundError(f"missing {index_path}")

        local_sha = sha256_file(local_path)
        index_sha = sha256_file(index_path)
        if expected_local_sha256 is not None:
            if local_sha != expected_local_sha256.strip().lower():
                raise ValueError(f"local.npy sha256 mismatch: expected {expected_local_sha256}, got {local_sha}")
        if expected_index_sha256 is not None:
            if index_sha != expected_index_sha256.strip().lower():
                raise ValueError(f"index.csv.gz sha256 mismatch: expected {expected_index_sha256}, got {index_sha}")

        local = np.load(local_path, mmap_mode="r")
        index = pd.read_csv(index_path, dtype={"ffhq_list": "string"}, keep_default_na=False)
        return cls(
            local,
            index,
            main,
            ffhq,
            poolings=poolings,
            expected_dim=expected_dim,
            local_sha256=local_sha,
            index_sha256=index_sha,
        )

    def has_pairs(self, image_ids, variants) -> bool:
        keys = pd.MultiIndex.from_arrays([np.asarray(image_ids), np.asarray(variants)])
        found = self._row.reindex(keys)
        return bool(found.notna().all())

    def rows(self, image_ids, variants) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([np.asarray(image_ids), np.asarray(variants)])
        found = self._row.reindex(keys)
        if found.isna().any():
            missing = keys[found.isna().to_numpy()][:5].tolist()
            raise KeyError(f"no local features for {int(found.isna().sum())} pairs, e.g. {missing}")
        return found.to_numpy().astype(np.int64)

    def features(self, pooling: str, image_ids, variants) -> np.ndarray:
        if pooling not in self._pooling_idx:
            raise ValueError(f"unknown pooling {pooling!r}; expected one of {self.poolings}")
        row_idx = self.rows(image_ids, variants)
        return np.asarray(self.local[row_idx, self._pooling_idx[pooling]], dtype=np.float64)


def fit_local_head(fold: int, pooling: str, train: pd.DataFrame, store: LocalFeatureStore) -> Head:
    """Fit one fold's exploratory Local head on `orig` training rows (parity with `orig_head`)."""
    ids = train["image_id"].tolist()
    variants = ["orig"] * len(ids)
    labels = train["label"].astype(int).to_numpy()
    weights = np.ones(len(ids), dtype=np.float64)

    features = store.features(pooling, ids, variants)
    mean, scale = standardization(features)
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=MAX_ITER, tol=TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit((features - mean) / scale, labels, sample_weight=weights)
    n_iter = int(np.max(model.n_iter_))
    converged = n_iter < MAX_ITER and not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    info = {
        "head": LOCAL_HEAD_NAME,
        "pooling": pooling,
        "fold": int(fold),
        "train_images": len(train),
        "train_rows": len(labels),
        "weight_sum": float(weights.sum()),
        "n_iter": n_iter,
        "converged": converged,
    }
    return Head(LOCAL_HEAD_NAME, int(fold), mean, scale, model, info)


def fit_local_fold(
    fold: int,
    pooling: str,
    main: pd.DataFrame,
    folds: pd.DataFrame,
    store: LocalFeatureStore,
) -> Head:
    """Fit the Local head of one fold on that fold's four training groups."""
    roles = fold_roles(folds)[int(fold)]
    train_groups = [g for g, role in roles.items() if role == "train"]
    train = main[main["fold_group"].isin(train_groups)]
    return fit_local_head(int(fold), pooling, train, store)


def score_local_rows(
    rows: pd.DataFrame,
    heads: dict[int, Head],
    pooling: str,
    store: LocalFeatureStore,
) -> pd.DataFrame:
    """Score `(image_id, variant, head, fold)` rows with `local_head` and validate completeness."""
    expected = rows[["image_id", "variant", "head", "fold"]]
    if (expected["head"] != LOCAL_HEAD_NAME).any():
        bad = sorted(expected.loc[expected["head"] != LOCAL_HEAD_NAME, "head"].unique().tolist())
        raise ValueError(f"expected head={LOCAL_HEAD_NAME!r} only, got {bad}")

    parts = []
    for fold, part in expected.groupby("fold", sort=True):
        fitted = heads[int(fold)]
        features = store.features(pooling, part["image_id"], part["variant"])
        parts.append(part.assign(logit=fitted.logit(features)))
    scored = pd.concat(parts).loc[expected.index][list(SCORE_COLUMNS)]
    check_scores(scored, expected)
    return scored


def choose_pooling_by_tie_break(
    scores_by_pooling: dict[str, float],
    poolings: tuple[str, ...] = LOCAL_POOLINGS,
    tie_break_delta: float = TIE_BREAK_DELTA,
) -> str:
    """Select the simplest pooling within `tie_break_delta` of the global best AUROC."""
    missing = [p for p in poolings if p not in scores_by_pooling]
    if missing:
        raise ValueError(f"missing AUROC scores for poolings: {missing}")
    best = max(float(scores_by_pooling[p]) for p in poolings)
    for pooling in poolings:
        if best - float(scores_by_pooling[pooling]) <= tie_break_delta + 1e-12:
            return pooling
    raise RuntimeError("tie-break selection failed to pick any pooling")


def _binary_auroc(real_logits: np.ndarray, fake_logits: np.ndarray) -> float:
    y = np.r_[np.zeros(len(real_logits), dtype=int), np.ones(len(fake_logits), dtype=int)]
    return float(roc_auc_score(y, np.r_[real_logits, fake_logits]))


def select_local_pooling_dev(
    main: pd.DataFrame,
    folds: pd.DataFrame,
    ffhq_dev: pd.DataFrame,
    store: LocalFeatureStore,
    eval_fakes: pd.DataFrame | None = None,
    poolings: tuple[str, ...] = LOCAL_POOLINGS,
    tie_break_delta: float = TIE_BREAK_DELTA,
) -> pd.DataFrame:
    """Select Local pooling strictly on fold 5 dev data (STARGAN vs ffhq_dev, 3 same-style cells).

    Refuses any evaluation image outside fold 5 validation STARGAN or `ffhq_dev`.
    Never computes or uses `swap_gap` or cross-style cells.
    """
    roles = fold_roles(folds)[DEV_FOLD]
    val_groups = {g for g, role in roles.items() if role == "val"}
    if val_groups != {DEV_GROUP}:
        raise ValueError(f"expected fold {DEV_FOLD} val group to be {{{DEV_GROUP}}}, got {val_groups}")

    if ffhq_dev.empty:
        raise ValueError("ffhq_dev must not be empty")
    if "ffhq_list" in ffhq_dev.columns and (ffhq_dev["ffhq_list"] != "dev").any():
        raise ValueError("embargo violation: ffhq_dev contains non-dev ffhq_list entries")

    dev_ids = ffhq_dev["image_id"].astype(str).tolist()
    prereg_ids = set(store.plan.loc[store.plan["ffhq_list"] == "prereg", "image_id"].astype(str))
    main_ids = set(main["image_id"].astype(str))
    bad_ffhq = set(dev_ids) & (prereg_ids | main_ids)
    if bad_ffhq:
        raise ValueError(f"embargo violation: non-dev real images in ffhq_dev, e.g. {sorted(bad_ffhq)[:5]}")
    known_dev_ids = set(store.plan.loc[store.plan["ffhq_list"] == "dev", "image_id"].astype(str))
    unknown_ffhq = set(dev_ids) - known_dev_ids
    if unknown_ffhq:
        raise ValueError(f"embargo violation: images not in ffhq_dev plan, e.g. {sorted(unknown_ffhq)[:5]}")

    if eval_fakes is None:
        fakes = main[(main["fold_group"] == DEV_GROUP) & (main["generator"] == DEV_TRIAL_SOURCE)]
    else:
        fakes = eval_fakes
    if fakes.empty:
        raise ValueError("development fake table (group 6 STARGAN) is empty")
    if (fakes["fold_group"].astype(int) != DEV_GROUP).any():
        raise ValueError("embargo violation: eval_fakes contains rows outside fold 5 val group 6")
    if (fakes["generator"] != DEV_TRIAL_SOURCE).any():
        raise ValueError(f"embargo violation: eval_fakes contains generators other than {DEV_TRIAL_SOURCE}")
    if (fakes["label"].astype(int) != 1).any():
        raise ValueError("embargo violation: eval_fakes contains non-fake rows")

    fake_ids = fakes["image_id"].astype(str).tolist()
    records = []
    for rank, pooling in enumerate(poolings, start=1):
        head = fit_local_fold(DEV_FOLD, pooling, main, folds, store)
        cell_aurocs: dict[str, float] = {}
        for variant in DEV_SAME_STYLE_VARIANTS:
            real_logits = head.logit(store.features(pooling, dev_ids, [variant] * len(dev_ids)))
            fake_logits = head.logit(store.features(pooling, fake_ids, [variant] * len(fake_ids)))
            cell_aurocs[variant] = _binary_auroc(real_logits, fake_logits)
        mean_auroc = float(np.mean([cell_aurocs[v] for v in DEV_SAME_STYLE_VARIANTS]))
        records.append({
            "pooling": pooling,
            "simplicity_rank": rank,
            "auroc_png244": cell_aurocs["png244"],
            "auroc_jpeg244": cell_aurocs["jpeg244"],
            "auroc_png112": cell_aurocs["png112"],
            "mean_same_style_auroc": mean_auroc,
            "n_real": len(dev_ids),
            "n_fake": len(fake_ids),
            "converged": bool(head.info["converged"]),
            "n_iter": int(head.info["n_iter"]),
        })

    scores_by_pooling = {r["pooling"]: r["mean_same_style_auroc"] for r in records}
    best_auroc = max(scores_by_pooling.values())
    chosen = choose_pooling_by_tie_break(scores_by_pooling, poolings=poolings, tie_break_delta=tie_break_delta)

    table = pd.DataFrame(records)
    table["delta_from_best"] = best_auroc - table["mean_same_style_auroc"]
    table["selected"] = table["pooling"] == chosen
    return table[[
        "pooling",
        "simplicity_rank",
        "auroc_png244",
        "auroc_jpeg244",
        "auroc_png112",
        "mean_same_style_auroc",
        "delta_from_best",
        "selected",
        "n_real",
        "n_fake",
        "converged",
        "n_iter",
    ]]


# --------------------------------------------------------------------------- Protocol lock guards


def _extract_section_lines(text: str, section_number: int) -> list[str]:
    """Return lines belonging to markdown section `## <section_number>. ...`."""
    lines = text.splitlines()
    in_section = False
    collected: list[str] = []
    for line in lines:
        match = _SECTION_HEADING_RE.match(line.strip())
        if match:
            num = int(match.group(1))
            if num == section_number:
                in_section = True
                continue
            if in_section:
                break
        elif in_section and line.startswith("## "):
            break
        elif in_section:
            collected.append(line)
    return collected


def _parse_markdown_tables(lines: list[str]) -> list[tuple[list[str], list[list[str]]]]:
    """Parse markdown pipe tables into `(headers, rows)` tuples."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("|") and i + 1 < len(lines):
            sep = lines[i + 1].strip()
            if sep.startswith("|") and set(sep.replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                headers = [c.strip() for c in line.strip("|").split("|")]
                rows: list[list[str]] = []
                i += 2
                while i < len(lines) and lines[i].strip().startswith("|"):
                    cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                    rows.append(cells)
                    i += 1
                tables.append((headers, rows))
                continue
        i += 1
    return tables


def step_two_locked(prereg_path: Path) -> bool:
    """True iff Section 11's lock table has a non-empty timestamp and commit hash for row 'Hai'."""
    section_lines = _extract_section_lines(prereg_path.read_text(encoding="utf-8"), 11)
    for headers, rows in _parse_markdown_tables(section_lines):
        lower_headers = [h.lower() for h in headers]
        if (
            len(lower_headers) >= 3
            and lower_headers[0] == "bước"
            and "giờ khóa" in lower_headers[1]
            and "mã commit" in lower_headers[2]
        ):
            for cells in rows:
                if len(cells) >= 3 and cells[0] == "Hai":
                    timestamp = cells[1].strip()
                    commit_cell = cells[2].replace("`", "").strip()
                    return bool(timestamp) and bool(_COMMIT_HASH_RE.search(commit_cell))
    return False


def recorded_local_pooling(prereg_path: Path) -> str | None:
    """Parse the recorded Local pooling choice from Section 12 of `PREREGISTRATION.md`.

    Only rows containing an explicit selection marker (`selected_pooling=<name>`,
    `Cách gộp đã chọn: <name>`, or `Chọn cách gộp đầu Local: <name>`) are matched, so the
    initial 09:56 entry listing all five candidates is never mistaken for a final choice.
    Returns `None` if no selection is recorded; raises `ProtocolLockError` if invalid or ambiguous.
    """
    section_lines = _extract_section_lines(prereg_path.read_text(encoding="utf-8"), 12)
    found: list[str] = []
    for headers, rows in _parse_markdown_tables(section_lines):
        lower_headers = [h.lower() for h in headers]
        if len(lower_headers) < 2 or "thay đổi" not in lower_headers[1]:
            continue
        for cells in rows:
            if len(cells) < 2:
                continue
            change_text = cells[1]
            row_matches: set[str] = set()
            for pattern in _POOLING_SELECTION_PATTERNS:
                for match in pattern.finditer(change_text):
                    row_matches.add(match.group(1).strip().lower())
            if row_matches:
                found.extend(sorted(row_matches))

    if not found:
        return None
    unique = sorted(set(found))
    invalid = [name for name in unique if name not in LOCAL_POOLINGS]
    if invalid:
        raise ProtocolLockError(
            f"invalid recorded local pooling in PREREGISTRATION.md section 12: {invalid}; "
            f"expected one of {LOCAL_POOLINGS}"
        )
    if len(unique) > 1:
        raise ProtocolLockError(
            f"ambiguous local pooling selection in PREREGISTRATION.md section 12: {unique}"
        )
    return unique[0]


def check_official_local_allowed(prereg_path: Path, pooling: str) -> None:
    """Verify both Step 2 lock (Section 11) and matching recorded pooling (Section 12)."""
    if pooling not in LOCAL_POOLINGS:
        raise ProtocolLockError(f"unknown pooling {pooling!r}; expected one of {LOCAL_POOLINGS}")
    if not step_two_locked(prereg_path):
        raise ProtocolLockError(
            f"official Local scoring refused: step two is not locked in {prereg_path} section 11"
        )
    recorded = recorded_local_pooling(prereg_path)
    if recorded is None:
        raise ProtocolLockError(
            f"official Local scoring refused: selected pooling is not recorded in {prereg_path} section 12"
        )
    if recorded != pooling:
        raise ProtocolLockError(
            f"official Local scoring refused: requested pooling {pooling!r} does not match "
            f"section 12 recorded pooling {recorded!r}"
        )


def format_section12_record(pooling: str, mean_auroc: float, timestamp_placeholder: str = "<giờ> ngày 05/12/2026") -> str:
    """Build a ready-to-paste Section 12 table row that `recorded_local_pooling` parses cleanly."""
    return (
        f"| {timestamp_placeholder} | "
        f"**Chọn cách gộp đầu Local:** `selected_pooling={pooling}` "
        f"(cách gộp đã chọn: `{pooling}`; AUROC trung bình 3 ô cùng kiểu trên lượt 5 phát triển = {mean_auroc:.3f}, "
        f"xem `results/local/pooling_selection.csv`). | "
        f"Chọn trên dữ liệu phát triển (STARGAN và `ffhq_dev`, lượt 5) theo quy tắc mục 12 "
        f"(ngưỡng ưu tiên đơn giản {TIE_BREAK_DELTA:.3f} AUROC, không dùng khoảng hoán đổi). | "
        f"Toàn bộ đầu Local khám phá |"
    )


# --------------------------------------------------------------------------- Scoring plans


def official_local_score_plan(
    plan: pd.DataFrame,
    main: pd.DataFrame,
    folds: pd.DataFrame,
) -> pd.DataFrame:
    """Exact (image_id, variant, head='local_head', fold) rows matching `orig_head` in `scores.csv`."""
    base = scoring_plan(plan, main, folds)
    orig = base[base["head"] == "orig_head"].copy()
    orig["head"] = LOCAL_HEAD_NAME
    return orig[["image_id", "variant", "head", "fold"]].reset_index(drop=True)


def dev_local_score_plan(
    plan: pd.DataFrame,
    main: pd.DataFrame,
    folds: pd.DataFrame,
    include_dev_trial_jpeg: bool = True,
) -> pd.DataFrame:
    """Development-only scoring rows for fold 5: group-6 STARGAN, group-6 imdb_wiki, and ffhq_dev."""
    roles = fold_roles(folds)[DEV_FOLD]
    val_groups = {g for g, role in roles.items() if role == "val"}
    if val_groups != {DEV_GROUP}:
        raise ValueError(f"expected fold {DEV_FOLD} val group to be {{{DEV_GROUP}}}, got {val_groups}")

    group6 = main[(main["fold_group"] == DEV_GROUP) & (main["generator"].isin([DEV_TRIAL_SOURCE, "imdb_wiki"]))]
    group6_ids = set(group6["image_id"].astype(str))
    aiface_part = plan.loc[plan["image_id"].isin(group6_ids), ["image_id", "variant"]].copy()
    ffhq_part = plan.loc[plan["ffhq_list"] == "dev", ["image_id", "variant"]].copy()
    parts = [aiface_part, ffhq_part]

    if include_dev_trial_jpeg:
        stargan_ids = main.loc[
            (main["fold_group"] == DEV_GROUP) & (main["generator"] == DEV_TRIAL_SOURCE),
            "image_id",
        ]
        trial_part = pd.DataFrame({"image_id": stargan_ids, "variant": "jpeg244"})
        parts.append(trial_part)

    rows = pd.concat(parts, ignore_index=True).drop_duplicates(["image_id", "variant"]).reset_index(drop=True)
    rows["head"] = LOCAL_HEAD_NAME
    rows["fold"] = DEV_FOLD
    rows = rows[["image_id", "variant", "head", "fold"]]

    # Hard embargo check: never allow anything outside fold 5 val (STARGAN, imdb_wiki) + ffhq_dev.
    annotated = annotate(rows.assign(logit=0.0), main, folds)
    if not (annotated["fold"] == DEV_FOLD).all():
        raise ValueError("embargo violation: non-dev fold in dev_local_score_plan")
    if not annotated["role"].isin(["val", "ffhq"]).all():
        raise ValueError("embargo violation: forbidden role in dev_local_score_plan")
    val_rows = annotated[annotated["role"] == "val"]
    if not val_rows.empty:
        if not (val_rows["fold_group"] == DEV_GROUP).all():
            raise ValueError("embargo violation: non-group-6 val row in dev_local_score_plan")
        if not val_rows["source"].isin([DEV_TRIAL_SOURCE, "imdb_wiki"]).all():
            raise ValueError("embargo violation: unexpected source in dev_local_score_plan")
    ffhq_dev_ids = set(plan.loc[plan["ffhq_list"] == "dev", "image_id"].astype(str))
    ffhq_rows = annotated[annotated["role"] == "ffhq"]
    if not set(ffhq_rows["image_id"].astype(str)).issubset(ffhq_dev_ids):
        raise ValueError("embargo violation: non-dev FFHQ image in dev_local_score_plan")

    return rows
