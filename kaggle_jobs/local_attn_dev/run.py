"""Dev-only fold 5 MIL Attention Pooling check on frozen DINOv3 patch tokens.

Offline RTX PRO 6000 job. Strictly restricted to fold 5 development data before Step 2 freeze:
  - Train: fold 5 training groups (1, 2, 3, 4), variant `orig` (33,356 images).
  - Eval fake: fold 5 validation group 6 `STARGAN`, variants `png244`, `jpeg244`, `png112`
    (2,000 x 3 = 6,000 pairs; STARGAN is 256x256 so `png244` is distinct from `orig` and
    matches `DEV_SAME_STYLE_VARIANTS` in `src/swaptest/local.py` and `smoke_0001`).
  - Eval real: `manifests/ffhq_dev.csv`, variants `png244`, `jpeg244`, `png112`
    (300 x 3 = 900 pairs).

Never reads test groups, val groups outside group 6 STARGAN, or `manifests/ffhq_prereg.csv`.
Never computes `swap_gap` or cross-style cells (`benchmark`, `reversed`).
Only writes small JSON/CSV outputs to `/kaggle/working`.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

OUT = Path("/kaggle/working")
TEMP_DIR = Path("/kaggle/temp")
ROOTS = {"raw": "/kaggle/input", "ffhq": "/kaggle/input"}
CHUNK_IMAGES = 200

DEV_FOLD = 5
DEV_TRAIN_GROUPS = (1, 2, 3, 4)
DEV_VAL_GROUP = 6
DEV_TEST_GROUP = 5
DEV_FAKE_SOURCE = "STARGAN"
SAME_STYLE_VARIANTS = ("png244", "jpeg244", "png112")

OFFICIAL_SEED = 2026
DIAGNOSTIC_SEED = 2027
ATTN_EPOCHS = 15
ATTN_BATCH_SIZE = 256
ATTN_LR = 1e-3
ATTN_WEIGHT_DECAY = 1e-2
GATED_HIDDEN_DIM = 128
GATED_DROPOUT = 0.1
TIE_BREAK_DELTA = 0.005

LOGREG_C = 1.0
LOGREG_MAX_ITER = 10_000
LOGREG_TOL = 1e-8

SMOKE_0001_REF = {
    "topk32": 0.900270,
    "mean": 0.888681,
}


def one_match(pattern: str) -> Path:
    """Depth-limited search under /kaggle/input (avoids walking 70k FFHQ files)."""
    hits = sorted({h for depth in range(6) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern)})
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- Fold 5 dev plan


def build_fold5_dev_jobs(
    main_manifest: pd.DataFrame,
    folds: pd.DataFrame,
    ffhq_dev: pd.DataFrame,
    ffhq_prereg_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Build the strictly embargoed fold 5 dev extraction table.

    Returns a DataFrame with columns:
      row, image_id, package, path, source, label, split, variant, fold_group
    """
    fold5 = folds[folds["fold"].astype(int) == DEV_FOLD]
    roles = {int(r["fold_group"]): str(r["role"]) for _, r in fold5.iterrows()}
    train_groups = tuple(sorted(g for g, role in roles.items() if role == "train"))
    val_groups = tuple(sorted(g for g, role in roles.items() if role == "val"))
    test_groups = tuple(sorted(g for g, role in roles.items() if role == "test"))

    if train_groups != DEV_TRAIN_GROUPS:
        raise ValueError(f"expected fold 5 train groups {DEV_TRAIN_GROUPS}, got {train_groups}")
    if val_groups != (DEV_VAL_GROUP,):
        raise ValueError(f"expected fold 5 val group ({DEV_VAL_GROUP},), got {val_groups}")
    if test_groups != (DEV_TEST_GROUP,):
        raise ValueError(f"expected fold 5 test group ({DEV_TEST_GROUP},), got {test_groups}")

    train5 = main_manifest[main_manifest["fold_group"].astype(int).isin(train_groups)].copy()
    stargan = main_manifest[
        (main_manifest["fold_group"].astype(int) == DEV_VAL_GROUP)
        & (main_manifest["generator"].astype(str) == DEV_FAKE_SOURCE)
    ].copy()

    if train5.empty:
        raise ValueError("fold 5 train subset is empty")
    if stargan.empty:
        raise ValueError("fold 5 val STARGAN subset is empty")
    if ffhq_dev.empty:
        raise ValueError("ffhq_dev manifest is empty")
    if (stargan["label"].astype(int) != 1).any():
        raise ValueError("embargo violation: non-fake row found in STARGAN val subset")

    rows: list[dict] = []
    for rec in train5.to_dict("records"):
        rows.append({
            "image_id": str(rec["image_id"]),
            "package": str(rec["package"]),
            "path": str(rec["path"]),
            "source": str(rec["generator"]),
            "label": int(rec["label"]),
            "split": "train5",
            "variant": "orig",
            "fold_group": int(rec["fold_group"]),
        })

    for rec in stargan.to_dict("records"):
        for variant in SAME_STYLE_VARIANTS:
            rows.append({
                "image_id": str(rec["image_id"]),
                "package": str(rec["package"]),
                "path": str(rec["path"]),
                "source": DEV_FAKE_SOURCE,
                "label": 1,
                "split": "stargan_val5",
                "variant": variant,
                "fold_group": DEV_VAL_GROUP,
            })

    for rec in ffhq_dev.to_dict("records"):
        for variant in SAME_STYLE_VARIANTS:
            rows.append({
                "image_id": str(rec["image_id"]),
                "package": "ffhq",
                "path": str(rec["path"]),
                "source": "ffhq",
                "label": 0,
                "split": "ffhq_dev",
                "variant": variant,
                "fold_group": -1,
            })

    jobs = pd.DataFrame(rows)

    # Hard embargo assertions.
    if (jobs["fold_group"] == DEV_TEST_GROUP).any():
        raise AssertionError("embargo violation: test group 5 image present in jobs")
    val_rows = jobs[jobs["fold_group"] == DEV_VAL_GROUP]
    if not (val_rows["source"] == DEV_FAKE_SOURCE).all():
        raise AssertionError("embargo violation: non-STARGAN group 6 image present in jobs")
    non_ffhq_groups = set(jobs.loc[jobs["split"] != "ffhq_dev", "fold_group"].astype(int))
    if not non_ffhq_groups.issubset(set(DEV_TRAIN_GROUPS) | {DEV_VAL_GROUP}):
        raise AssertionError(f"embargo violation: unexpected fold groups {sorted(non_ffhq_groups)}")
    if ffhq_prereg_ids is not None:
        overlap = set(jobs["image_id"].astype(str)) & ffhq_prereg_ids
        if overlap:
            raise AssertionError(f"embargo violation: ffhq_prereg images present: {sorted(overlap)[:5]}")
    if jobs.duplicated(["image_id", "variant"]).any():
        raise AssertionError("duplicate (image_id, variant) pairs in fold 5 dev jobs")

    jobs = jobs.reset_index(drop=True)
    jobs["row"] = np.arange(len(jobs), dtype=np.int64)
    return jobs


def compute_embargo_counts(
    loaded_image_ids: set[str],
    main_manifest: pd.DataFrame,
    folds: pd.DataFrame,
    ffhq_prereg_ids: set[str],
) -> tuple[int, int]:
    """Compute actual overlap of loaded image_ids with fold 5 test set and ffhq_prereg."""
    fold5_test_groups = set(
        folds.loc[(folds["fold"].astype(int) == DEV_FOLD) & (folds["role"] == "test"), "fold_group"].astype(int)
    )
    test_ids = set(
        main_manifest.loc[main_manifest["fold_group"].astype(int).isin(fold5_test_groups), "image_id"].astype(str)
    )
    test_images_read = len(loaded_image_ids & test_ids)
    ffhq_prereg_read = len(loaded_image_ids & ffhq_prereg_ids)
    return test_images_read, ffhq_prereg_read


# --------------------------------------------------------------------------- Image decode + DINOv3


def build_chunk(jobs: list[dict], repo_str: str) -> tuple[list[int], np.ndarray, list[dict]]:
    """Worker: read each image once, build requested variants, return 224 px uint8 arrays."""
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from src.audit.packages import PackageReader
    from src.swaptest.variants import make_variant, model_input

    reader = PackageReader(ROOTS)
    rows: list[int] = []
    arrays: list[np.ndarray] = []
    errors: list[dict] = []
    by_image: dict[str, list[dict]] = {}
    for job in jobs:
        by_image.setdefault(job["image_id"], []).append(job)

    for image_jobs in by_image.values():
        first = image_jobs[0]
        try:
            data = reader.read(first["package"], first["path"])
        except Exception as exc:  # noqa: BLE001
            errors += [{"row": j["row"], "error": f"read: {type(exc).__name__}: {exc}"} for j in image_jobs]
            continue
        for job in image_jobs:
            try:
                variant = make_variant(data, job["variant"], job["source"])
                arrays.append(np.asarray(model_input(variant.image), dtype=np.uint8))
                rows.append(int(job["row"]))
            except Exception as exc:  # noqa: BLE001
                errors.append({"row": int(job["row"]), "error": f"variant: {type(exc).__name__}: {exc}"})
    reader.close()
    stacked = np.stack(arrays) if arrays else np.zeros((0, 224, 224, 3), dtype=np.uint8)
    return rows, stacked, errors


class PatchTokenExtractor:
    """Frozen DINOv3 last-layer spatial patch tokens `[B, 196, 768]` (CLS + registers excluded)."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        from src.models.dinov3 import DINOv3FeatureExtractor

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = device
        self.model = DINOv3FeatureExtractor(str(model_dir), freeze=True).to(device).eval()
        processor = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.mean = torch.tensor(processor["image_mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(processor["image_std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def __call__(self, batch_uint8: np.ndarray) -> torch.Tensor:
        pixels = torch.from_numpy(batch_uint8).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            patches = self.model((pixels - self.mean) / self.std)["patches"]
        return patches.to(dtype=torch.float16)


def patch_mean_parity_check(
    model_dir: Path,
    extractor: PatchTokenExtractor,
    images: np.ndarray,
    stored_patches_fp16: torch.Tensor,
) -> float:
    """Independent forward via AutoModel to verify patch slicing matches `DINOv3FeatureExtractor`."""
    from transformers import AutoModel

    ref_model = AutoModel.from_pretrained(str(model_dir)).to(extractor.device).eval()
    patch_start = 1 + int(getattr(ref_model.config, "num_register_tokens", 0))
    pixels = torch.from_numpy(images).to(extractor.device).permute(0, 3, 1, 2).float() / 255.0
    with torch.inference_mode():
        ref_patches = ref_model(pixel_values=(pixels - extractor.mean) / extractor.std).last_hidden_state[:, patch_start:]
        ref_mean = ref_patches.mean(dim=1).float().cpu().numpy()
    stored_mean = stored_patches_fp16.float().mean(dim=1).cpu().numpy()
    return float(np.abs(ref_mean - stored_mean).max())


# --------------------------------------------------------------------------- MIL Attention modules


class LinearAttentionPool(nn.Module):
    """Single-head linear attention pooling over frozen patch tokens.

    Computes `alpha = softmax(Linear(LayerNorm(p)))` and pools original unmodified
    patch tokens `v = sum_j alpha_j * p_j` (preserving the 768-d feature space).
    """

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.Linear(dim, 1)
        self.aux_head = nn.Linear(dim, 1)

    def pool(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.attn(self.norm(patches)).squeeze(-1)
        alpha = torch.softmax(scores, dim=1)
        pooled = torch.sum(patches * alpha.unsqueeze(-1), dim=1)
        return pooled, alpha

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, alpha = self.pool(patches)
        logits = self.aux_head(pooled).squeeze(-1)
        return logits, pooled, alpha


class GatedAttentionPool(nn.Module):
    """Gated MIL attention pooling (Ilse et al. 2018) over frozen patch tokens.

    Computes `V = tanh(W_v LN(p))`, `U = sigmoid(W_u LN(p))`, `score = w^T (dropout(V * U))`,
    `alpha = softmax(score)`, and pools original unmodified patch tokens `v = sum_j alpha_j * p_j`.
    """

    def __init__(self, dim: int = 768, hidden_dim: int = GATED_HIDDEN_DIM, dropout: float = GATED_DROPOUT) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.norm = nn.LayerNorm(dim)
        self.attn_v = nn.Linear(dim, hidden_dim)
        self.attn_u = nn.Linear(dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.attn_w = nn.Linear(hidden_dim, 1)
        self.aux_head = nn.Linear(dim, 1)

    def pool(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.norm(patches)
        gated = self.dropout(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h)))
        scores = self.attn_w(gated).squeeze(-1)
        alpha = torch.softmax(scores, dim=1)
        pooled = torch.sum(patches * alpha.unsqueeze(-1), dim=1)
        return pooled, alpha

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pooled, alpha = self.pool(patches)
        logits = self.aux_head(pooled).squeeze(-1)
        return logits, pooled, alpha


def build_attention_module(arch: str, dim: int) -> nn.Module:
    if arch == "linear_attention":
        return LinearAttentionPool(dim=dim)
    if arch == "gated_attention":
        return GatedAttentionPool(dim=dim, hidden_dim=GATED_HIDDEN_DIM, dropout=GATED_DROPOUT)
    raise ValueError(f"unknown attention architecture {arch!r}")


# --------------------------------------------------------------------------- Parity poolings & Logistic head


def compute_parity_poolings(
    patches_fp16: torch.Tensor,
    batch_size: int = 1024,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Compute `mean` and `topk32` with the exact fp32->fp16->fp64 semantics of `model_extract/run.py`."""
    n, _, d = patches_fp16.shape
    out_mean = np.empty((n, d), dtype=np.float64)
    out_topk32 = np.empty((n, d), dtype=np.float64)
    k = min(32, patches_fp16.shape[1])

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = patches_fp16[start:end]
            if device is not None and batch.device != device:
                batch = batch.to(device, non_blocking=True)
            batch_f32 = batch.float()
            mean_v = batch_f32.mean(dim=1).to(torch.float16).cpu().numpy().astype(np.float64)
            topk_v = batch_f32.topk(k, dim=1).values.mean(dim=1).to(torch.float16).cpu().numpy().astype(np.float64)
            out_mean[start:end] = mean_v
            out_topk32[start:end] = topk_v

    return {"mean": out_mean, "topk32": out_topk32}


def standardize_population(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted mean and population std (ddof=0), matching `src/swaptest/heads.py`."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0] = 1.0
    return mean, scale


def fit_logistic_and_eval_same_style(
    features: np.ndarray,
    jobs: pd.DataFrame,
) -> dict:
    """Fit `LogisticRegression(C=1, lbfgs, tol=1e-8)` on `train5` and score 3 same-style cells.

    Strictly evaluates ONLY `STARGAN` vs `ffhq_dev` on `png244`, `jpeg244`, `png112`.
    Never computes `swap_gap` or cross-style cells.
    """
    train_mask = (jobs["split"] == "train5").to_numpy()
    train_x = np.asarray(features[train_mask], dtype=np.float64)
    train_y = jobs.loc[train_mask, "label"].astype(int).to_numpy()
    weights = np.ones(len(train_y), dtype=np.float64)

    mean, scale = standardize_population(train_x)
    model = LogisticRegression(C=LOGREG_C, solver="lbfgs", max_iter=LOGREG_MAX_ITER, tol=LOGREG_TOL)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit((train_x - mean) / scale, train_y, sample_weight=weights)

    n_iter = int(np.max(model.n_iter_))
    converged = bool(n_iter < LOGREG_MAX_ITER and not any(issubclass(w.category, ConvergenceWarning) for w in caught))

    cell_aurocs: dict[str, float] = {}
    n_real = 0
    n_fake = 0
    for variant in SAME_STYLE_VARIANTS:
        real_mask = ((jobs["split"] == "ffhq_dev") & (jobs["variant"] == variant)).to_numpy()
        fake_mask = ((jobs["split"] == "stargan_val5") & (jobs["variant"] == variant)).to_numpy()
        n_real = int(real_mask.sum())
        n_fake = int(fake_mask.sum())
        if n_real == 0 or n_fake == 0:
            raise ValueError(f"empty eval cell for variant={variant!r}: n_real={n_real}, n_fake={n_fake}")
        real_logits = model.decision_function((np.asarray(features[real_mask], dtype=np.float64) - mean) / scale)
        fake_logits = model.decision_function((np.asarray(features[fake_mask], dtype=np.float64) - mean) / scale)
        y = np.r_[np.zeros(n_real, dtype=int), np.ones(n_fake, dtype=int)]
        cell_aurocs[variant] = float(roc_auc_score(y, np.r_[real_logits, fake_logits]))

    mean_auroc = float(np.mean([cell_aurocs[v] for v in SAME_STYLE_VARIANTS]))
    return {
        "auroc_png244": cell_aurocs["png244"],
        "auroc_jpeg244": cell_aurocs["jpeg244"],
        "auroc_png112": cell_aurocs["png112"],
        "mean_same_style_auroc": mean_auroc,
        "n_train": int(train_mask.sum()),
        "n_real": n_real,
        "n_fake": n_fake,
        "converged": converged,
        "n_iter": n_iter,
    }


def train_attention_and_extract(
    arch: str,
    patches_fp16: torch.Tensor,
    jobs: pd.DataFrame,
    *,
    seed: int = OFFICIAL_SEED,
    epochs: int = ATTN_EPOCHS,
    batch_size: int = ATTN_BATCH_SIZE,
    lr: float = ATTN_LR,
    weight_decay: float = ATTN_WEIGHT_DECAY,
    device: torch.device | None = None,
) -> tuple[np.ndarray, dict]:
    """Train attention pooling strictly on `train5`, freeze, extract 768-d vectors & diagnostics."""
    if device is None:
        device = patches_fp16.device

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    dim = int(patches_fp16.shape[2])
    model = build_attention_module(arch, dim=dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.BCEWithLogitsLoss()

    train_idx = np.flatnonzero((jobs["split"] == "train5").to_numpy())
    train_labels_np = jobs["label"].astype(np.float32).to_numpy()

    t0 = time.time()
    model.train()
    epoch_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(train_idx)
        loss_sum = 0.0
        n_seen = 0
        for start in range(0, len(perm), batch_size):
            batch_rows = perm[start : start + batch_size]
            batch_idx = torch.as_tensor(batch_rows, dtype=torch.long, device=patches_fp16.device)
            x = patches_fp16[batch_idx].to(device=device, dtype=torch.float32, non_blocking=True)
            y = torch.from_numpy(train_labels_np[batch_rows]).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            logits, _, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = len(batch_rows)
            loss_sum += float(loss.item()) * bs
            n_seen += bs
        scheduler.step()
        avg_loss = loss_sum / max(n_seen, 1)
        epoch_losses.append(avg_loss)
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            elapsed = time.time() - t0
            eta = elapsed / epoch * (epochs - epoch)
            print(
                f"[{arch} seed={seed}] epoch {epoch:2d}/{epochs} "
                f"train_bce={avg_loss:.4f} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    # Freeze and extract 768-d pooled vectors + attention concentration diagnostics.
    model.eval()
    n_total = int(patches_fp16.shape[0])
    pooled_all = np.empty((n_total, dim), dtype=np.float64)
    entropies = np.empty(n_total, dtype=np.float64)
    eff_patches = np.empty(n_total, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, n_total, max(batch_size, 512)):
            end = min(start + max(batch_size, 512), n_total)
            x = patches_fp16[start:end].to(device=device, dtype=torch.float32, non_blocking=True)
            pooled, alpha = model.pool(x)
            h = -(alpha * torch.log(alpha.clamp_min(1e-12))).sum(dim=1)
            pooled_all[start:end] = pooled.cpu().numpy().astype(np.float64)
            entropies[start:end] = h.cpu().numpy().astype(np.float64)
            eff_patches[start:end] = torch.exp(h).cpu().numpy().astype(np.float64)

    train_mask = (jobs["split"] == "train5").to_numpy()
    eval_mask = ~train_mask
    diagnostics = {
        "arch": arch,
        "seed": int(seed),
        "epochs": int(epochs),
        "final_train_bce": float(epoch_losses[-1]) if epoch_losses else math.nan,
        "train_seconds": round(time.time() - t0, 2),
        "mean_entropy_train": float(entropies[train_mask].mean()),
        "effective_patches_train": float(eff_patches[train_mask].mean()),
        "mean_entropy_eval": float(entropies[eval_mask].mean()),
        "effective_patches_eval": float(eff_patches[eval_mask].mean()),
        "features_finite": bool(np.isfinite(pooled_all).all()),
    }
    return pooled_all, diagnostics


# --------------------------------------------------------------------------- Main Kaggle entrypoint


def environment(model_dir: Path) -> dict:
    import PIL
    import transformers
    from PIL import features

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    vram_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "gpu": gpu_name,
        "vram_gib": vram_gib,
        "cuda_available": torch.cuda.is_available(),
        "driver_cuda": torch.version.cuda,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "pillow": PIL.__version__,
        "libjpeg": features.version("jpg"),
        "zlib": features.version("zlib"),
        "model_dir": str(model_dir),
        "model_safetensors_sha256": sha256_file(model_dir / "model.safetensors"),
        "cpu_count": os.cpu_count(),
    }


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    repo = one_match("src/swaptest/variants.py").parents[2]
    model_dir = one_match("*dinov3-vitb16*/config.json").parent
    sys.path.insert(0, str(repo))

    from src.audit.packages import PackageReader

    env = environment(model_dir)
    print(json.dumps({"stage": "init", **env}, indent=1), flush=True)

    # Read aiface_main.csv, folds.csv, ffhq_dev.csv; read ONLY image_id column of ffhq_prereg.csv
    # strictly for the embargo intersection audit (never extracted or scored).
    main_manifest = pd.read_csv(repo / "manifests/aiface_main.csv")
    folds = pd.read_csv(repo / "manifests/folds.csv")
    ffhq_dev = pd.read_csv(repo / "manifests/ffhq_dev.csv")
    ffhq_prereg_ids = set(pd.read_csv(repo / "manifests/ffhq_prereg.csv", usecols=["image_id"])["image_id"].astype(str))

    jobs = build_fold5_dev_jobs(main_manifest, folds, ffhq_dev, ffhq_prereg_ids=ffhq_prereg_ids)
    counts = {
        "train5_orig": int((jobs["split"] == "train5").sum()),
        "stargan_val5_3v": int((jobs["split"] == "stargan_val5").sum()),
        "ffhq_dev_3v": int((jobs["split"] == "ffhq_dev").sum()),
        "total_pairs": int(len(jobs)),
    }
    assert counts["train5_orig"] == 33_356, f"unexpected train5 count: {counts}"
    assert counts["stargan_val5_3v"] == 6_000, f"unexpected STARGAN count: {counts}"
    assert counts["ffhq_dev_3v"] == 900, f"unexpected ffhq_dev count: {counts}"
    assert counts["total_pairs"] == 40_256, f"unexpected total count: {counts}"

    reader = PackageReader(ROOTS)
    jobs = reader.reading_order(jobs).reset_index(drop=True)
    reader.close()
    jobs["row"] = np.arange(len(jobs), dtype=np.int64)

    # Chunk by archive_file for sequential zip/tar reads.
    chunks: list[list[dict]] = []
    for _, group in jobs.groupby("archive_file", sort=False):
        records = group[["row", "image_id", "package", "path", "source", "variant"]].to_dict("records")
        images = list(dict.fromkeys(r["image_id"] for r in records))
        for i in range(0, len(images), CHUNK_IMAGES):
            keep = set(images[i : i + CHUNK_IMAGES])
            chunks.append([r for r in records if r["image_id"] in keep])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = PatchTokenExtractor(model_dir, device=device)

    # Keep full [40256, 196, 768] fp16 (~11.29 GiB) directly on RTX PRO 6000 VRAM (95 GiB).
    # Fallback to CPU RAM if VRAM < 24 GiB.
    store_on_gpu = device.type == "cuda" and env["vram_gib"] >= 24.0
    storage_device = device if store_on_gpu else torch.device("cpu")
    patches_fp16 = torch.empty((len(jobs), 196, 768), dtype=torch.float16, device=storage_device)
    done_mask = np.zeros(len(jobs), dtype=bool)
    errors: list[dict] = []

    batch_size = 256
    workers = max(1, (os.cpu_count() or 4) - 2)
    check_n = 64
    check_images: list[np.ndarray] = []
    check_rows: list[int] = []

    t_extract = time.time()
    gpu_seconds = 0.0
    print(
        f"[extract] total={len(jobs):,} workers={workers} batch_size={batch_size} "
        f"storage_device={storage_device}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(build_chunk, chunk, str(repo)) for chunk in chunks]
        for future in as_completed(futures):
            rows, arrays, chunk_errors = future.result()
            errors.extend(chunk_errors)
            for i in range(0, len(rows), batch_size):
                part_rows = rows[i : i + batch_size]
                part = arrays[i : i + batch_size]
                tg0 = time.time()
                part_patches = extractor(part)
                assert part_patches.shape[1] == 196 and part_patches.shape[2] == 768, (
                    f"unexpected patch shape {tuple(part_patches.shape)}"
                )
                if store_on_gpu:
                    patches_fp16[part_rows] = part_patches
                else:
                    patches_fp16[part_rows] = part_patches.cpu()
                gpu_seconds += time.time() - tg0
                done_mask[part_rows] = True
                if len(check_rows) < check_n:
                    take = min(check_n - len(check_rows), len(part_rows))
                    check_images.append(part[:take])
                    check_rows.extend(part_rows[:take])
            done = int(done_mask.sum())
            elapsed = time.time() - t_extract
            eta = elapsed / max(done, 1) * (len(jobs) - done)
            print(
                f"[extract] {done:,}/{len(jobs):,} ({done / max(elapsed, 1e-6):.1f}/s) "
                f"eta {eta / 60:.1f} min errors={len(errors)}",
                flush=True,
            )

    extract_seconds = time.time() - t_extract
    if errors or not bool(done_mask.all()):
        raise RuntimeError(f"extraction incomplete: errors={len(errors)}, done={int(done_mask.sum())}/{len(jobs)}")

    loaded_ids = set(jobs.loc[done_mask, "image_id"].astype(str))
    test_images_read, ffhq_prereg_read = compute_embargo_counts(loaded_ids, main_manifest, folds, ffhq_prereg_ids)
    if test_images_read != 0 or ffhq_prereg_read != 0:
        raise AssertionError(
            f"embargo violation after load: test_images_read={test_images_read}, ffhq_prereg_read={ffhq_prereg_read}"
        )

    patches_finite = all(
        bool(torch.isfinite(patches_fp16[s : s + 4096]).all().item())
        for s in range(0, len(jobs), 4096)
    )
    if not patches_finite:
        raise RuntimeError("extracted patch tokens contain NaN or Inf")

    # Free backbone weights before training MIL heads.
    patch_parity_max_diff = patch_mean_parity_check(
        model_dir,
        extractor,
        np.concatenate(check_images, axis=0),
        patches_fp16[check_rows].to(device),
    )
    del extractor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Internal parity baselines: mean and topk32.
    print("[parity] computing mean and topk32 from extracted patch tensor...", flush=True)
    parity_feats = compute_parity_poolings(patches_fp16, device=device)
    parity_mean = fit_logistic_and_eval_same_style(parity_feats["mean"], jobs)
    parity_topk32 = fit_logistic_and_eval_same_style(parity_feats["topk32"], jobs)
    ref_topk32 = parity_topk32["mean_same_style_auroc"]
    print(
        f"[parity] mean={parity_mean['mean_same_style_auroc']:.6f} (smoke_0001={SMOKE_0001_REF['mean']:.6f}) | "
        f"topk32={ref_topk32:.6f} (smoke_0001={SMOKE_0001_REF['topk32']:.6f})",
        flush=True,
    )

    # Train & evaluate MIL attention heads for official seed (2026) and diagnostic seed (2027).
    csv_rows: list[dict] = []
    for name, res in (("parity_mean", parity_mean), ("parity_topk32", parity_topk32)):
        csv_rows.append({
            "method": name,
            "seed": 0,
            "is_official": True,
            "auroc_png244": res["auroc_png244"],
            "auroc_jpeg244": res["auroc_jpeg244"],
            "auroc_png112": res["auroc_png112"],
            "mean_same_style_auroc": res["mean_same_style_auroc"],
            "delta_vs_topk32": res["mean_same_style_auroc"] - ref_topk32,
            "beats_topk32_by_0_005": bool(res["mean_same_style_auroc"] > ref_topk32 + TIE_BREAK_DELTA),
            "converged": res["converged"],
            "n_iter": res["n_iter"],
            "mean_entropy_train": math.nan,
            "effective_patches_train": math.nan,
            "mean_entropy_eval": math.nan,
            "effective_patches_eval": math.nan,
        })

    official_results: dict[str, dict] = {}
    diagnostic_results: dict[str, dict] = {}
    all_converged = bool(parity_mean["converged"] and parity_topk32["converged"])

    for seed, is_official, bucket in (
        (OFFICIAL_SEED, True, official_results),
        (DIAGNOSTIC_SEED, False, diagnostic_results),
    ):
        for arch in ("linear_attention", "gated_attention"):
            pooled_feats, diag = train_attention_and_extract(
                arch,
                patches_fp16,
                jobs,
                seed=seed,
                epochs=ATTN_EPOCHS,
                batch_size=ATTN_BATCH_SIZE,
                lr=ATTN_LR,
                weight_decay=ATTN_WEIGHT_DECAY,
                device=device,
            )
            eval_res = fit_logistic_and_eval_same_style(pooled_feats, jobs)
            delta = float(eval_res["mean_same_style_auroc"] - ref_topk32)
            beats = bool(eval_res["mean_same_style_auroc"] > ref_topk32 + TIE_BREAK_DELTA)
            all_converged = all_converged and bool(eval_res["converged"])

            entry = {
                **eval_res,
                "delta_vs_topk32": delta,
                "beats_topk32_by_0_005": beats,
                "diagnostics": diag,
            }
            bucket[arch] = entry
            csv_rows.append({
                "method": arch,
                "seed": seed,
                "is_official": is_official,
                "auroc_png244": eval_res["auroc_png244"],
                "auroc_jpeg244": eval_res["auroc_jpeg244"],
                "auroc_png112": eval_res["auroc_png112"],
                "mean_same_style_auroc": eval_res["mean_same_style_auroc"],
                "delta_vs_topk32": delta,
                "beats_topk32_by_0_005": beats,
                "converged": eval_res["converged"],
                "n_iter": eval_res["n_iter"],
                "mean_entropy_train": diag["mean_entropy_train"],
                "effective_patches_train": diag["effective_patches_train"],
                "mean_entropy_eval": diag["mean_entropy_eval"],
                "effective_patches_eval": diag["effective_patches_eval"],
            })
            print(
                f"[{arch} seed={seed} official={is_official}] "
                f"mean_same_style_auroc={eval_res['mean_same_style_auroc']:.6f} "
                f"delta_vs_topk32={delta:+.6f} beats_0.005={beats} "
                f"eff_patches_eval={diag['effective_patches_eval']:.1f}",
                flush=True,
            )

    pd.DataFrame(csv_rows).to_csv(OUT / "attention_dev_comparison.csv", index=False)

    return {
        "status": "ok",
        "gpu": env["gpu"],
        "vram_gib": env["vram_gib"],
        "storage_device": str(storage_device),
        "test_images_read": int(test_images_read),
        "ffhq_prereg_read": int(ffhq_prereg_read),
        "all_converged": all_converged,
        "counts": counts,
        "environment": env,
        "checks": {
            "all_extracted": bool(done_mask.all()),
            "patches_finite": patches_finite,
            "errors": len(errors),
            "patch_tokens": 196,
            "patch_mean_parity_max_abs_diff": patch_parity_max_diff,
            "patch_mean_parity_ok": bool(patch_parity_max_diff < 1e-2),
        },
        "parity_topk32_mean_auroc": parity_topk32["mean_same_style_auroc"],
        "parity_mean_mean_auroc": parity_mean["mean_same_style_auroc"],
        "parity_topk32_vs_smoke_0001_diff": float(parity_topk32["mean_same_style_auroc"] - SMOKE_0001_REF["topk32"]),
        "parity_mean_vs_smoke_0001_diff": float(parity_mean["mean_same_style_auroc"] - SMOKE_0001_REF["mean"]),
        "parity_details": {
            "mean": parity_mean,
            "topk32": parity_topk32,
        },
        "official_seed_2026": official_results,
        "diagnostic_seed_2027": diagnostic_results,
        "timing": {
            "extract_seconds": round(extract_seconds, 2),
            "extract_gpu_seconds": round(gpu_seconds, 2),
            "total_seconds": round(time.time() - t_start, 2),
        },
    }


if __name__ == "__main__":
    t0 = time.time()
    try:
        RESULT = main()
    except BaseException:  # noqa: BLE001
        tb = traceback.format_exc()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "error.txt").write_text(tb, encoding="utf-8")
        traceback.print_exc()
        RESULT = {
            "status": "error",
            "elapsed_sec": round(time.time() - t0, 2),
            "error": tb.splitlines()[-1] if tb.splitlines() else "unknown error",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "test_images_read": 0,
            "ffhq_prereg_read": 0,
            "all_converged": False,
        }
    (OUT / "result.json").write_text(json.dumps(RESULT, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(RESULT, indent=2, ensure_ascii=False), flush=True)
