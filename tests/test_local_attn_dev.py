"""Unit tests for the fold 5 dev-only MIL Attention Pooling job."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from tools.kaggle.config import load_kernel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
JOB_DIR = REPO_ROOT / "kaggle_jobs" / "local_attn_dev"
RUN_PY = JOB_DIR / "run.py"
KERNEL_YAML = JOB_DIR / "kernel.yaml"


def _load_run_module():
    spec = importlib.util.spec_from_file_location("local_attn_dev_run", RUN_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_mod = _load_run_module()


def _synthetic_fold5_jobs(n_train_per_class: int = 24, n_fake_eval: int = 12, n_real_eval: int = 12) -> pd.DataFrame:
    rows = []
    for i in range(n_train_per_class):
        rows.append({
            "image_id": f"train_real_{i}",
            "package": "raw",
            "path": f"r/{i}.jpg",
            "source": "imdb_wiki",
            "label": 0,
            "split": "train5",
            "variant": "orig",
            "fold_group": 1 + (i % 4),
        })
        rows.append({
            "image_id": f"train_fake_{i}",
            "package": "raw",
            "path": f"f/{i}.png",
            "source": "stylegan3",
            "label": 1,
            "split": "train5",
            "variant": "orig",
            "fold_group": 1 + (i % 4),
        })
    for i in range(n_fake_eval):
        for variant in run_mod.SAME_STYLE_VARIANTS:
            rows.append({
                "image_id": f"stargan_{i}",
                "package": "raw",
                "path": f"sg/{i}.png",
                "source": "STARGAN",
                "label": 1,
                "split": "stargan_val5",
                "variant": variant,
                "fold_group": 6,
            })
    for i in range(n_real_eval):
        for variant in run_mod.SAME_STYLE_VARIANTS:
            rows.append({
                "image_id": f"ffhq_dev_{i}",
                "package": "ffhq",
                "path": f"ffhq/{i}.png",
                "source": "ffhq",
                "label": 0,
                "split": "ffhq_dev",
                "variant": variant,
                "fold_group": -1,
            })
    df = pd.DataFrame(rows)
    df["row"] = np.arange(len(df), dtype=np.int64)
    return df


def _synthetic_patches(jobs: pd.DataFrame, n_patches: int = 196, dim: int = 32, seed: int = 7) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    n = len(jobs)
    arr = rng.normal(0.0, 0.5, size=(n, n_patches, dim)).astype(np.float32)
    fake_mask = (jobs["label"].to_numpy() == 1)
    # Place a localized signal in the first 16 patches for fake images so attention & topk32 learn cleanly.
    arr[fake_mask, :16, :4] += 2.0
    arr[~fake_mask, :16, :4] -= 2.0
    return torch.from_numpy(arr).to(torch.float16)


def test_build_fold5_dev_jobs_real_manifests_exact_counts_and_embargo():
    main = pd.read_csv(REPO_ROOT / "manifests" / "aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests" / "folds.csv")
    ffhq_dev = pd.read_csv(REPO_ROOT / "manifests" / "ffhq_dev.csv")

    jobs = run_mod.build_fold5_dev_jobs(main, folds, ffhq_dev)

    train5 = jobs[jobs["split"] == "train5"]
    stargan = jobs[jobs["split"] == "stargan_val5"]
    ffhq = jobs[jobs["split"] == "ffhq_dev"]

    assert len(train5) == 33_356
    assert int((train5["label"] == 0).sum()) == 16_678
    assert int((train5["label"] == 1).sum()) == 16_678
    assert set(train5["fold_group"].unique()) == {1, 2, 3, 4}
    assert set(train5["variant"].unique()) == {"orig"}

    assert len(stargan) == 6_000
    assert set(stargan["fold_group"].unique()) == {6}
    assert set(stargan["source"].unique()) == {"STARGAN"}
    assert set(stargan["variant"].unique()) == set(run_mod.SAME_STYLE_VARIANTS)
    assert (stargan["label"] == 1).all()

    assert len(ffhq) == 900
    assert set(ffhq["source"].unique()) == {"ffhq"}
    assert set(ffhq["variant"].unique()) == set(run_mod.SAME_STYLE_VARIANTS)
    assert (ffhq["label"] == 0).all()
    assert set(ffhq["image_id"].unique()) == set(ffhq_dev["image_id"].astype(str))

    assert len(jobs) == 40_256
    # Zero test group 5 images, zero non-STARGAN group 6 images.
    assert int((jobs["fold_group"] == 5).sum()) == 0
    assert int(((jobs["fold_group"] == 6) & (jobs["source"] != "STARGAN")).sum()) == 0
    assert not jobs.duplicated(["image_id", "variant"]).any()


def test_build_fold5_dev_jobs_rejects_ffhq_prereg_overlap():
    main = pd.read_csv(REPO_ROOT / "manifests" / "aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests" / "folds.csv")
    ffhq_dev = pd.read_csv(REPO_ROOT / "manifests" / "ffhq_dev.csv")
    injected_prereg = {str(ffhq_dev["image_id"].iloc[0])}

    with pytest.raises(AssertionError, match="ffhq_prereg"):
        run_mod.build_fold5_dev_jobs(main, folds, ffhq_dev, ffhq_prereg_ids=injected_prereg)


def test_compute_embargo_counts_detects_clean_and_leaked_ids():
    main = pd.read_csv(REPO_ROOT / "manifests" / "aiface_main.csv")
    folds = pd.read_csv(REPO_ROOT / "manifests" / "folds.csv")
    ffhq_dev = pd.read_csv(REPO_ROOT / "manifests" / "ffhq_dev.csv")
    ffhq_prereg_ids = set(
        pd.read_csv(REPO_ROOT / "manifests" / "ffhq_prereg.csv", usecols=["image_id"])["image_id"].astype(str)
    )

    jobs = run_mod.build_fold5_dev_jobs(main, folds, ffhq_dev, ffhq_prereg_ids=ffhq_prereg_ids)
    loaded_ids = set(jobs["image_id"].astype(str))
    assert run_mod.compute_embargo_counts(loaded_ids, main, folds, ffhq_prereg_ids) == (0, 0)

    sample_test_id = str(main.loc[main["fold_group"] == 5, "image_id"].iloc[0])
    sample_prereg_id = next(iter(ffhq_prereg_ids))
    leaked = loaded_ids | {sample_test_id, sample_prereg_id}
    assert run_mod.compute_embargo_counts(leaked, main, folds, ffhq_prereg_ids) == (1, 1)


@pytest.mark.parametrize("arch", ["linear_attention", "gated_attention"])
def test_attention_modules_shapes_softmax_and_gradients(arch: str):
    torch.manual_seed(0)
    module = run_mod.build_attention_module(arch, dim=32)
    x = torch.randn(8, 196, 32)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0])

    logits, pooled, alpha = module(x)
    assert logits.shape == (8,)
    assert pooled.shape == (8, 32)
    assert alpha.shape == (8, 196)
    assert torch.all(alpha >= 0.0)
    assert torch.allclose(alpha.sum(dim=1), torch.ones(8), atol=1e-5)

    # Pooled vector must be exact weighted sum of unmodified input patches.
    expected_pooled = torch.sum(x * alpha.unsqueeze(-1), dim=1)
    assert torch.allclose(pooled, expected_pooled, atol=1e-5)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    for name, param in module.named_parameters():
        assert param.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite gradient for {name}"


@pytest.mark.parametrize("arch", ["linear_attention", "gated_attention"])
def test_train_attention_and_eval_same_style_only(arch: str):
    jobs = _synthetic_fold5_jobs()
    patches_fp16 = _synthetic_patches(jobs, n_patches=196, dim=32, seed=42)

    pooled, diag = run_mod.train_attention_and_extract(
        arch,
        patches_fp16,
        jobs,
        seed=2026,
        epochs=4,
        batch_size=16,
        device=torch.device("cpu"),
    )
    assert pooled.shape == (len(jobs), 32)
    assert pooled.dtype == np.float64
    assert diag["features_finite"] is True
    assert 1.0 <= diag["effective_patches_train"] <= 196.0
    assert 1.0 <= diag["effective_patches_eval"] <= 196.0

    eval_res = run_mod.fit_logistic_and_eval_same_style(pooled, jobs)
    assert eval_res["converged"] is True
    assert eval_res["n_train"] == 48
    assert eval_res["n_real"] == 12
    assert eval_res["n_fake"] == 12
    assert set(eval_res.keys()).isdisjoint({"swap_gap", "benchmark", "reversed"})
    for key in ("auroc_png244", "auroc_jpeg244", "auroc_png112", "mean_same_style_auroc"):
        assert 0.5 <= eval_res[key] <= 1.0


def test_parity_poolings_match_model_extract_definition():
    jobs = _synthetic_fold5_jobs(n_train_per_class=8, n_fake_eval=4, n_real_eval=4)
    patches_fp16 = _synthetic_patches(jobs, n_patches=196, dim=32, seed=123)

    parity = run_mod.compute_parity_poolings(patches_fp16, batch_size=10, device=torch.device("cpu"))

    # Reference definition from kaggle_jobs/model_extract/run.py (PatchEncoder).
    p32 = patches_fp16.float()
    ref_mean = p32.mean(dim=1).to(torch.float16).numpy().astype(np.float64)
    ref_topk32 = p32.topk(32, dim=1).values.mean(dim=1).to(torch.float16).numpy().astype(np.float64)

    assert np.array_equal(parity["mean"], ref_mean)
    assert np.array_equal(parity["topk32"], ref_topk32)

    res_mean = run_mod.fit_logistic_and_eval_same_style(parity["mean"], jobs)
    res_topk32 = run_mod.fit_logistic_and_eval_same_style(parity["topk32"], jobs)
    assert res_mean["converged"] is True
    assert res_topk32["converged"] is True


def test_kernel_yaml_passes_all_five_rtx_pro_6000_offline_gates():
    cfg = load_kernel_config(KERNEL_YAML)
    raw = yaml.safe_load(KERNEL_YAML.read_text(encoding="utf-8"))["kernel"]

    assert cfg.id == "nguyentrann0703/facetrace-local-attn-dev"
    assert cfg.title == "FaceTrace Local Attn Dev"
    assert cfg.code_file == "run.py"
    assert cfg.is_private is True
    assert cfg.enable_gpu is True
    assert cfg.enable_internet is False
    assert cfg.machine_shape == "NvidiaRtxPro6000"
    assert list(cfg.competition_sources) == ["generalist-gaming-agent"]
    assert cfg.expected_hardware_contains == "RTX PRO 6000"

    expected_datasets = [
        "nguyentrann0703/facetrace-local-code",
        "nguyentrann0703/facetrace-dinov3-vitb16-offline",
        "dinhbaobao/aiface-v2-raw",
        "dinhbaobao/aiface-v2-raw-extra",
        "rahulbhalley/ffhq-1024x1024",
    ]
    assert list(cfg.dataset_sources) == expected_datasets
    assert "dinhbaobao/dinov3-vitb16" not in cfg.dataset_sources
    assert list(cfg.required_outputs) == ["result.json", "attention_dev_comparison.csv"]
    assert cfg.metrics_file == "result.json"

    check_paths = {(c["path"], c["op"], c["value"]) for c in raw["json_checks"]}
    assert ("status", "eq", "ok") in check_paths
    assert ("test_images_read", "eq", 0) in check_paths
    assert ("ffhq_prereg_read", "eq", 0) in check_paths
    assert ("all_converged", "eq", True) in check_paths
