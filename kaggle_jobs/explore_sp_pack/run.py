"""Pack the Simplicity Prevails DINOv3-Linear checkpoint (Zhou et al., arXiv 2602.01738) for offline use.

The released file weights/dinov3lin0.pth (26.9 GB, fp32: DINOv3 ViT-7B/16 backbone + linear head) is larger
than one Kaggle output (20 GB). Two kernels download it at a pinned revision, check its sha256 against the
Hugging Face LFS id, and each writes one half of the tensors (unchanged fp32) as safetensors. Shard 0 also
keeps the release code, the DINOv3 ViT-7B/16 config (from transformers' conversion script, the config the
gated facebook/ repo was built with), the COCO test image that script checks against, and a key/shape
check of the checkpoint against a DINOv3ViTModel built from that config on the meta device.

Parameters: {"shard": 0 | 1}
"""

import hashlib
import json
import os
import shutil
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
REPO, REVISION = "Lunahera/simplicityprevails", "2023a5e507de1a7454e258a4587bb06b83e0b8fc"
CKPT, CKPT_SHA256 = "weights/dinov3lin0.pth", "58e35c23fc4e6a279dadedac8191b4a409a760fbdc43837af9f8541a6f7b2fb9"
CONFIG = dict(patch_size=16, hidden_size=4096, intermediate_size=8192, num_hidden_layers=40, num_attention_heads=32,
              query_bias=False, value_bias=False, num_register_tokens=4, use_gated_mlp=True, hidden_act="silu")
COCO = "http://images.cocodataset.org/val2017/000000039769.jpg"
EXPECTED_CLS5 = [0.275439, -0.261353, 0.067772, 0.049936, -0.158747]  # transformers conversion script, vit7b16


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import save_file

    shard = int(PARAMETERS["shard"])
    tmp = Path("/tmp/sp")
    tmp.mkdir(parents=True, exist_ok=True)
    result = {"stage": "download", "shard": shard, "repo": REPO, "revision": REVISION,
              "tmp_free_gb": round(shutil.disk_usage("/tmp").free / 2**30, 1)}
    print(json.dumps(result), flush=True)
    path = Path(hf_hub_download(REPO, CKPT, revision=REVISION, local_dir=str(tmp)))
    result["checkpoint_sha256"] = sha256(path)
    assert result["checkpoint_sha256"] == CKPT_SHA256, "checkpoint sha256 does not match the LFS id"

    result["stage"] = "split"
    state = torch.load(str(path), map_location="cpu", mmap=True, weights_only=False)
    for key in ("state_dict", "model", "model_state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    keys = sorted(state)
    sizes = [state[k].numel() * state[k].element_size() for k in keys]
    half, acc, cut = sum(sizes) / 2, 0, len(keys)
    for i, s in enumerate(sizes):
        acc += s
        if acc >= half:
            cut = i + 1
            break
    mine = keys[:cut] if shard == 0 else keys[cut:]
    target = OUT / "sp_dinov3lin"
    target.mkdir(parents=True, exist_ok=True)
    save_file({k: state[k].contiguous() for k in mine}, str(target / f"shard{shard}.safetensors"))
    result.update(keys_total=len(keys), keys_in_shard=len(mine), dtypes=sorted({str(v.dtype) for v in state.values()}),
                  head_shape=list(state["head.weight"].shape) if "head.weight" in state else None)

    if shard == 0:
        result["stage"] = "extras"
        for name in ("README.md", "models.py", "test_vfm_baselines.py"):
            shutil.copy(hf_hub_download(REPO, name, revision=REVISION, local_dir=str(tmp)), target / name)
        (target / "config_args.json").write_text(json.dumps(CONFIG, indent=1))
        (target / "all_keys.json").write_text(json.dumps({k: list(state[k].shape) for k in keys}, indent=1))
        import urllib.request
        urllib.request.urlretrieve(COCO, target / "coco_000000039769.jpg")
        (target / "expected_cls5.json").write_text(json.dumps(EXPECTED_CLS5))
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        config = DINOv3ViTConfig(**CONFIG)
        config.save_pretrained(str(target))
        with torch.device("meta"):
            model = DINOv3ViTModel(config)
        want = {f"backbone.{k}": list(v.shape) for k, v in model.state_dict().items()}
        have = {k: list(state[k].shape) for k in keys if k.startswith("backbone.")}
        result["meta_check"] = {
            "missing_in_checkpoint": sorted(set(want) - set(have))[:20],
            "unexpected_in_checkpoint": sorted(set(have) - set(want))[:20],
            "shape_mismatch": sorted(k for k in set(want) & set(have) if want[k] != have[k])[:20],
            "n_model": len(want), "n_checkpoint_backbone": len(have)}
        import transformers
        result["transformers"] = transformers.__version__
    result["torch"] = torch.__version__
    manifest = {str(p.relative_to(OUT)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(target.rglob("*")) if p.is_file()}
    (OUT / "artifact_manifest.json").write_text(json.dumps(manifest, indent=1))
    result["files"] = manifest
    result["stage"] = "done"
    return result


if __name__ == "__main__":
    try:
        result = main()
    except BaseException:  # noqa: BLE001
        result = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
        (OUT / "traceback.txt").write_text(traceback.format_exc())
    (OUT / "result.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps(result, indent=1, default=str))
