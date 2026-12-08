"""Download stabilityai/sdxl-turbo (fp16 weights and configs) at a pinned revision, with sha256 manifest."""

import hashlib
import json
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> dict:
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info("stabilityai/sdxl-turbo").sha
    target = OUT / "models/sdxl-turbo"
    snapshot_download("stabilityai/sdxl-turbo", revision=revision, local_dir=str(target),
                      allow_patterns=["*.json", "*.txt", "tokenizer*/*", "*fp16.safetensors"])
    (target / "REVISION").write_text(revision + "\n")
    manifest = {str(p.relative_to(OUT)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(target.rglob("*")) if p.is_file() and ".cache" not in p.parts}
    (OUT / "artifact_manifest.json").write_text(json.dumps(manifest, indent=1))
    return {"stage": "done", "model": "stabilityai/sdxl-turbo", "revision": revision, "files": len(manifest),
            "bytes": sum(v["bytes"] for v in manifest.values())}


if __name__ == "__main__":
    try:
        result = main()
    except BaseException:  # noqa: BLE001
        result = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
        (OUT / "traceback.txt").write_text(traceback.format_exc())
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
