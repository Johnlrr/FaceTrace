"""Record the Kaggle runtime: GPU, Python, CUDA and preinstalled packages.

Writes /kaggle/working/result.json (validated by tools.kaggle) and pip_freeze.txt.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)


def run(*args: str) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"<{args[0]} unavailable: {exc}>"


result: dict = {"python": platform.python_version(), "cuda_available": False}
try:
    import torch

    result["torch"] = torch.__version__
    result["cuda"] = torch.version.cuda
    result["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        result["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        result["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
except ImportError:
    result["torch"] = None

for package in ("transformers", "timm", "sklearn", "pandas", "numpy", "PIL", "cv2"):
    try:
        result[f"{package}_version"] = getattr(__import__(package), "__version__", "unknown")
    except ImportError:
        result[f"{package}_version"] = None

result["cpu_count"] = os.cpu_count()
result["disk_working"] = run("df", "-h", "/kaggle/working")
result["nvidia_smi"] = run("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv")
(OUT / "pip_freeze.txt").write_text(run(sys.executable, "-m", "pip", "freeze"), encoding="utf-8")
(OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2))
