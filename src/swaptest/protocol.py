"""Shared implementation-freeze and synthetic-input guards; no detector imports."""
from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

REGISTERED_MANIFEST_SHA256 = {
    "aiface_main.csv": "4ffd695db2a7c3390dfb63ac9e9f0b5cfb27dd403af1cf9f9745be5469b0637d",
    "folds.csv": "7526735315b1068908b4b5f7b0365ab8f7de8994f442e3b623c6dd1405fa6053",
    "ffhq_dev.csv": "6842bf306550731ae8eba01ae3ec2c9548b7e3279ce4447776725fb108ecce84",
    "ffhq_prereg.csv": "342e291f30cef3084d313db5a1b69a10d47f4bd497132c8c1905af595440746e",
    "aiface_pilot_v1.csv": "68d2d1c9ff787636f8ce41cb0b834e99df53aae1ce665503c6c0e5d7855c3378",
}


def claim_output_directory(path: Path) -> None:
    """Reserve an empty output for one writer; retain the marker with its evidence."""
    path.mkdir(parents=True, exist_ok=True)
    marker = path / ".facetrace-output.lock"
    try:
        with marker.open("x", encoding="utf-8"):
            pass
    except FileExistsError:
        raise SystemExit("output already reserved; preserve the existing run") from None
    if any(p != marker for p in path.iterdir()):
        marker.unlink()  # Only our newly created, exclusively owned marker.
        raise SystemExit("output directory is no longer empty; preserve the existing run")


def step_two_locked(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    section = re.search(r"^## 11\..*?\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not section:
        return False
    for line in section[1].splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0] == "Hai":
            return bool(cells[1] and re.fullmatch(r"[0-9a-f]{7,40}", cells[2]))
    return False


def _ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "image_id" not in reader.fieldnames:
            raise SystemExit(f"synthetic manifest requires image_id: {path.name}")
        return {row["image_id"] for row in reader}


def enforce_mock_inputs(manifests_dir: Path, outputs: Iterable[Path], repo_root: Path) -> None:
    """Reject registered IDs even in subset, reordered, re-encoded or copied lists."""
    registered = (repo_root / "manifests").resolve()
    if manifests_dir.resolve().is_relative_to(registered):
        raise SystemExit("synthetic/mock inputs cannot use the repository manifests/ directory")
    for output in outputs:
        if output.resolve().is_relative_to((repo_root / "results").resolve()):
            raise SystemExit("synthetic/mock output cannot be written inside results/")
    filenames = ("aiface_main.csv", "ffhq_dev.csv", "ffhq_prereg.csv", "aiface_pilot_v1.csv")
    real_ids = set().union(*(_ids(registered / name) for name in filenames))
    for name in filenames:
        if _ids(manifests_dir / name) & real_ids:
            raise SystemExit(f"synthetic-only mode refused: registered manifest {name} contains actual registered image IDs")


def validate_development_inputs(manifests_dir: Path, outputs: Iterable[Path], repo_root: Path) -> None:
    """Accept the exact registered dev population, or wholly synthetic input/output."""
    trusted = True
    for name, expected in list(REGISTERED_MANIFEST_SHA256.items())[:4]:
        path = manifests_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            trusted = False
            break
    if not trusted:
        enforce_mock_inputs(manifests_dir, outputs, repo_root)
