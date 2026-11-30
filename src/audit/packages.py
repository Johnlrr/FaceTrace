"""Uniform byte access to images in the two Kaggle packages used by manifests.

  raw    dinhbaobao/aiface-v2-raw: per-folder ZIP archives `<Family>__<Folder>.zip.bin`;
         manifest `path` = "<archive file>::<member name inside the zip>"
  pilot  nguyentrann0703/aiface-pilot-32k-single-bin: one gzip tar `aiface_pilot_32k.bin`
         with train/val/test folders; manifest `path` = "<member name inside the tar>"
  ffhq   rahulbhalley/ffhq-1024x1024: the original FFHQ 1024x1024 PNGs, used in place of
         AI-Face's Real/FFHQ archive (same 70,000 images, same total size: 89.2 GiB);
         manifest `path` = "images1024x1024/<5-digit number>.png"

ZIP archives allow random access and stay open. A gzip tar does not (every seek would
decompress from the start), so the pilot is unpacked once, sequentially, into a cache
folder (`cache_dir`, e.g. /kaggle/tmp/pilot) and read from disk afterwards.
Kaggle may mount a dataset with or without an extra folder level, so roots are searched
recursively.
"""

from __future__ import annotations

import csv
import io
import tarfile
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from .aiface import identity_key, parse_image_path

PILOT_ARCHIVE = "aiface_pilot_32k.bin"
FFHQ_FOLDER = "images1024x1024"


def _find(root: Path, pattern: str) -> Path:
    hits = sorted(root.rglob(pattern)) if root.is_dir() else []
    if root.is_file() and root.match(pattern):
        hits = [root]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {pattern} under {root}, found {len(hits)}")
    return hits[0]


class PackageReader:
    """Read image bytes by (package, path) as written in a manifest."""

    def __init__(self, roots: dict[str, str | Path], cache_dir: str | Path | None = None) -> None:
        self.roots = {name: Path(root) for name, root in roots.items()}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._zips: dict[str, zipfile.ZipFile] = {}
        self._pilot_dir: Path | None = None
        self._ffhq_dir: Path | None = None

    def _ffhq_root(self) -> Path:
        """Folder that holds images1024x1024/ (searched a few levels down, not recursively)."""
        if self._ffhq_dir is None:
            root = self.roots["ffhq"]
            hits = [c.parent for depth in range(4)
                    for c in sorted(root.glob("/".join(["*"] * depth + [FFHQ_FOLDER]))) if c.is_dir()]
            if len(hits) != 1:
                raise FileNotFoundError(f"expected one {FFHQ_FOLDER}/ under {root}, found {hits}")
            self._ffhq_dir = hits[0]
        return self._ffhq_dir

    def _pilot_files(self) -> Path:
        if self._pilot_dir is None:
            self._pilot_dir = unpack_pilot(self.roots["pilot"], self.cache_dir)
        return self._pilot_dir

    def read(self, package: str, path: str) -> bytes:
        if package == "raw":
            archive, member = path.split("::", 1)
            if archive not in self._zips:
                self._zips[archive] = zipfile.ZipFile(_find(self.roots["raw"], archive))
            return self._zips[archive].read(member)
        if package == "pilot":
            return (self._pilot_files() / path).read_bytes()
        if package == "ffhq":
            return (self._ffhq_root() / path).read_bytes()
        raise ValueError(f"unknown package: {package}")

    def reading_order(self, manifest: pd.DataFrame) -> pd.DataFrame:
        """Rows sorted so archives are read front to back (Kaggle inputs are slow at random
        access: about 6 images/s in manifest order on a 5 GB zip). Adds `archive_file`
        and `offset`; keep rows of one archive together when splitting work."""
        archive_file = manifest["path"].where(manifest["package"] != "raw", manifest["path"].str.split("::").str[0])
        offsets = []
        for package, path, archive in zip(manifest["package"], manifest["path"], archive_file, strict=True):
            if package == "raw":
                if archive not in self._zips:
                    self._zips[archive] = zipfile.ZipFile(_find(self.roots["raw"], archive))
                offsets.append(self._zips[archive].getinfo(path.split("::", 1)[1]).header_offset)
            else:
                offsets.append(0)
        ordered = manifest.assign(archive_file=archive_file.where(manifest["package"] == "raw", manifest["package"]),
                                  offset=offsets)
        return ordered.sort_values(["archive_file", "offset", "path"], kind="stable")

    def close(self) -> None:
        for handle in self._zips.values():
            handle.close()
        self._zips.clear()


def unpack_pilot(pilot_root: Path, cache_dir: Path | None = None) -> Path:
    """Unpack the pilot tar once (sequential read); reuse the folder if already complete."""
    target = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "aiface_pilot_32k"
    done = target / ".unpacked"
    if not done.exists():
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(_find(pilot_root, PILOT_ARCHIVE), mode="r|*") as tar:
            for member in tar:
                if member.isfile() and ".." not in Path(member.name).parts and not member.name.startswith("/"):
                    destination = target / member.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source:
                        destination.write_bytes(source.read())
        done.write_text("ok\n", encoding="utf-8")
    return target


def open_image_bytes(package: str, path: str, roots: dict[str, str | Path]) -> bytes:
    """One-off read; prefer PackageReader for many images."""
    reader = PackageReader(roots)
    try:
        return reader.read(package, path)
    finally:
        reader.close()


def ffhq_path(inner_path: str) -> str:
    """AI-Face names FFHQ images `52497.png`; the original release uses `52497` zero-padded."""
    return f"{FFHQ_FOLDER}/{int(Path(inner_path).stem):05d}.png"


def raw_member_path(archive: str, top_folder: str, inner_path: str) -> str:
    return f"{archive}.zip.bin::{top_folder}/{inner_path}"


def pilot_table(pilot_root: Path, cache_dir: Path | None = None) -> pd.DataFrame:
    """The pilot's own split manifests, normalized to the shared manifest columns."""
    files = unpack_pilot(pilot_root, cache_dir)
    rows = []
    for split in ("train", "val", "test"):
        with open(files / split / "manifest.csv", "rb") as handle:
            for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8")):
                parsed = parse_image_path(row["original_path"])
                rows.append(
                    {
                        "image_id": f"{parsed['archive']}/{parsed['inner_path']}",
                        "package": "pilot",
                        "path": f"{split}/{row['path']}",
                        "dataset": "aiface",
                        "generator": parsed["generator"],
                        "family": parsed["family"],
                        "label": int(row["label"]),
                        "identity": identity_key(parsed["generator"], parsed["inner_path"]),
                        "v1_split": split,
                    }
                )
    return pd.DataFrame(rows)
