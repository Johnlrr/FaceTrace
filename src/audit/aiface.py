"""AI-Face v2 annotations and archives: one normalized table, and byte access to images.

Annotation paths look like `/AI_Face_imagesV2/<Family>/<Folder>/<rest>`. Archives are the
per-folder ZIP files of the official download (stored as `<Family>__<Folder>.zip.bin`
on Kaggle so they are not unpacked). Inside an archive the top directory is renamed
(e.g. `StableDiffusion1.5_wiki_processed_process/`), but `<rest>` is unchanged.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pandas as pd

FAMILIES = {"GANs": "gan", "DMs": "diffusion", "Real": "real", "deepfakes": "deepfake"}
FOLDER_RENAMES = {"ProGAN images": "ProGAN"}
ANNOTATION_FILES = ("train_data.csv", "test_data.csv")

_IMDB_ID = re.compile(r"^(nm\d+)_")
_WIKI_ID = re.compile(r"^(\d+)_\d{4}-\d{1,2}-\d{1,2}_\d{4}")


def parse_image_path(path: str) -> dict[str, str]:
    """Split an annotation path into family, archive folder, generator and inner path."""
    parts = PurePosixPath(path.replace("\\", "/")).parts
    family_index = next(i for i, part in enumerate(parts) if part in FAMILIES)
    family_folder, folder = parts[family_index], parts[family_index + 1]
    rest = "/".join(parts[family_index + 2 :])
    if folder == "CommercialTools":
        generator = parts[family_index + 2]  # dalle2 / if / midjourney
    elif family_folder == "Real":
        generator = {"FFHQ": "ffhq", "imdb_wiki": "imdb_wiki"}.get(folder, folder)
    else:
        generator = FOLDER_RENAMES.get(folder, folder)
    return {
        "family": FAMILIES[family_folder],
        "archive": f"{family_folder}__{folder}",
        "generator": generator,
        "inner_path": rest,
    }


def identity_key(generator: str, inner_path: str) -> str | None:
    """Person key used to keep one person in one split.

    IMDb images carry the person id (nm...). Wikipedia-style names `<id>_<dob>_<year>`
    identify the source photo; Stable Diffusion images built from Wikipedia photos keep
    that name, so a generated face and its source photo share a key. FFHQ images are
    distinct people. CelebA-derived sets carry no identity information.
    """
    name = PurePosixPath(inner_path).name
    if match := _IMDB_ID.match(name):
        return f"imdb:{match.group(1)}"
    if match := _WIKI_ID.match(name):
        return f"wiki:{match.group(1)}"
    if generator == "ffhq":
        return f"ffhq:{PurePosixPath(name).stem}"
    return None


def load_annotations(directory: Path, include_deepfakes: bool = False) -> pd.DataFrame:
    """One row per annotated image with normalized source columns."""
    frames = []
    for file_name in ANNOTATION_FILES:
        frame = pd.read_csv(directory / file_name, encoding="utf-8-sig")
        frame["aiface_split"] = file_name.split("_")[0]
        frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    parsed = pd.DataFrame([parse_image_path(path) for path in table["Image Path"]])
    table = pd.concat([table, parsed], axis=1)
    if not include_deepfakes:
        table = table[table["family"] != "deepfake"].reset_index(drop=True)
    table["label"] = table["Target"].astype(int)
    table["extension"] = table["inner_path"].map(
        lambda value: PurePosixPath(value).suffix.lower().lstrip(".").replace("jpg", "jpeg")
    )
    table["identity"] = [identity_key(g, p) for g, p in zip(table["generator"], table["inner_path"], strict=False)]
    table["image_id"] = table["archive"] + "/" + table["inner_path"]
    return table


class ArchiveReader:
    """Read image bytes out of the per-folder ZIP archives, keeping archives open."""

    def __init__(self, directory: Path) -> None:
        self.paths = {
            path.name.split(".zip")[0]: path
            for path in sorted(directory.glob("*.zip*"))
            if "__" in path.name
        }
        self._open: dict[str, tuple[zipfile.ZipFile, str]] = {}

    @property
    def available(self) -> set[str]:
        return set(self.paths)

    def _archive(self, archive: str) -> tuple[zipfile.ZipFile, str]:
        if archive not in self._open:
            handle = zipfile.ZipFile(self.paths[archive])
            first = next(name for name in handle.namelist() if not name.endswith("/"))
            self._open[archive] = (handle, first.split("/", 1)[0])
        return self._open[archive]

    def top_folder(self, archive: str) -> str:
        """The renamed top directory inside an archive (e.g. `MMD_GAN_CelebA`)."""
        return self._archive(archive)[1]

    def read(self, archive: str, inner_path: str) -> bytes:
        handle, top = self._archive(archive)
        return handle.read(f"{top}/{inner_path}")

    def members(self, archive: str) -> Iterator[str]:
        """Inner paths (relative to the renamed top folder) of every file in an archive."""
        handle, top = self._archive(archive)
        prefix = top + "/"
        for name in handle.namelist():
            if name.startswith(prefix) and not name.endswith("/"):
                yield name[len(prefix) :]

    def close(self) -> None:
        for handle, _ in self._open.values():
            handle.close()
        self._open.clear()
