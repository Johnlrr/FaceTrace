"""Perceptual hashing to find the same face image across datasets despite re-encoding.

pHash: grayscale, resize to 32x32, 2-D DCT, keep the 8x8 lowest frequencies (without
the DC term's influence on the median), threshold at the median -> 64 bits. Two copies of
one photo that differ only in format, JPEG quality or mild resizing stay within a few bits.

Aligned face crops look alike at this resolution: on AI-Face, pairs at 4-6 bits were
different people when checked by eye, pairs at 0-2 bits were the same photo or an
attribute edit of it. The default threshold is therefore 2 bits.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from PIL import Image

_N = 32
_K = np.arange(_N)
_DCT = np.sqrt(2.0 / _N) * np.cos(np.pi * (2 * _K[None, :] + 1) * _K[:, None] / (2 * _N))
_DCT[0, :] /= np.sqrt(2.0)


def phash(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as image:
        gray = np.asarray(image.convert("L").resize((_N, _N), Image.Resampling.LANCZOS), dtype=np.float64)
    low = (_DCT @ gray @ _DCT.T)[:8, :8].ravel()
    bits = low > np.median(low[1:])
    return int(sum(1 << i for i, bit in enumerate(bits) if bit))


def hamming(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def near_duplicates(left: pd.DataFrame, right: pd.DataFrame, max_distance: int = 2) -> pd.DataFrame:
    """Pairs (left row, right row) whose pHash differ in at most `max_distance` bits.

    Both frames need `image_id` and `phash` (int, or the 16-digit hex string stored in
    CSVs). Candidates share one of 4 bands of 16 bits exactly: by pigeonhole every pair
    within 3 bits is found. Exact distances are then checked.
    """
    def as_int(value) -> int:
        return int(value, 16) if isinstance(value, str) else int(value)

    left = left.assign(phash=left["phash"].map(as_int))
    right = right.assign(phash=right["phash"].map(as_int))

    def bands(frame: pd.DataFrame) -> pd.DataFrame:
        values = np.array(frame["phash"].tolist(), dtype=np.uint64)
        parts = [
            pd.DataFrame({"image_id": frame["image_id"].to_numpy(), "band": b,
                          "key": (values >> np.uint64(16 * b)) & np.uint64(0xFFFF)})
            for b in range(4)
        ]
        return pd.concat(parts, ignore_index=True)

    candidates = bands(left).merge(bands(right), on=["band", "key"], suffixes=("_left", "_right"))
    candidates = candidates[["image_id_left", "image_id_right"]].drop_duplicates()
    hashes_left = dict(zip(left["image_id"], left["phash"], strict=True))
    hashes_right = dict(zip(right["image_id"], right["phash"], strict=True))
    candidates["distance"] = [
        hamming(int(hashes_left[a]), int(hashes_right[b]))
        for a, b in zip(candidates["image_id_left"], candidates["image_id_right"], strict=True)
    ]
    return candidates[candidates["distance"] <= max_distance].reset_index(drop=True)


def merge_linked_keys(keys: pd.Series, pairs: pd.DataFrame) -> pd.Series:
    """Union keys (e.g. identities) that are joined by a duplicate photo.

    `keys` maps image_id (index) to a key; `pairs` has image_id_left / image_id_right.
    Returns image_id -> representative key (the smallest key of its connected set), so a
    photo filed under two people puts both people in the same fold group.
    """
    parent: dict[str, str] = {}

    def find(key: str) -> str:
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for left, right in zip(pairs["image_id_left"], pairs["image_id_right"], strict=True):
        if left in keys.index and right in keys.index:
            a, b = find(str(keys[left])), find(str(keys[right]))
            if a != b:
                parent[max(a, b)] = min(a, b)
    return keys.astype(str).map(find)
