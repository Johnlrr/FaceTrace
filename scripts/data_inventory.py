"""Count AI-Face v2 images per source, label and extension from the annotation CSVs.

Also marks which sources are present in the local archives, so the scope level
(full / medium / minimum, see PROPOSAL.md section 5) can be decided.

    python scripts/data_inventory.py --raw .work/kaggle/aiface_raw --out results/audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.aiface import ArchiveReader, load_annotations  # noqa: E402

PILOT_SOURCES = {"imdb_wiki", "STARGAN", "stylegan3", "taming_transformer_VQGAN", "AttGAN", "Palette",
                 "StableDiffusion1.5", "StableDiffusion_Inpainting", "latent_diffusion"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/audit")
    args = parser.parse_args()

    table = load_annotations(args.raw)
    available = ArchiveReader(args.raw).available
    inventory = (
        table.groupby(["family", "generator", "label", "extension"])
        .agg(images=("image_id", "size"), archive=("archive", "first"),
             with_identity=("identity", lambda s: float(s.notna().mean())))
        .reset_index()
    )
    inventory["in_local_archives"] = inventory["archive"].isin(available)
    inventory["in_pilot_package"] = inventory["generator"].isin(PILOT_SOURCES)
    args.out.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(args.out / "aiface_annotation_inventory.csv", index=False)
    print(inventory.to_string(index=False))

    total = inventory.groupby("label")["images"].sum()
    by_extension = inventory.groupby(["label", "extension"])["images"].sum()
    print(f"\nreal {total.get(0, 0):,}  AI {total.get(1, 0):,}  (deepfake video frames excluded)")
    print(by_extension.to_string())
    usable = inventory[(inventory["label"] == 1) & (inventory["in_local_archives"] | inventory["in_pilot_package"])]
    print(f"\nAI generators usable now: {usable['generator'].nunique()} of {inventory[inventory['label'] == 1]['generator'].nunique()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
