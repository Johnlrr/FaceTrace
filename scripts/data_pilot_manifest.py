"""Write manifests/aiface_pilot_v1.csv: the v1 pilot (32k images) with file metadata.

    python scripts/data_pilot_manifest.py --pilot data/aiface_pilot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.manifest import finalize_manifest  # noqa: E402
from src.audit.metadata import image_metadata  # noqa: E402
from src.audit.packages import PackageReader, pilot_table  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=REPO_ROOT / "data/aiface_pilot/unpacked")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "manifests/aiface_pilot_v1.csv")
    args = parser.parse_args()

    table = pilot_table(args.pilot, args.cache)
    reader = PackageReader({"pilot": args.pilot}, cache_dir=args.cache)
    metadata = pd.DataFrame(
        [image_metadata(reader.read("pilot", path), path) for path in table["path"]], index=table.index
    )
    reader.close()
    manifest = finalize_manifest(pd.concat([table, metadata], axis=1))
    manifest.to_csv(args.out, index=False)
    print(f"{len(manifest):,} images -> {args.out}")
    print(manifest.groupby(["v1_split", "generator", "true_format", "width"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
