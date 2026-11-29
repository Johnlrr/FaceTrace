"""Build manifests/aiface_main.csv: every available generator, grouped for generator-held-out folds.

Sources: the per-folder archives (dataset `aiface-v2-raw`, file metadata from
scripts/data_audit_metadata.py) and, for sources not downloaded yet, the v1 pilot package.
Per generator up to --per-generator AI images; generators below --min-images are dropped
(the three commercial tools are merged first). Generators are paired one GAN with one
diffusion model per group, spreading JPEG sources over different groups. Real images
are grouped by identity hash, so a person never appears in two splits of a fold.

Design `imdb_wiki_real` (manifests/aiface_main.csv): real images are imdb_wiki only.
Design `format_balanced` (manifests/aiface_balanced.csv, only when FFHQ real images are
available): same fold groups, real images drawn from imdb_wiki (JPEG) and FFHQ (PNG) so
that in every group real and AI images have the same JPEG/PNG counts.

    python scripts/data_build_manifest.py --raw .work/kaggle/aiface_raw \
        --file-metadata outputs/audit/aiface_file_metadata.csv.gz \
        --pilot-manifest manifests/aiface_pilot_v1.csv
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.audit.aiface import ArchiveReader  # noqa: E402
from src.audit.manifest import N_GROUPS, finalize_manifest, fold_roles, format_balanced_reals  # noqa: E402
from src.audit.packages import raw_member_path  # noqa: E402


def raw_pool(raw_dir: Path, file_metadata: Path) -> pd.DataFrame:
    table = pd.read_csv(file_metadata)
    reader = ArchiveReader(raw_dir)
    tops = {archive: reader.top_folder(archive) for archive in table["archive"].unique()}
    reader.close()
    table["path"] = [
        raw_member_path(archive, tops[archive], inner) for archive, inner in zip(table["archive"], table["inner_path"], strict=False)
    ]
    table["package"] = "raw"
    table["dataset"] = "aiface"
    table = table.rename(columns={"generator": "source_generator"})
    return table


def sample_fakes(pool: pd.DataFrame, per_generator: int, min_images: int, seed: int) -> pd.DataFrame:
    fakes = finalize_manifest(pool[pool["label"] == 1].assign(fold_group=pd.NA))
    picked, dropped = [], []
    for generator, group in fakes.groupby("generator", sort=True):
        if len(group) < min_images:
            dropped.append(f"{generator} ({len(group)})")
            continue
        picked.append(group.sample(n=min(per_generator, len(group)), random_state=seed))
    if dropped:
        print("dropped (too few images):", ", ".join(dropped))
    return pd.concat(picked, ignore_index=True)


def assign_generator_groups(fakes: pd.DataFrame, n_groups: int = N_GROUPS) -> dict[str, int]:
    """Pair GANs (JPEG first) with diffusion models (PNG first); extras go round-robin."""
    info = fakes.groupby("generator").agg(family=("family", "first"), fmt=("true_format", lambda s: s.mode()[0]))
    gans = sorted(info[info["family"] == "gan"].index, key=lambda g: (info.loc[g, "fmt"] != "jpeg", g.lower()))
    diffusion = sorted(info[info["family"] == "diffusion"].index, key=lambda g: (info.loc[g, "fmt"] == "jpeg", g.lower()))
    groups: dict[str, int] = {}
    order: list[str] = []
    for index in range(max(len(gans), len(diffusion))):
        order.extend(items[index] for items in (gans, diffusion) if index < len(items))
    pairs = list(zip(gans, diffusion, strict=False))
    for index, (gan, diff) in enumerate(pairs[:n_groups]):
        groups[gan] = groups[diff] = index + 1
    leftovers = [g for g in order if g not in groups]
    for index, generator in enumerate(leftovers):
        groups[generator] = (index + len(pairs[:n_groups])) % n_groups + 1
    return groups


def identity_group(key: str, n_groups: int = N_GROUPS) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % n_groups + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--file-metadata", type=Path, required=True)
    parser.add_argument("--pilot-manifest", type=Path, required=True)
    parser.add_argument("--per-generator", type=int, default=2000)
    parser.add_argument("--min-images", type=int, default=800)
    parser.add_argument("--reals-per-group", type=int, default=3000,
                        help="Cap on imdb_wiki real images per fold group in the main design")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "manifests/aiface_main.csv")
    args = parser.parse_args()

    raw = raw_pool(args.raw, args.file_metadata)
    pilot = pd.read_csv(args.pilot_manifest, dtype={"identity": "string"})
    pilot = pilot.drop(columns=["generator"])
    # Pilot images fill only the sources that are not in the local archives.
    missing_sources = set(pilot["source_generator"]) - set(raw["source_generator"])
    pilot = pilot[pilot["source_generator"].isin(missing_sources)]
    pool = pd.concat([raw, pilot], ignore_index=True, sort=False)
    print("sources from pilot package:", ", ".join(sorted(missing_sources)))

    fakes = sample_fakes(pool, args.per_generator, args.min_images, args.seed)
    groups = assign_generator_groups(fakes)
    fakes["fold_group"] = fakes["generator"].map(groups)
    # Some generators start from the same source photo (StableDiffusion1.5 and
    # StableDiffusion_Inpainting both use wiki photos). Keep such a person only in the
    # lowest group that has them, so no person is in two groups.
    first_group = fakes.dropna(subset=["identity"]).groupby("identity")["fold_group"].min()
    shared = fakes["identity"].notna() & (fakes["fold_group"] != fakes["identity"].map(first_group))
    print(f"AI images whose person is already in an AI image of a lower group (removed): {int(shared.sum())}")
    print(fakes[shared].groupby("generator").size().to_string())
    fakes = fakes[~shared].copy()

    reals = finalize_manifest(pool[pool["label"] == 0].assign(fold_group=pd.NA))
    fake_identities = set(fakes["identity"].dropna())
    linked = reals["identity"].isin(fake_identities)
    print(f"real images whose person also appears in an AI image (removed): {int(linked.sum())}")
    reals = reals[~linked].copy()
    keys = reals["identity"].fillna(reals["image_id"])
    reals["fold_group"] = keys.map(identity_group)

    imdb = reals[reals["generator"] == "imdb_wiki"]
    imdb = imdb.sample(frac=1.0, random_state=args.seed).groupby("fold_group").head(args.reals_per_group)
    manifest = pd.concat([fakes, imdb], ignore_index=True)
    manifest["fold_group"] = manifest["fold_group"].astype(int)
    manifest["design"] = "imdb_wiki_real"
    manifest = finalize_manifest(manifest).sort_values(["label", "fold_group", "generator", "image_id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.out, index=False)
    fold_roles().to_csv(args.out.parent / "folds.csv", index=False)

    if (reals["generator"] == "ffhq").any():
        balanced_fakes, balanced_reals = format_balanced_reals(fakes, reals, seed=args.seed)
        balanced = pd.concat([balanced_fakes, balanced_reals], ignore_index=True)
        balanced["fold_group"] = balanced["fold_group"].astype(int)
        balanced["design"] = "format_balanced"
        balanced = finalize_manifest(balanced).sort_values(["label", "fold_group", "generator", "image_id"])
        balanced_path = args.out.parent / "aiface_balanced.csv"
        balanced.to_csv(balanced_path, index=False)
        print(f"\nformat-balanced design: {len(balanced):,} images -> {balanced_path}")
        print(balanced.groupby(["fold_group", "label", "true_format"]).size().unstack("true_format").to_string())
    else:
        print("\nno FFHQ real images available: format-balanced design not built")

    print(f"\n{len(manifest):,} images -> {args.out}")
    print(manifest.groupby(["fold_group", "label", "generator", "true_format"]).size().to_string())
    with_identity = manifest.dropna(subset=["identity"])
    real_groups = with_identity[with_identity["label"] == 0].groupby("identity")["fold_group"].nunique()
    print(f"real identities spanning more than one group (must be 0): {int((real_groups > 1).sum())}")
    fake_groups = with_identity[with_identity["label"] == 1].groupby("identity")["fold_group"].nunique()
    print(f"AI identities spanning more than one group (must be 0): {int((fake_groups > 1).sum())}")
    any_groups = with_identity.groupby("identity")["fold_group"].nunique()
    print(f"identities spanning more than one group, real or AI (must be 0): {int((any_groups > 1).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
