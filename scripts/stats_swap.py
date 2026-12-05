"""Statistics from saved logits, without fitting or scoring a detector.

Examples (from the repo root):
  python scripts/stats_swap.py --mode dev --scores <dev scores> --out-dir .work/stats_dev --replicates 20
  python scripts/stats_swap.py --mode official --scores <scores.csv> --out-dir results/swap
  python scripts/stats_swap.py --mode official --head-set local --scores <scores_local.csv> --out-dir results/local/stats

Official mode requires the implementation freeze and the registered 2000 draws /
seed 2026. Mock mode requires invented, disjoint manifests outside manifests/ and
refuses to write into results/. Before a large run, time a small development or
synthetic run and extrapolate; CPU work over ten minutes belongs on Kaggle.

Dev input must include STARGAN jpeg244 from the authorized development trial.
The ordinary model_score.py --mode dev output alone lacks these pairs; use an
augmented export of the dev trial logits. Missing pairs are never fabricated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.swaptest.stats import analyze_scores  # noqa: E402

MANIFEST_SHA256 = {
    "aiface_main.csv": "4ffd695db2a7c3390dfb63ac9e9f0b5cfb27dd403af1cf9f9745be5469b0637d",
    "folds.csv": "7526735315b1068908b4b5f7b0365ab8f7de8994f442e3b623c6dd1405fa6053",
    "ffhq_dev.csv": "6842bf306550731ae8eba01ae3ec2c9548b7e3279ce4447776725fb108ecce84",
    "ffhq_prereg.csv": "342e291f30cef3084d313db5a1b69a10d47f4bd497132c8c1905af595440746e",
    "aiface_pilot_v1.csv": "68d2d1c9ff787636f8ce41cb0b834e99df53aae1ce665503c6c0e5d7855c3378",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_record(path: Path, expected: str | None) -> dict:
    """Retain actual bytes; accept Git's CRLF checkout only when LF bytes match exactly."""
    data = path.read_bytes()
    raw = hashlib.sha256(data).hexdigest()
    record = {"path": str(path), "sha256": raw}
    if expected is not None:
        canonical = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
        if raw != expected and canonical != expected:
            raise SystemExit(f"registered manifest SHA-256 mismatch: {path.name}")
        record.update(registered_sha256=expected, lf_sha256=canonical,
                      crlf_checkout=raw != expected)
    return record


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


def _mock_inputs_only(manifests_dir: Path, out_dir: Path) -> None:
    registered = REPO_ROOT / "manifests"
    destination = out_dir.resolve()
    results = (REPO_ROOT / "results").resolve()
    if manifests_dir.resolve().is_relative_to(registered.resolve()) or destination.is_relative_to(results):
        raise SystemExit("mock mode requires synthetic manifests outside manifests/ and output outside results/")
    # Copying a registered manifest to a different directory must not bypass the guard.
    real_ids = set()
    synthetic_ids = set()
    for filename in ("aiface_main.csv", "ffhq_dev.csv", "ffhq_prereg.csv"):
        real_ids.update(pd.read_csv(registered / filename, usecols=["image_id"]).image_id)
        synthetic_ids.update(pd.read_csv(manifests_dir / filename, usecols=["image_id"]).image_id)
    if real_ids & synthetic_ids:
        raise SystemExit("mock mode requires synthetic image IDs disjoint from all registered images")


def run(*, mode: str, scores_path: Path, manifests_dir: Path, out_dir: Path,
        head_set: str = "main", replicates: int = 2000, seed: int = 2026,
        prereg_path: Path = REPO_ROOT / "PREREGISTRATION.md") -> dict:
    if mode not in ("dev", "official", "mock") or head_set not in ("main", "local"):
        raise ValueError("invalid mode or head set")
    # Enforce the embargo before opening even a single saved score file.
    locked = step_two_locked(prereg_path) if prereg_path.is_file() else False
    if mode == "official":
        if not locked:
            raise SystemExit("official statistics refused: step two is not locked in PREREGISTRATION.md section 11")
        if replicates != 2000 or seed != 2026:
            raise SystemExit("official statistics require 2000 bootstrap replicates and seed 2026")
        if head_set == "local":
            text = prereg_path.read_text(encoding="utf-8")
            section = re.search(r"^## 12\..*?\n(.*)", text, re.M | re.S)
            if not section or "selected_pooling=topk32" not in section[1]:
                raise SystemExit("official Local statistics require the topk32 selection record in section 12")
    if head_set == "local" and out_dir.resolve().is_relative_to((REPO_ROOT / "results/swap").resolve()):
        raise SystemExit("Local statistics must use a separate directory outside results/swap")
    if mode == "mock":
        _mock_inputs_only(manifests_dir, out_dir)
    if mode == "official" and (out_dir / "stats_report.json").exists():
        raise SystemExit("official statistics output already exists; preserve it and use a new output directory")
    if (out_dir / "stats_report.json").exists():
        old = json.loads((out_dir / "stats_report.json").read_text(encoding="utf-8"))
        if old.get("mode") == "official":
            raise SystemExit("refusing to overwrite an existing official statistics run")
        if old.get("mode") != mode:
            raise SystemExit("refusing to mix development, mock and official output directories")
        if old.get("head_set") != head_set:
            raise SystemExit("refusing to mix main and Local output directories")

    started = time.perf_counter()
    names = list(MANIFEST_SHA256) if mode != "dev" else list(MANIFEST_SHA256)[:4]
    provenance = {}
    for name in names:
        path = manifests_dir / name
        provenance[name] = manifest_record(path, MANIFEST_SHA256[name] if mode != "mock" else None)
    main = pd.read_csv(manifests_dir / "aiface_main.csv", keep_default_na=False)
    folds = pd.read_csv(manifests_dir / "folds.csv")
    ffhq = {name: pd.read_csv(manifests_dir / f"ffhq_{name}.csv") for name in ("dev", "prereg")}
    scores = pd.read_csv(scores_path)
    provenance["scores.csv"] = {"path": str(scores_path), "sha256": sha256(scores_path)}
    progress_start = time.perf_counter()

    def progress(done, total):
        elapsed = time.perf_counter() - progress_start
        print(json.dumps({"bootstrap": done, "total": total,
                          "elapsed_seconds": round(elapsed, 2),
                          "eta_seconds": round(elapsed / done * (total - done), 2)}), file=sys.stderr)

    arguments = dict(mode="dev" if mode == "dev" else "official", head_set=head_set,
                     replicates=replicates, seed=seed, progress=progress)
    result = analyze_scores(scores, main, folds, ffhq, **arguments)
    outputs = {"stats_cells.csv": result.cells, "swap_quantities.csv": result.quantities}
    if not result.intervention.empty:
        outputs["intervention_quantities.csv"] = result.intervention
    if mode != "dev":
        pilot = pd.read_csv(manifests_dir / "aiface_pilot_v1.csv", usecols=["image_id"])
        progress_start = time.perf_counter()
        sensitivity = analyze_scores(scores, main, folds, ffhq, **arguments,
                                     excluded_ids=set(pilot.image_id), omit_inpainting=True)
        outputs["stats_cells_sensitivity.csv"] = sensitivity.cells
        outputs["swap_quantities_sensitivity.csv"] = sensitivity.quantities
        if not sensitivity.intervention.empty:
            outputs["intervention_quantities_sensitivity.csv"] = sensitivity.intervention
    if mode == "mock":
        for table in outputs.values():
            if "decision" in table:
                table["decision"] = "synthetic_only"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, table in outputs.items():
        table.to_csv(out_dir / name, index=False, float_format="%.12g")
        files[name] = {"rows": len(table), "sha256": sha256(out_dir / name)}
    report = {**result.report, "mode": mode, "step_two_locked": locked,
              "synthetic_only": mode == "mock", "head_set": head_set,
              "inputs": provenance, "outputs": files,
              "code_sha256": {str(path.relative_to(REPO_ROOT)): sha256(path) for path in
                              (Path(__file__), REPO_ROOT / "src/swaptest/stats.py")},
              "versions": {"python": sys.version.split()[0], "pandas": pd.__version__},
              "seconds": round(time.perf_counter() - started, 3)}
    (out_dir / "stats_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("dev", "official", "mock"), required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, default=REPO_ROOT / "manifests")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--head-set", choices=("main", "local"), default="main")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    report = run(mode=args.mode, scores_path=args.scores, manifests_dir=args.manifests,
                 out_dir=args.out_dir, head_set=args.head_set, replicates=args.replicates, seed=args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
