"""Target-blind path orders of docs/ADDENDUM_20261208.md section 3, from saved aggregates.

For each system X: the unchanged file first, then the other 17 paths by decreasing mean AI-Face APCER
(original head or detector) over the six systems other than X; ties keep the PATHS order.
Writes results/explore/path_order.json ({system: [18 paths]}).

  .venv/bin/python scripts/explore_path_order.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.swaptest.explore_variants import PATHS  # noqa: E402

SYSTEMS = {"dinov3_vitb16_full": "orig_head", "dinov3_vitl16": "orig_head", "dinov2_vitl14": "orig_head",
           "clip_vitl14": "orig_head", "npr": "detector", "univfd": "detector", "sp_dinov3lin": "detector"}


def orders() -> dict[str, list[str]]:
    rate = {}
    for system, head in SYSTEMS.items():
        r = pd.read_csv(ROOT / "results/explore" / system / "rates_mean.csv")
        r = r[(r["head"] == head) & (r["pop"] == "aiface4") & (r.metric == "apcer") & r.path.isin(PATHS)]
        rate[system] = r.set_index("path").estimate.reindex(list(PATHS))
    rate = pd.DataFrame(rate)
    out = {}
    for system in SYSTEMS:
        others = rate.drop(columns=system).mean(axis=1)
        rest = sorted(PATHS[1:], key=lambda q: (-others[q], PATHS.index(q)))
        out[system] = [PATHS[0], *rest]
    return out


if __name__ == "__main__":
    result = orders()
    (ROOT / "results/explore/path_order.json").write_text(json.dumps(result, indent=1) + "\n")
    for k, v in result.items():
        print(k, ",".join(v))
