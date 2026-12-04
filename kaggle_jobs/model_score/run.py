"""Kaggle wrapper of scripts/model_score.py: fit the 24 heads and write scores.csv.

Features come from the output of kernel dinhbaobao/facetrace-extract (version pinned in
kernel.yaml); the code and manifests from dataset dinhbaobao/facetrace-code. Parameter
`mode`: "dev" (development rows only) or "official" (refused until step two is recorded).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))


def one_match(pattern: str) -> Path:
    hits = sorted({h for depth in range(6) for h in glob.glob("/kaggle/input/" + "*/" * depth + pattern)})
    assert len(hits) == 1, f"{pattern}: expected one match, found {hits[:10]}"
    return Path(hits[0])


if __name__ == "__main__":
    try:
        repo = one_match("scripts/model_score.py").parents[1]
        sys.path.insert(0, str(repo))
        from scripts.model_score import run

        result = run(PARAMETERS.get("mode", "dev"), one_match("cls.npy").parent, OUT, repo=repo)
        result["stage"] = "done"
    except BaseException:  # noqa: BLE001  (SystemExit from the refusals included)
        (OUT / "traceback.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        result = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
    import os as _os
    result["cpu_count"] = _os.cpu_count()
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
