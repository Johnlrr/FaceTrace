"""Run scripts/explore_analysis.py on Kaggle CPU against extraction outputs mounted as inputs.

Parameters (RESEARCH_HARNESS_PARAMETERS):
  runs: [{"name": ..., "features": ["<path suffix under /kaggle/input>/<file>.npy", ...],
          "detector": false, "replicates": 2000, "external": false,
          "path_order": "<key of results/explore/path_order.json>", "aug": false, "extra": false, "heads": [...]}, ...]
Each run writes /kaggle/working/<name>/ (quantities, cells, rates, thresholds, fits, result.json).
"""

import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

OUT = Path("/kaggle/working")
PARAMETERS = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))


def find(suffix: str) -> Path:
    hits = sorted({h for d in range(7) for h in glob.glob("/kaggle/input/" + "*/" * d + suffix)})
    assert len(hits) == 1, f"{suffix}: expected one match, found {hits[:10]}"
    return Path(hits[0])


def main() -> dict:
    repo = find("scripts/explore_analysis.py").parents[1]
    result = {"stage": "running", "repo": str(repo), "runs": {}}
    for run in PARAMETERS["runs"]:
        start = time.time()
        args = [sys.executable, str(repo / "scripts/explore_analysis.py"), "--name", run["name"],
                "--out", str(OUT / run["name"]), "--replicates", str(run.get("replicates", 2000))]
        for feature in run["features"]:
            path = find(feature)
            args += ["--features", f"{path.parent}:{path.name}"]
        if run.get("detector"):
            args.append("--detector")
        if run.get("external"):
            args.append("--external")
        if run.get("aug"):  # addendum 09/12: path-augmented head and pooled18 thresholds
            args.append("--aug")
        if run.get("extra"):  # addendum 09/12 section 6: null set and unseen storage paths
            args.append("--extra")
        if run.get("heads"):
            args += ["--heads", ",".join(run["heads"])]
        if run.get("path_order"):  # addendum 08/12 section 3: order fixed beforehand from saved aggregates
            orders = json.loads((repo / "results/explore/path_order.json").read_text())
            args += ["--path-order", ",".join(orders[run["path_order"]])]
        print(" ".join(args), flush=True)
        proc = subprocess.run(args, cwd=repo, capture_output=True, text=True)
        (OUT / f"{run['name']}.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
        result["runs"][run["name"]] = {"returncode": proc.returncode, "seconds": round(time.time() - start, 1)}
        print(run["name"], result["runs"][run["name"]], proc.stderr[-2000:] if proc.returncode else "", flush=True)
    result["stage"] = "done" if all(r["returncode"] == 0 for r in result["runs"].values()) else "failed"
    return result


if __name__ == "__main__":
    try:
        RESULT = main()
    except BaseException:  # noqa: BLE001
        RESULT = {"stage": "failed", "error": traceback.format_exc().splitlines()[-1]}
        (OUT / "traceback.txt").write_text(traceback.format_exc())
    (OUT / "result.json").write_text(json.dumps(RESULT, indent=1))
    print(json.dumps(RESULT, indent=1))
