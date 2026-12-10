"""Run scripts/refit_variance.py on Kaggle CPU (docs/ADDENDUM_20261210.md section 9), several processes in parallel.

Parameters (RESEARCH_HARNESS_PARAMETERS): {"start": int, "stop": int, "procs": 4}
Writes /kaggle/working/refit/replicates_<a>_<b>.csv per process and result.json.
"""

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

P = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
OUT = Path("/kaggle/working")


def find(suffix):
    hits = sorted({h for d in range(7) for h in glob.glob("/kaggle/input/" + "*/" * d + suffix)})
    assert len(hits) == 1, f"{suffix}: {hits[:10]}"
    return Path(hits[0])


repo = find("scripts/refit_variance.py").parents[1]
features = find("facetrace-extract/cls.npy").parent
start, stop, procs = P["start"], P["stop"], P.get("procs", 4)
edges = [start + (stop - start) * i // procs for i in range(procs + 1)]
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
t0 = time.time()
jobs = [subprocess.Popen([sys.executable, str(repo / "scripts/refit_variance.py"), "--features", str(features),
                          "--out", str(OUT / "refit"), "--start", str(a), "--stop", str(b)], env=env)
        for a, b in zip(edges, edges[1:]) if b > a]
codes = [j.wait() for j in jobs]
done = sum(len(open(f).read().splitlines()) - 1 for f in glob.glob(str(OUT / "refit/*.csv")))
result = {"stage": "done" if all(c == 0 for c in codes) else "failed", "codes": codes, "replicates_done": done,
          "seconds": round(time.time() - t0), "gpu": "none"}
(OUT / "result.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result))
