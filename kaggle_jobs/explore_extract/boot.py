"""Kernel entry point: runs kaggle_jobs/explore_extract/run.py from the attached code dataset.

The kernel source stays this small file, so a code change only needs a new version of the
private code dataset (dinhbaobao/facetrace-code-explore), not a new kernel version.

Parameters arrive in RESEARCH_HARNESS_PARAMETERS (embedded by the harness, or set by hand in
the editor). With {"runs": [{...}, {...}]} the runs execute one after another in the same
session, each writing to /kaggle/working/<out_subdir or backbone>/. A run with
"job": "sdxl_generate" runs kaggle_jobs/explore_sdxl/run.py instead (SDXL-Turbo images).
A top-level result.json lists the stage and error count of every run.
"""

import gc
import glob
import json
import os
import runpy
from pathlib import Path


def find(suffix: str) -> str:
    hits = sorted({h for depth in range(5) for h in glob.glob("/kaggle/input/" + "*/" * depth + suffix)})
    assert len(hits) == 1, f"expected one {suffix} in the code dataset, found {hits}"
    return hits[0]


params = json.loads(os.environ.get("RESEARCH_HARNESS_PARAMETERS", "{}"))
summary, ok = {}, True
for one in params.get("runs", [params]):
    if "runs" in params:
        one = {"out_subdir": one.get("backbone", one.get("job", "run")), **one}  # an explicit out_subdir wins
    script = find("kaggle_jobs/explore_sdxl/run.py" if one.get("job") == "sdxl_generate"
                  else "kaggle_jobs/explore_extract/run.py")
    os.environ["RESEARCH_HARNESS_PARAMETERS"] = json.dumps(one)
    print(f"=== {script} {one}", flush=True)
    try:
        runpy.run_path(script, run_name="__main__")
    except BaseException as exc:  # noqa: BLE001
        print(f"run failed: {exc!r}", flush=True)
    path = Path("/kaggle/working") / one.get("out_subdir", "") / "result.json"
    res = json.loads(path.read_text()) if path.exists() else {"stage": "missing"}
    summary[one.get("out_subdir", "run")] = {"stage": res.get("stage"), "errors": res.get("errors"),
                                             "checks": res.get("checks")}
    ok = ok and res.get("stage") == "done" and not res.get("errors")
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
if "runs" in params:
    try:
        import torch
        gpu = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        gpu = None
    Path("/kaggle/working/result.json").write_text(json.dumps(
        {"stage": "done" if ok else "failed", "gpu": gpu, "runs": summary}, indent=1, default=str))
print(json.dumps(summary, indent=1, default=str), flush=True)
