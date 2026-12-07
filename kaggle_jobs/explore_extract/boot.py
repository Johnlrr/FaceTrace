"""Kernel entry point: runs kaggle_jobs/explore_extract/run.py from the attached code dataset.

The kernel source stays this small file, so a code change only needs a new version of the
private code dataset (dinhbaobao/facetrace-code-explore), not a new kernel version: the
interactive editor (which gets RTX Pro 6000 sooner than a queued saved version) then runs
the updated code after the dataset input is refreshed. Parameters arrive in
RESEARCH_HARNESS_PARAMETERS (embedded by the harness, or set by hand in the editor).
"""

import glob
import runpy

hits = sorted({h for depth in range(5) for h in
               glob.glob("/kaggle/input/" + "*/" * depth + "kaggle_jobs/explore_extract/run.py")})
assert len(hits) == 1, f"expected one run.py in the code dataset, found {hits}"
print(f"running {hits[0]}", flush=True)
runpy.run_path(hits[0], run_name="__main__")
