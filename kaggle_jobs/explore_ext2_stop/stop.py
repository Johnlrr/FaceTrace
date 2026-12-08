"""Supersedes the queued T4 version of facetrace-explore-ext2: the job now runs on RTX as facetrace-explore-ext2r."""
import json
from pathlib import Path

Path("/kaggle/working/result.json").write_text(json.dumps({"stage": "done", "note": "superseded by facetrace-explore-ext2r"}))
print("superseded by facetrace-explore-ext2r")
