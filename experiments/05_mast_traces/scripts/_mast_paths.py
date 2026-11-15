"""Paths and configuration of Experiment 5. Import first, for its side effect on ``sys.path``.

Running ``python scripts/NN_something.py`` puts ``scripts/`` on ``sys.path`` (Python does that
for the script's own directory), which is how this module becomes importable. It then adds the
repository root, for the shared library ``core``. It is named distinctly from the other
experiments' ``_paths`` so that one test process can import several experiments' helpers.

Two discovery runs share the items of step 01 and one response cache:

* :data:`ALL` -- the 249 retained traces (steps 02, 03 and 06);
* :data:`ANNOTATED` -- the 54 of them that the MAST researchers annotated (step 05).

:class:`RunDirs` says where each run reads its items and writes its outputs.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]  # experiments/05_mast_traces
ROOT = EXP.parents[1]  # repository root
for _p in (str(ROOT), str(EXP / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RAW = EXP / "raw"
MAST = RAW / "mast"  # the pinned downloads of step 00 (not redistributed) and MANIFEST.json
GH = MAST / "github"
SWE = MAST / "swebench"
CACHE = RAW / "cache"  # LLM responses, content-addressed (core.judging.cache)
BATCH = RAW / "batch"  # Batch API request/response files of a paid run (not shipped)
RES = EXP / "results"
LABELS = RES / "labels"  # the researchers' labels (step 01; rebuilt from the download)
TABLES = RES / "tables"
ANNOTATIONS = EXP / "annotations"
PROMPTS = EXP / "prompts" / "discovery.md"
PLACEMENT_PROMPTS = EXP / "prompts" / "placement.md"


@dataclass(frozen=True)
class RunDirs:
    """Where one discovery run reads its items and writes its outputs."""

    name: str
    items: Path  # items.parquet, trace_index.parquet
    graph: Path  # pairs.parquet, build_report.json
    discovery: Path  # judged comparisons, cited phrases, collect_report.json
    taxonomy: Path  # dimension table, taxonomy call, phrase -> criterion mapping
    batch: Path  # Batch API files of a paid run


ALL = RunDirs("all", RES / "items", RES / "graph", RES / "discovery", RES / "taxonomy_all",
              BATCH / "discovery")
_A = RES / "annotated54"
ANNOTATED = RunDirs("annotated54", _A / "items", _A / "graph", _A / "discovery", _A / "taxonomy",
                    BATCH / "annotated54" / "discovery")


def cfg() -> dict:
    return yaml.safe_load((EXP / "config.yaml").read_text())
