"""Import-path bootstrap. Imported for its side effect, before any local import.

Running ``python scripts/NN_something.py`` puts ``scripts/`` on ``sys.path`` (Python does that
for the script's own directory); this module then adds the repository root (for the shared
library ``core``) and this experiment's directory. Nothing else in the tree manipulates
``sys.path``. No installation step and no ``PYTHONPATH`` are required.

Tests import this experiment's ``_paths``/``_config``/``_judge`` under unique module names
(``tests/test_iclr_replay.py``), because every experiment ships modules of these names.
"""

from __future__ import annotations

import sys
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parents[1]  # experiments/04_iclr_ai_reviews
ROOT = EXPERIMENT.parents[1]  # repository root

for _p in (str(EXPERIMENT), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
