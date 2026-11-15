"""The one place this experiment's paths and shared objects are built.

No step constructs a path of its own. The unit of organisation for API runs is a **cell**: one
directory under ``raw/cells/`` holding a run's ``cache/`` of content-addressed responses;
``pipeline.yaml``'s ``cells:`` block names them. Analysis outputs go under ``results/``.

``config.yaml`` is the analysis half (data, splits, thresholds, metrics) and ``pipeline.yaml``
the API half (models, prompts, cells, invitations, budget), as in Experiment 2.

Everything here is offline. API keys are read only by the stages that call an API
(:func:`load_keys`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import yaml

import _paths  # noqa: F401  (puts the repo root and this experiment on sys.path)

#: Derived from __file__, not from ``_paths``: another experiment's ``_paths`` may be loaded.
EXPERIMENT = Path(__file__).resolve().parents[1]
ROOT = EXPERIMENT.parents[1]

CONFIG = EXPERIMENT / "config.yaml"
PIPELINE = EXPERIMENT / "pipeline.yaml"
PROMPTS = EXPERIMENT / "prompts"
ANNOTATIONS = EXPERIMENT / "annotations"
RAW = EXPERIMENT / "raw"
OPENREVIEW = RAW / "openreview"  # downloads of step 00 (not shipped; MANIFEST.json is)
NOTES = OPENREVIEW / "notes"
PDFS = OPENREVIEW / "pdfs"
MAIN_TEXT = OPENREVIEW / "main_text"
VERIFY_PDFS = OPENREVIEW / "verify"
MANIFEST = OPENREVIEW / "MANIFEST.json"
CELLS = RAW / "cells"
EMBED_CACHE = RAW / "embed_cache"
HSAE_RAW = RAW / "hypothesaes"
LLOOM_RAW = RAW / "lloom"
OTHER_CALLS = RAW / "costs" / "other_calls.json"
RESULTS = EXPERIMENT / "results"
RES_OR = RESULTS / "openreview"
ITEMS = RESULTS / "items"
GEN = RESULTS / "generation"
QUALITY = RESULTS / "quality"
SPLITS = RESULTS / "splits"
DISC = RESULTS / "discovery"
TAXO = RESULTS / "taxonomy"
FIT = RESULTS / "fit"
FEATURES = RESULTS / "features"
SCORES = RESULTS / "scores"
VALID = RESULTS / "validation"
BASELINES = RESULTS / "baselines"
HSAE = RESULTS / "hypothesaes"
LLOOM = RESULTS / "lloom"
PRED = RESULTS / "prediction"
STYLES = RESULTS / "generation_styles"
TABLES = RESULTS / "tables"

#: Jev-scored feature-set arms. Dr+J is a column subset of D+J.
SCORE_ARMS = ["D+J", "Dr+J", "P+J", "H+J", "L+J"]

#: The four versions of the AI review: (generator, prompt). ``gpt_g1`` is step 02's reviews,
#: the other three are step 02b's.
VERSIONS = ["gpt_g1", "gpt_voice", "haiku_g1", "haiku_voice"]


@lru_cache(maxsize=1)
def cfg() -> dict:
    return yaml.safe_load(CONFIG.read_text())


@lru_cache(maxsize=1)
def pipeline() -> dict:
    return yaml.safe_load(PIPELINE.read_text())


def load_keys() -> None:
    """API keys and the OpenReview login from the environment, or from ``.env`` at the
    repository root (``core.openai_client.load_env``). Called only by stages that call an API."""
    from core.openai_client import load_env

    load_env()


def cell(name: str, create: bool = True) -> Path:
    """Directory of the cell registered under ``cells.<name>`` in pipeline.yaml."""
    c = pipeline()["cells"]
    if name not in c:
        raise KeyError(f"no cell '{name}' in pipeline.yaml; known: {sorted(c)}")
    d = CELLS / c[name]
    if create:
        d.mkdir(parents=True, exist_ok=True)
    elif not d.exists():
        raise FileNotFoundError(f"cell '{name}' -> {d} is not present")
    return d


def cell_cache(name: str) -> Path:
    return cell(name) / "cache"


def years() -> list[int]:
    return [int(y) for y in cfg()["data"]["years"]]


# --------------------------------------------------------------------------- #
# Prompts: prompts/<name>.md holds one fenced block per `## name` heading
# --------------------------------------------------------------------------- #
def load_prompts(name: str) -> dict:
    """``{heading: block}``; only the fenced blocks are read (json blocks parsed)."""
    path = PROMPTS / f"{name}.md"
    text = path.read_text()
    blocks = re.findall(r"^## (\S+)[ \t]*\n+```(\w+)\n(.*?)\n```[ \t]*$", text, re.M | re.S)
    return {k: (json.loads(body) if lang == "json" else body) for k, lang, body in blocks}


def prompt_sha256(name: str) -> str:
    return hashlib.sha256((PROMPTS / f"{name}.md").read_bytes()).hexdigest()


def fill(template: str, **values) -> str:
    """Replace ``[[KEY]]`` placeholders; every placeholder must be given and used."""
    out = template
    for k, v in values.items():
        tok = f"[[{k}]]"
        if tok not in out:
            raise KeyError(f"placeholder {tok} not in template")
        out = out.replace(tok, str(v))
    left = re.findall(r"\[\[[A-Z_]+\]\]", out)
    if left:
        raise KeyError(f"unfilled placeholders {left}")
    return out


# --------------------------------------------------------------------------- #
# OpenReview metadata (written by 00 discover)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def invitations() -> dict:
    return {int(k): v for k, v in json.loads((RES_OR / "invitations.json").read_text()).items()}


def form_fields(year: int) -> dict:
    """``{"text": [...], "rating": f, "confidence": f, "enum": [...]}`` for ``year``'s form.

    Text fields are free-text (``value-regex``) fields in form order, minus
    ``data.drop_text_fields``; every other field is an enum/number stored as a column.
    """
    form = invitations()[year]["review_form"]
    order = sorted(form, key=lambda k: form[k].get("order", 99))
    drop = set((cfg()["data"].get("drop_text_fields") or {}).get(year, []))
    text = [f for f in order if "value-regex" in form[f] and f not in drop]
    d = cfg()["data"]
    return {
        "text": text,
        "rating": d["rating_field"][year],
        "confidence": d["confidence_field"][year],
        "enum": [f for f in order if "value-regex" not in form[f]],
        "order": order,
        "dropped": sorted(drop),
    }


def read_json(p: Path):
    return json.loads(Path(p).read_text())


def _keys(o):
    """Dict keys as JSON allows them: numpy scalars to Python, tuples joined with a space."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if isinstance(k, tuple):
                k = " ".join(map(str, k))
            elif hasattr(k, "item") and not isinstance(k, (str, bytes)):
                k = k.item()
            out[k] = _keys(v)
        return out
    if isinstance(o, (list, tuple)):
        return [_keys(v) for v in o]
    return o


def write_json(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_keys(obj), indent=2, ensure_ascii=False, default=_json_default))


def _json_default(o):
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def env_set(name: str) -> bool:
    return bool(os.environ.get(name))
