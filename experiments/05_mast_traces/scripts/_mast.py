"""MAST-specific parsing: raw traces -> messages, outcomes, label tables; prompts; step loader.

Everything here reads the files ``00_fetch.py`` downloads under ``raw/mast/``. Nothing that the
judge sees is built from ``note``, ``other_data`` or the file name: those carry the researchers'
annotations, outcomes and identifiers, and are read only into the label and outcome tables.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import _mast_paths as P
from core.traces.condense import Message, strip_noise

FRAMEWORKS = ("AG2", "HyperAgent")


# --------------------------------------------------------------------------- #
# Raw traces
# --------------------------------------------------------------------------- #
@dataclass
class RawTrace:
    framework: str
    instance_id: str
    source_file: str
    human: bool  # the file carries a filled annotation form (``*_human.json``)
    data: dict


def load_traces() -> list[RawTrace]:
    out = []
    for fw in FRAMEWORKS:
        for p in sorted((P.GH / "traces" / fw).glob("*.json")):
            iid = p.name.removesuffix(".json").removesuffix("_human")
            out.append(RawTrace(fw, iid, p.name, p.name.endswith("_human.json"),
                                json.loads(p.read_text())))
    return out


def opaque_order(traces: list[RawTrace], seed: int) -> list[RawTrace]:
    """Traces sorted by sha256(seed:framework:instance_id): ids carry no framework/label signal."""
    def key(t):
        return hashlib.sha256(f"{seed}:{t.framework}:{t.instance_id}".encode()).hexdigest()

    return sorted(traces, key=key)


# --------------------------------------------------------------------------- #
# Outcomes (used only to select the failed traces)
# --------------------------------------------------------------------------- #
def swebench_outcomes() -> dict[str, str]:
    """instance_id -> resolved | no_generation | no_logs (absent = patch produced, unresolved)."""
    res = json.loads((P.SWE / "results" / "results.json").read_text())
    out = {}
    for status, ids in res.items():
        for i in ids:
            out[i] = status
    return out


def outcome(t: RawTrace, swe: dict) -> str:
    if t.framework == "AG2":
        c = t.data["other_data"].get("correct")
        if c not in (True, False):
            raise ValueError(f"AG2 {t.instance_id}: correct={c!r}")
        return "correct" if c else "incorrect"
    return swe.get(t.instance_id, "patch_unresolved")


EXCLUDE = {"correct": "AG2 task solved (other_data.correct = True)",
           "resolved": "SWE-bench issue resolved",
           "no_logs": "SWE-bench evaluation missing (no_logs): outcome undetermined"}


def perturbation(t: RawTrace) -> str | None:
    """AG2: how the GSM problem was perturbed (``other_data.perturbation_type``); else None."""
    return t.data["other_data"].get("perturbation_type") if t.framework == "AG2" else None


# --------------------------------------------------------------------------- #
# Item text
# --------------------------------------------------------------------------- #
HA_PREFIX = re.compile(r"^HyperAgent_\S+ - [A-Z]+ - ")
#: A logger record glued to the end of the previous line (no newline in the raw log) starts a
#: new record too: split there before segmenting.
HA_PREFIX_ANY = re.compile(r"(?=HyperAgent_\S+ - [A-Z]+ - )")
HA_RESPONSE = re.compile(r"^(.+?)'s Response: ?(.*)$", re.S)
HA_ROUTE = re.compile(r"^(\w+->\w+): ?(.*)$", re.S)
FRAMEWORK_NAMES = re.compile(r"(?i)hyper[ _-]?agent|\bag2\b|\bauto[ _-]?gen\b")


def lines(x) -> str:
    return "\n".join(x) if isinstance(x, list) else str(x)


def mask(text: str, instance_id: str) -> tuple[str, int, int]:
    """Instance id -> ``[task-id]``, framework names -> ``[system]``; returns counts too."""
    n_id = text.count(instance_id)
    text = text.replace(instance_id, "[task-id]")
    text, n_fw = FRAMEWORK_NAMES.subn("[system]", text)
    return text, n_id, n_fw


def messages(t: RawTrace) -> list[Message]:
    """Noise-stripped, masked messages in trace order (no merging, no deduplication).

    AG2 trajectories are lists of chat messages. HyperAgent trajectories are raw logs: one
    message per logger record, its speaker taken from ``<agent>'s Response:`` or the
    ``<agent>-><agent>:`` routing prefix, ``log`` otherwise.
    """
    msgs: list[Message] = []
    if t.framework == "AG2":
        for m in t.data["trajectory"]:
            text = "\n".join(strip_noise(ln) for ln in lines(m["content"]).split("\n"))
            msgs.append(Message(m.get("name") or m.get("role") or "agent", text))
    else:
        speaker, buf = None, []
        raw = [piece for rec in t.data["trajectory"]
               for piece in HA_PREFIX_ANY.split(rec.replace("\r", "")) if piece != ""]
        for line in raw:
            if HA_PREFIX.match(line):
                if speaker is not None:
                    msgs.append(Message(speaker, "\n".join(buf)))
                body = strip_noise(line, HA_PREFIX)
                m = HA_RESPONSE.match(body) or HA_ROUTE.match(body)
                speaker, buf = (m.group(1), [m.group(2)]) if m else ("log", [body])
            else:
                if speaker is None:
                    speaker, buf = "log", []
                buf.append(strip_noise(line))
        if speaker is not None:
            msgs.append(Message(speaker, "\n".join(buf)))
    out = []
    for m in msgs:
        sp, _, _ = mask(m.speaker, t.instance_id)
        tx, _, _ = mask(m.text, t.instance_id)
        out.append(Message(sp, tx))
    return out


def task_statement(t: RawTrace, max_words: int) -> tuple[str, int, bool]:
    """Problem statement cut after ``max_words`` words (formatting kept); (text, words, cut)."""
    text = lines(t.data["problem_statement"]).replace("\r", "").strip()
    text, _, _ = mask(text, t.instance_id)
    words = list(re.finditer(r"\S+", text))
    if len(words) <= max_words:
        return text, len(words), False
    cut = words[max_words - 1].end()
    return (f"{text[:cut]}\n[... {len(words) - max_words} words omitted ...]",
            len(words), True)


def item_text(task: str, trace: str) -> str:
    return f"[TASK]\n{task}\n\n[EXECUTION TRACE]\n{trace}"


def raw_source_text(t: RawTrace) -> str:
    """What the item is built from (problem + trajectory, masked), for the leakage check."""
    task = lines(t.data["problem_statement"]).replace("\r", "")
    if t.framework == "AG2":
        traj = "\n".join(lines(m["content"]) for m in t.data["trajectory"])
    else:
        traj = "\n".join(x.replace("\r", "") for x in t.data["trajectory"])
    txt, _, _ = mask(task + "\n" + traj, t.instance_id)
    return txt


# --------------------------------------------------------------------------- #
# The researchers' labels
# --------------------------------------------------------------------------- #
#: Early-taxonomy names that differ only in form across the two annotation forms.
EARLY_ALIASES = {"Blurring roles": "Blurring role(s)", "Blurring role": "Blurring role(s)"}


def early_name(raw: str) -> str:
    return EARLY_ALIASES.get(raw.strip(), raw.strip())


def early_templates(traces: list[RawTrace]) -> dict[str, list[str]]:
    """Per framework, the union of ``note.options`` keys over its annotated files (its form)."""
    tpl = {}
    for fw in FRAMEWORKS:
        keys = []
        for t in traces:
            if t.framework == fw and t.human:
                for k in t.data["note"]["options"]:
                    if early_name(k) not in keys:
                        keys.append(early_name(k))
        tpl[fw] = keys
    return tpl


def early_labels(t: RawTrace, template: list[str]) -> dict[str, float]:
    """1/0 for every category of the framework's form; a key absent from the file is 0."""
    opts = {early_name(k): v for k, v in t.data["note"]["options"].items()}
    bad = {v for v in opts.values() if v not in ("yes", "no")}
    if bad:
        raise ValueError(f"{t.source_file}: unexpected option values {bad}")
    return {c: float(opts.get(c, "no") == "yes") for c in template}


#: Alternative names of three final modes (the MAST-Data dataset card), checked for leakage too.
ALT_MODE_NAMES = {"2.6": "Reasoning-Action Mismatch", "3.2": "No or Incomplete Verification",
                  "3.3": "Incorrect Verification"}
CATEGORY_OF = {"1": "System design issues", "2": "Inter-agent misalignment",
               "3": "Task verification"}


def final_modes() -> list[dict]:
    """The 14 final modes: code, name and first definition sentence from definitions.txt."""
    t = (P.GH / "taxonomy_definitions_examples" / "definitions.txt").read_text()
    hdr = list(re.finditer(r"^(\d\.\d) ([^:\n]+):[ \t]*", t, re.M))
    out = []
    for i, m in enumerate(hdr):
        body = t[m.end(): hdr[i + 1].start() if i + 1 < len(hdr) else len(t)].strip()
        para = re.sub(r"\s+", " ", body.split("\n\n")[0]).strip()
        first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", para, maxsplit=1)[0]
        code = m.group(1)
        out.append({"code": code, "name": m.group(2).strip(), "first_sentence": first,
                    "category": CATEGORY_OF[code[0]], "alt_name": ALT_MODE_NAMES.get(code)})
    codes = [m["code"] for m in out]
    if codes != [f"{a}.{b}" for a, n in ((1, 5), (2, 6), (3, 3)) for b in range(1, n + 1)]:
        raise ValueError(f"unexpected mode list: {codes}")
    return out


# --------------------------------------------------------------------------- #
# Prompts: one fenced block per ``## name`` heading
# --------------------------------------------------------------------------- #
_BLOCK = re.compile(r"^## (\S+)[ \t]*\n+```(\w+)\n(.*?)\n```[ \t]*$", re.M | re.S)


def prompt_blocks(path: Path) -> dict:
    """``{name: text}`` for every fenced block of ``path`` (``json`` blocks parsed)."""
    return {name: (json.loads(body) if lang == "json" else body)
            for name, lang, body in _BLOCK.findall(path.read_text())}


def load_prompts(path: Path = P.PROMPTS) -> dict:
    out = prompt_blocks(path)
    need = {"judge.system", "judge.user", "judge.schema", "taxonomy.system", "taxonomy.user"}
    if need - set(out):
        raise ValueError(f"{path.name} lacks {sorted(need - set(out))}")
    return out


# --------------------------------------------------------------------------- #
# Step scripts as modules (their file names start with a digit)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def step(fname: str):
    """Import ``scripts/<fname>`` (e.g. ``"03_judge_discovery.py"``) as a module."""
    path = P.EXP / "scripts" / fname
    spec = importlib.util.spec_from_file_location(f"mast_step_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
