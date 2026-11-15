"""HypotheSAEs adapter: the library as installed (``hypothesaes==2.0.1``), wired to this repo.

Nothing in the library is modified. What this module adds:

* **usage logging and a spending cap** -- ``hypothesaes.llm_api.get_client`` is wrapped so
  every ``responses.create`` / ``embeddings.create`` passes through a
  :class:`core.baselines.ledger.UsageLog`, which blocks calls once the step's cap is reached;
* **cache placement** -- the library's annotation and embedding caches default to the
  package's parent directory (site-packages); they are pointed at ``raw/hypothesaes/``;
* **seeded SAE training** with an explicit 10% validation split (the library has no seed);
* **the paper's models** -- interpreter ``gpt-5.4-2026-03-05`` (reasoning "high", as the
  taxonomy and Direct LLM steps), annotator ``gpt-5.4-mini-2026-03-17`` (reasoning "none", as
  our scorer). No temperature is sent (the library's default is None; reasoning models
  reject it), which the outputs record;
* **Batch transport for bulk annotation** -- the library annotates with one synchronous call
  per (text, hypothesis). :func:`batch_submit_annotations` / :func:`batch_collect_annotations`
  send the *same prompt* (the library's ``annotate`` template, the library's truncation) with
  the same model and parameters through the Batch API, parse each reply with the library's
  ``parse_completion``, and write the result into the library's own annotation cache under
  the library's own key. The library's ``annotate_texts_with_concepts`` then reads that cache;
  any pair the batch left unparsed is annotated synchronously by the library itself.

Key: ``OPENAI_KEY_SAE`` must be set in the shell from ``OPENAI_API_KEY``; never written.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import random
from pathlib import Path

import threading
from types import SimpleNamespace

import numpy as np

import hypothesaes.annotate as AN
import hypothesaes.embedding as EM
import hypothesaes.interpret_neurons as IN
import hypothesaes.llm_api as LA
from hypothesaes.quickstart import train_sae as _lib_train_sae
from hypothesaes.utils import load_prompt, truncate_text

from core.baselines.ledger import BudgetExceeded, UsageLog, with_net_retry  # noqa: F401

INTERPRETER = "gpt-5.4-2026-03-05"
INTERPRETER_EFFORT = "high"
ANNOTATOR = "gpt-5.4-mini-2026-03-17"
ANNOTATOR_EFFORT = "none"
EMBED_MODEL = "text-embedding-3-large"
RESPONSES_ENDPOINT = "/v1/responses"


def provenance() -> dict:
    import torch
    return {"library": "hypothesaes", "version": importlib.metadata.version("hypothesaes"),
            "source": "PyPI wheel hypothesaes==2.0.1 (upstream commit 706d897, v2.0.1)",
            "torch": torch.__version__, "interpreter": INTERPRETER,
            "interpreter_reasoning_effort": INTERPRETER_EFFORT, "annotator": ANNOTATOR,
            "annotator_reasoning_effort": ANNOTATOR_EFFORT, "embedding_model": EMBED_MODEL,
            "temperature": None}


# --------------------------------------------------------------------------- #
# Usage logging + spending cap
# --------------------------------------------------------------------------- #
_REAL_GET_CLIENT = LA.get_client
_ACTIVE: dict = {"log": None}


class _Logged:
    def __init__(self, inner, kind):
        self._inner, self._kind = inner, kind

    def create(self, **kw):
        log: UsageLog | None = _ACTIVE["log"]
        if log is None:
            raise RuntimeError("no active UsageLog: call hsae.use_log(...) before any API call")
        rr = _RR
        if self._kind == "responses" and rr["mode"] == "record":
            h = body_hash(kw)
            with rr["lock"]:
                rr["recorded"].setdefault(h, request_body(kw))
            raise RecordedCall(h)
        if self._kind == "responses" and rr["mode"] == "replay":
            h = body_hash(kw)
            with rr["lock"]:
                first = h in rr["store"] and h not in rr["served"]
                if first:
                    rr["served"].add(h)
                    rr["hits"] += 1
            if first:      # a library RETRY of the same body goes live, as it would have
                return SimpleNamespace(output_text=rr["store"][h], output=[], usage=None)
            with rr["lock"]:
                rr["misses"] += 1            # not in the batch output: a real (logged) sync call
        log.check()
        resp = self._inner.create(**kw)
        u = getattr(resp, "usage", None)
        if self._kind == "embeddings":
            log.record(kw.get("model", EMBED_MODEL), getattr(u, "prompt_tokens", 0) or 0, 0,
                       meta={"kind": "embeddings", "n_inputs": len(kw.get("input") or [])})
        else:
            log.record_openai_usage(kw.get("model"), u)
        return resp


class _LoggedClient:
    def __init__(self, inner):
        self._inner = inner
        self.responses = _Logged(inner.responses, "responses")
        self.embeddings = _Logged(inner.embeddings, "embeddings")

    def __getattr__(self, name):
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- #
# Record/replay: run any library step through the Batch API with the library's own logic
# --------------------------------------------------------------------------- #
class RecordedCall(Exception):
    """Raised by the client in record mode; the library treats it as a failed call."""


_RR: dict = {"mode": None, "recorded": {}, "store": {}, "served": set(), "hits": 0,
             "misses": 0, "lock": threading.Lock()}
_BODY_KEYS = ("model", "input", "reasoning", "text", "max_output_tokens", "temperature")


def request_body(kw: dict) -> dict:
    return {k: kw[k] for k in _BODY_KEYS if k in kw and kw[k] is not None}


def body_hash(kw: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(request_body(kw), sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def record_mode() -> None:
    """Every responses.create is recorded (not sent) and raises RecordedCall."""
    _RR.update(mode="record", recorded={})


def replay_mode(store: dict) -> None:
    """responses.create answers from ``store`` {body hash: output text}; misses go live."""
    _RR.update(mode="replay", store=store, served=set(), hits=0, misses=0)


def live_mode() -> None:
    _RR.update(mode=None)


def recorded() -> dict:
    return dict(_RR["recorded"])


def replay_stats() -> dict:
    return {"hits": _RR["hits"], "misses": _RR["misses"]}


def batch_prepare_bodies(bodies: dict, workdir, max_lines=20_000) -> list[str]:
    """Chunk files of recorded request bodies; custom_id = body hash."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if (workdir / "state.json").exists():
        raise SystemExit(f"{workdir}/state.json exists: already submitted")
    items, files = list(bodies.items()), []
    for ci in range(0, len(items), max_lines):
        p = workdir / f"requests_{ci // max_lines:02d}.jsonl"
        with p.open("w") as fh:
            for h, body in items[ci:ci + max_lines]:
                fh.write(json.dumps({"custom_id": h, "method": "POST", "url": RESPONSES_ENDPOINT,
                                     "body": body}, ensure_ascii=False) + "\n")
        files.append(p.name)
    (workdir / "state.json").write_text(json.dumps({f: {"batch_id": None, "status": "pending"}
                                                    for f in files}, indent=2))
    return files


def batch_load_store(workdir, log: UsageLog) -> dict:
    """{body hash: output text} from downloaded outputs; usage logged once (Batch rates)."""
    workdir = Path(workdir)
    sp = workdir / "store.json"
    store = json.loads(sp.read_text()) if sp.exists() else {}
    state = json.loads((workdir / "state.json").read_text())
    for f in state:
        flag, out = workdir / f"collected_{f}.json", workdir / f"output_{f}"
        if flag.exists() or not out.exists():
            continue
        n = 0
        for line in out.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            body = (row.get("response") or {}).get("body") or {}
            if row.get("error") or not body:
                continue
            log.record_openai_usage(body.get("model"), body.get("usage"), transport="batch")
            store[row["custom_id"]] = LA._extract_output_text(body)
            n += 1
        sp.write_text(json.dumps(store))
        flag.write_text(json.dumps({"n": n}))
    return store


def use_log(log: UsageLog | None) -> None:
    """Route every library API call through ``log`` (``None`` forbids calls)."""
    _ACTIVE["log"] = log
    LA.get_client = lambda: _LoggedClient(_REAL_GET_CLIENT())


def set_cache_dir(d) -> Path:
    """Point the library's annotation + embedding caches at ``d`` (created)."""
    d = Path(d)
    (d / "annotation_cache").mkdir(parents=True, exist_ok=True)
    (d / "emb_cache").mkdir(parents=True, exist_ok=True)
    AN.CACHE_DIR = IN.CACHE_DIR = str(d / "annotation_cache")
    EM.CACHE_DIR = str(d / "emb_cache")
    return d


def require_key() -> None:
    if not os.environ.get("OPENAI_KEY_SAE"):
        raise SystemExit("OPENAI_KEY_SAE is not set. In the shell: "
                         'export OPENAI_KEY_SAE="$OPENAI_API_KEY" (never write it to a file)')


# --------------------------------------------------------------------------- #
# Embeddings already computed for this repo (read-only)
# --------------------------------------------------------------------------- #
def store_vectors(store_dir, texts, model: str = EMBED_MODEL, dim: int = 3072) -> np.ndarray:
    """Vectors for ``texts`` from a ``core.cmv.embeddings.EmbeddingStore`` directory.

    Read-only on purpose (``EmbeddingStore.__init__`` may write ``meta.json`` or truncate):
    same key (``sha256(f"{model}::{text}")``) and layout, no writes.
    """
    import hashlib
    store_dir = Path(store_dir)
    meta = json.loads((store_dir / "meta.json").read_text())
    assert meta["model"] == model and meta["dim"] == dim, meta
    index = json.loads((store_dir / "index.json").read_text())
    M = np.memmap(store_dir / "vectors.f32", dtype=np.float32, mode="r").reshape(-1, dim)
    rows = []
    for t in texts:
        k = hashlib.sha256(f"{model}::{t}".encode("utf-8")).hexdigest()
        if k not in index:
            raise KeyError(f"text not in store {store_dir}: {t[:80]!r}")
        rows.append(index[k])
    return np.asarray(M[np.asarray(rows)], dtype=np.float32)


# --------------------------------------------------------------------------- #
# SAE
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_sae(X: np.ndarray, M: int, K: int, seed: int, ckpt_root, *, val_frac=0.1,
              n_epochs=200, patience=5):
    """Vanilla Top-K SAE on ``X`` with a seeded ``val_frac`` validation split from ``X``.

    The library has no seed argument: the split, the weight init and the DataLoader shuffle
    are all driven by the global RNGs seeded here. One checkpoint directory per
    (M, K, seed), because the library names checkpoints by (M, K) only.
    """
    n = len(X)
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(val_frac * n))
    val, tr = X[perm[:n_val]], X[perm[n_val:]]
    seed_everything(seed)
    ckpt = Path(ckpt_root) / f"M{M}_K{K}_seed{seed}"
    sae = _lib_train_sae(tr, M, K, checkpoint_dir=str(ckpt), val_embeddings=val,
                         n_epochs=n_epochs, patience=patience, show_progress=False)
    info = {"M": M, "K": K, "seed": seed, "n_train": int(len(tr)), "n_val": int(n_val),
            "n_epochs": n_epochs, "patience": patience, "checkpoint_dir": _rel(ckpt)}
    return sae, info


def _rel(path) -> str:
    """``path`` from its experiment's ``raw/`` directory on (no machine-specific prefix)."""
    parts = Path(path).parts
    return str(Path(*parts[parts.index("raw"):])) if "raw" in parts else Path(path).name


def activations(sae, X: np.ndarray) -> np.ndarray:
    return sae.get_activations(np.asarray(X, dtype=np.float32), show_progress=False)


# --------------------------------------------------------------------------- #
# Batch transport for bulk annotation (same prompt, model and parameters as the library)
# --------------------------------------------------------------------------- #
def annotation_body(text: str, concept: str, max_words: int | None) -> dict:
    """The request ``annotate_single_text`` + ``get_completion`` would send for this pair."""
    t = truncate_text(text, max_words) if max_words else text
    prompt = load_prompt("annotate").format(hypothesis=concept, text=t)
    return {"model": ANNOTATOR, "input": prompt, "reasoning": {"effort": ANNOTATOR_EFFORT}}


def _cache_path(cache_name: str) -> Path:
    return Path(AN.CACHE_DIR) / f"{cache_name}_hypothesis-eval.json"


def pending_annotations(texts, concepts, cache_name: str) -> list[tuple[str, str]]:
    """(text, concept) pairs not yet in the library's cache, deduplicated by cache key."""
    cache = AN.get_annotation_cache(str(_cache_path(cache_name)))
    out, seen = [], set()
    for text in texts:
        for c in concepts:
            k = AN.generate_cache_key(c, text)
            if k not in cache and k not in seen:
                seen.add(k)
                out.append((text, c))
    return out


def batch_prepare_annotations(pairs, max_words, workdir, max_lines=20_000) -> list[str]:
    """Write JSONL chunk files for ``pairs``; manifest maps custom_id -> library cache key."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    manifest, files = {}, []
    for ci in range(0, len(pairs), max_lines):
        p = workdir / f"requests_{ci // max_lines:02d}.jsonl"
        with p.open("w") as fh:
            for j, (text, c) in enumerate(pairs[ci:ci + max_lines], start=ci):
                cid = f"ann{j:06d}"
                manifest[cid] = {"key": AN.generate_cache_key(c, text)}
                fh.write(json.dumps({"custom_id": cid, "method": "POST", "url": RESPONSES_ENDPOINT,
                                     "body": annotation_body(text, c, max_words)},
                                    ensure_ascii=False) + "\n")
        files.append(p.name)
    (workdir / "manifest.json").write_text(json.dumps(manifest))
    (workdir / "state.json").write_text(json.dumps({f: {"batch_id": None, "status": "pending"}
                                                    for f in files}, indent=2))
    return files


def batch_drive(client, workdir, poll_s: int = 300, max_hours: float = 30.0) -> dict:
    """Submit/poll every chunk until all completed; download outputs. Resumable (state.json).

    A chunk the API fails for its enqueued-token limit is resubmitted once earlier chunks have
    drained (that failure is free); any other failure stops the run.
    """
    import time
    workdir = Path(workdir)
    sp = workdir / "state.json"
    t0 = time.time()
    while True:
        state = json.loads(sp.read_text())
        for f, st in state.items():
            if st["status"] in ("completed",):
                continue
            if st["batch_id"] is None:
                active = sum(1 for s in state.values()
                             if s["batch_id"] and s["status"] not in ("completed", "failed"))
                if st.get("limit_hit") and active:
                    continue                      # wait for the queue to drain first
                up = with_net_retry(lambda: client.files.create(file=(workdir / f).open("rb"), purpose="batch"))
                b = with_net_retry(client.batches.create, input_file_id=up.id,
                                   endpoint=RESPONSES_ENDPOINT, completion_window="24h")
                st.update(batch_id=b.id, status=b.status, input_file_id=up.id)
                print(f"[batch] submitted {f} -> {b.id} ({b.status})", flush=True)
                continue
            b = with_net_retry(client.batches.retrieve, st["batch_id"])
            st["status"] = b.status
            st["counts"] = getattr(b.request_counts, "model_dump", lambda: str(b.request_counts))()
            if b.status == "completed":
                out = workdir / f"output_{f}"
                if b.output_file_id and not out.exists():
                    out.write_text(with_net_retry(client.files.content, b.output_file_id).text)
                if b.error_file_id:
                    (workdir / f"errors_{f}").write_text(with_net_retry(client.files.content, b.error_file_id).text)
                print(f"[batch] {f} completed {st['counts']}", flush=True)
            elif b.status in ("failed", "expired", "cancelled"):
                errs = str(getattr(b, "errors", "")).lower()
                if ("token_limit" in errs or "enqueued" in errs) and st.get("limit_tries", 0) < 6:
                    st.update(batch_id=None, status="pending", limit_hit=True,
                              limit_tries=st.get("limit_tries", 0) + 1)
                    print(f"[batch] {f} hit the enqueued-token limit; will resubmit", flush=True)
                else:
                    sp.write_text(json.dumps(state, indent=2))
                    raise RuntimeError(f"batch {st['batch_id']} for {f}: {b.status} {errs[:500]}")
        sp.write_text(json.dumps(state, indent=2))
        if all(s["status"] == "completed" for s in state.values()):
            return state
        if time.time() - t0 > max_hours * 3600:
            raise TimeoutError(f"batches not done after {max_hours} h: {state}")
        time.sleep(poll_s)


def batch_collect_annotations(client, workdir, cache_name: str, log: UsageLog) -> dict:
    """Parse downloaded outputs with the library's parser; fill the library cache; log usage."""
    workdir = Path(workdir)
    manifest = json.loads((workdir / "manifest.json").read_text())
    state = json.loads((workdir / "state.json").read_text())
    cpath = _cache_path(cache_name)
    cache = AN.get_annotation_cache(str(cpath))
    n_ok = n_unparsed = n_err = 0
    for f, st in state.items():
        done_flag = workdir / f"collected_{f}.json"
        out_file = workdir / f"output_{f}"
        if done_flag.exists() or not out_file.exists():
            continue
        for line in out_file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            body = (row.get("response") or {}).get("body") or {}
            if row.get("error") or not body:
                n_err += 1
                continue
            log.record_openai_usage(body.get("model", ANNOTATOR), body.get("usage"),
                                    transport="batch")
            ann = AN.parse_completion(LA._extract_output_text(body).strip().lower())
            if ann is None:
                n_unparsed += 1
                continue
            cache[manifest[row["custom_id"]]["key"]] = ann
            n_ok += 1
        AN.save_annotation_cache(str(cpath), cache)
        done_flag.write_text(json.dumps({"batch_id": st["batch_id"]}))
    AN.save_annotation_cache(str(cpath), cache)
    return {"ok": n_ok, "unparsed": n_unparsed, "errors": n_err,
            "batch_ids": [s["batch_id"] for s in state.values()]}


def run_batched(fn, workdir, log: UsageLog, client=None):
    """Run library call ``fn()`` through the Batch API: record -> submit -> wait -> replay.

    ``fn`` must be deterministic in the requests it makes (the library's sampling is seeded),
    so the replay pass issues the same bodies and is answered from the batch output. Bodies
    the batch did not answer, and library retries of a body already served, go live (logged at
    synchronous rates). Resumable: a second call skips recording/submission if state exists.
    """
    workdir = Path(workdir)
    client = client or _REAL_GET_CLIENT()
    if not (workdir / "state.json").exists():
        record_mode()
        try:
            fn()
        except Exception as e:      # noqa: BLE001  (expected: nothing was answered in record mode)
            print(f"[batched] record pass ended with {type(e).__name__} (expected)", flush=True)
        finally:
            live_mode()
        bodies = recorded()
        files = batch_prepare_bodies(bodies, workdir)
        (workdir / "recorded.json").write_text(json.dumps({"n_bodies": len(bodies),
                                                           "files": files}))
        print(f"[batched] recorded {len(bodies)} requests -> {len(files)} batch file(s)", flush=True)
    batch_drive(client, workdir)
    store = batch_load_store(workdir, log)
    replay_mode(store)
    try:
        out = fn()
    finally:
        stats = replay_stats()
        live_mode()
    (workdir / "replay_stats.json").write_text(json.dumps(stats))
    print(f"[batched] replay {stats}", flush=True)
    return out, stats
