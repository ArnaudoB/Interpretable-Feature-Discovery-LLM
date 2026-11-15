"""LLooM adapter: ``text_lloom==0.8.2.1`` as installed, driven non-interactively from a script.

Runs in its own environment (``environment/lloom-requirements.txt``: the library pins
``openai<2`` and ``numba<0.61`` -> numpy<2.1, which the repo environment cannot satisfy).
Nothing in the library is modified; every override is here:

* **models**: Distill and Score ``gpt-5.4-mini-2026-03-17``
  with reasoning "none"; Synthesize, Review and ``select_auto`` (they use the synthesis model)
  ``gpt-5.4-2026-03-05`` with reasoning "high"; Cluster ``text-embedding-3-large``.
  ``context_window``, ``cost`` and ``rate_limit`` are passed explicitly, so the library never
  looks up a model name it does not know.
* **call function** (``OpenAIModel(fn=...)``): the library's own call (chat.completions,
  the library's system prompt, ``temperature=0``) plus ``reasoning_effort``, retries on
  rate-limit/timeout/5xx (the library has none and silently turns errors into None), usage
  logged to the :class:`core.baselines.ledger.UsageLog`, and the spending cap. If the API
  rejects ``temperature`` for a model, it is dropped for that model and recorded.
* **token counting / truncation**: ``tiktoken<0.8`` does not know gpt-5.x names, so the
  library's ``encoding_for_model`` would raise inside every call (and the error would be
  swallowed into None results). Fallback: ``o200k_base``.
* **non-interactive**: ``gen(debug=True)`` is the documented path and the only one in which the
  Review step runs (an indentation quirk ties review to ``debug``), but it calls ``input()``
  and IPython's ``display()``. ``input`` answers "y" to the library's two confirmation
  prompts and refuses anything else (so ``submit()``'s email/goal prompts would fail);
  ``display`` is a no-op.
* **randomness**: ``random``/``numpy`` seeded; UMAP (no ``random_state`` in the library) is
  given ``random_state=seed`` through a subclass patched into ``concept_induction.umap``.
  :func:`run_select_auto` records whether ``select_auto`` fell back to ``random.sample``.
* ``lloom.submit()`` is never called: it uploads the session, data included, to the authors'
  server. :func:`forbid_submit` makes any call raise.
"""
from __future__ import annotations

import asyncio
import builtins
import importlib.metadata
import random

import numpy as np
import openai
import tiktoken

import text_lloom.concept_induction as CI
import text_lloom.workbench as WB
from text_lloom.llm import OpenAIEmbedModel, OpenAIModel

from core.baselines.ledger import LIST_PRICES, BudgetExceeded, UsageLog, with_net_retry  # noqa: F401

MINI = "gpt-5.4-mini-2026-03-17"
SYNTH = "gpt-5.4-2026-03-05"
EMBED = "text-embedding-3-large"
EFFORT = {MINI: "none", SYNTH: "high"}
STATE: dict = {"log": None, "temperature_dropped": {}, "retries": 0, "failures": 0,
               "select_auto_fallback": None, "cache": {}, "cache_path": None, "cache_hits": 0,
               "batch": None, "batch_ids": []}
_FALLBACK_ENC = tiktoken.get_encoding("o200k_base")


def provenance() -> dict:
    return {"library": "text_lloom", "version": importlib.metadata.version("text_lloom"),
            "source": "PyPI text_lloom==0.8.2.1 (GitHub HEAD 8252533, 2025-06-04)",
            "openai_sdk": openai.__version__, "distill_model": MINI, "score_model": MINI,
            "synth_model": SYNTH, "cluster_model": EMBED, "reasoning_effort": EFFORT,
            "temperature_dropped": dict(STATE["temperature_dropped"])}


def _enc(name):
    try:
        return tiktoken.encoding_for_model(name)
    except KeyError:
        return _FALLBACK_ENC


def count_tokens_fn(model, text):
    return len(_enc(model.name).encode(text))


def truncate_tokens_fn(model, text, out_token_alloc=1500):
    enc = _enc(model.name)
    toks = enc.encode(text)
    lim = model.context_window - out_token_alloc
    return enc.decode(toks[:lim]) if len(toks) > lim else text


_RETRY = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
          openai.InternalServerError)


async def call_llm_fn(model, prompt):
    """The library's call_llm_fn + reasoning effort, retries, usage logging, spending cap,
    a disk cache (a re-run never re-bills an identical request) and, when
    ``STATE["batch"]`` is set, the Batch API (see :class:`BatchCollector`)."""
    log: UsageLog = STATE["log"]
    if "system_prompt" not in model.args:
        model.args["system_prompt"] = ("You are a helpful assistant who helps with identifying "
                                       "patterns in text examples.")
    prompt = model.truncate_fn(model, prompt, out_token_alloc=1500)
    kw = {"model": model.name,
          "messages": [{"role": "system", "content": model.args["system_prompt"]},
                       {"role": "user", "content": prompt}]}
    if model.args.get("reasoning_effort"):
        kw["reasoning_effort"] = model.args["reasoning_effort"]
    if model.name not in STATE["temperature_dropped"]:
        kw["temperature"] = model.args.get("temperature", 0)
    key = _cache_key(kw)
    hit = STATE["cache"].get(key)
    if hit is not None:
        STATE["cache_hits"] += 1
        return hit["text"], tuple(hit["tokens"])
    log.check()
    if STATE["batch"] is not None:
        text, usage = await STATE["batch"].submit(key, kw, op=model.args.get("op"))
        tokens = (usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        _cache_put(key, text, tokens)
        return text, tokens
    res = None
    for attempt in range(8):
        try:
            res = await model.client.chat.completions.create(**kw)
            break
        except openai.BadRequestError as e:
            if "temperature" in kw and "temperature" in str(e).lower():
                STATE["temperature_dropped"][model.name] = str(e)[:300]
                kw.pop("temperature")
                continue
            STATE["failures"] += 1
            raise
        except _RETRY:
            STATE["retries"] += 1
            await asyncio.sleep(min(60, 2 * 2 ** attempt))
    if res is None:
        STATE["failures"] += 1
        raise RuntimeError("LLM call failed after retries")
    log.record_openai_usage(model.name, res.usage, meta={"op": model.args.get("op")})
    u = res.usage
    text = res.choices[0].message.content
    _cache_put(key, text, (u.prompt_tokens, u.completion_tokens))
    return text, (u.prompt_tokens, u.completion_tokens)


# --------------------------------------------------------------------------- #
# Disk cache + Batch API collector
# --------------------------------------------------------------------------- #
def _cache_key(kw: dict) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(kw, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _cache_put(key, text, tokens) -> None:
    import json
    if text is None:
        return
    STATE["cache"][key] = {"text": text, "tokens": list(map(int, tokens))}
    if STATE["cache_path"] is not None:
        with open(STATE["cache_path"], "a") as fh:
            fh.write(json.dumps({"key": key, "text": text, "tokens": list(map(int, tokens))}) + "\n")


def use_cache(path) -> int:
    """Load (and append to) a JSONL request cache at ``path``. Returns the entries loaded."""
    import json
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    STATE["cache_path"] = path
    STATE["cache"] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                STATE["cache"][r["key"]] = r
    return len(STATE["cache"])


class BatchCollector:
    """Gathers the concurrent calls of one LLooM operator and sends them as ONE Batch job.

    LLooM fires an operator's calls together (``asyncio.gather``; ``rate_limit=None`` in batch
    mode so they are not staggered). Requests are queued; once the queue has been quiet for
    ``quiet_s`` they are written to a JSONL file, submitted to ``/v1/chat/completions`` with
    the same body a synchronous call would send, polled, and each awaiting call is resolved
    with its own response. Usage is logged at Batch rates.
    """

    def __init__(self, workdir, api_key, quiet_s=5.0, poll_s=30.0):
        from pathlib import Path
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.client = openai.OpenAI(api_key=api_key)
        self.quiet_s, self.poll_s = quiet_s, poll_s
        self.pending: dict = {}
        self.last = 0.0
        self.task = None
        self.n_jobs = 0

    async def submit(self, key, body, op=None):
        import time
        loop = asyncio.get_running_loop()
        if key not in self.pending:
            self.pending[key] = (body, loop.create_future(), op)
        self.last = time.time()
        if self.task is None or self.task.done():
            self.task = asyncio.ensure_future(self._flusher())
        return await self.pending[key][1]

    async def _flusher(self):
        import time
        while True:
            await asyncio.sleep(1.0)
            if not self.pending:
                return
            if time.time() - self.last < self.quiet_s:
                continue
            todo, self.pending = self.pending, {}
            try:
                await self._run(todo)
            except Exception as e:  # noqa: BLE001
                for _, fut, _ in todo.values():
                    if not fut.done():
                        fut.set_exception(e)

    async def _run(self, todo):
        import json
        self.n_jobs += 1
        tag = f"job{self.n_jobs:03d}_{len(todo)}"
        f = self.dir / f"{tag}.jsonl"
        with f.open("w") as fh:
            for key, (body, _, _) in todo.items():
                fh.write(json.dumps({"custom_id": key, "method": "POST",
                                     "url": "/v1/chat/completions", "body": body},
                                    ensure_ascii=False) + "\n")
        up = await asyncio.to_thread(with_net_retry, lambda: self.client.files.create(
            file=f.open("rb"), purpose="batch"))
        b = await asyncio.to_thread(with_net_retry, self.client.batches.create, input_file_id=up.id,
                                    endpoint="/v1/chat/completions", completion_window="24h")
        print(f"[lloom-batch] {tag}: {b.id} submitted", flush=True)
        STATE["batch_ids"].append(b.id)
        while b.status not in ("completed", "failed", "expired", "cancelled"):
            await asyncio.sleep(self.poll_s)
            b = await asyncio.to_thread(with_net_retry, self.client.batches.retrieve, b.id)
        print(f"[lloom-batch] {tag}: {b.status} {b.request_counts}", flush=True)
        if b.status != "completed":
            raise RuntimeError(f"batch {b.id} {b.status}: {getattr(b, 'errors', '')}")
        out = (await asyncio.to_thread(with_net_retry, self.client.files.content,
                                       b.output_file_id)).text
        (self.dir / f"{tag}_output.jsonl").write_text(out)
        got = set()
        log: UsageLog = STATE["log"]
        for line in out.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["custom_id"]
            body = (row.get("response") or {}).get("body") or {}
            _, fut, op = todo[key]
            got.add(key)
            if row.get("error") or not body.get("choices"):
                STATE["failures"] += 1
                fut.set_exception(RuntimeError(f"batch line error: {row.get('error')}"))
                continue
            log.record_openai_usage(body.get("model"), body.get("usage"), transport="batch",
                                    meta={"op": op})
            fut.set_result((body["choices"][0]["message"]["content"], body.get("usage") or {}))
        for key, (_, fut, _) in todo.items():
            if key not in got and not fut.done():
                STATE["failures"] += 1
                fut.set_exception(RuntimeError("missing from batch output"))


#: Observed on the first live call (smoke run, 2026-11-09); a Batch line cannot retry without it.
SYNTH_TEMPERATURE_ERROR = ("Error code: 400 - Unsupported value: 'temperature' does not support 0 "
                           "with this model. Only the default (1) value is supported.")


def use_batch(workdir, api_key) -> None:
    """Route every LLM call through the Batch API (embeddings stay synchronous).

    gpt-5.4 at reasoning "high" rejects ``temperature=0`` (seen live in the smoke run), so the
    synthesis model's temperature is dropped up front; the mini model accepts it and keeps it.
    """
    STATE["temperature_dropped"].setdefault(SYNTH, SYNTH_TEMPERATURE_ERROR)
    STATE["batch"] = BatchCollector(workdir, api_key)


def call_embed_fn(model, texts_arr):
    log: UsageLog = STATE["log"]
    log.check()
    resp = model.client.embeddings.create(input=[str(t) for t in texts_arr], model=model.name)
    log.record(model.name, resp.usage.prompt_tokens, 0, meta={"op": "cluster-embed"})
    return [r.embedding for r in resp.data], resp.usage.prompt_tokens


def _openai_model(name, api_key, rate_limit, op):
    pin, _, pout = LIST_PRICES["gpt-5.4-mini" if name == MINI else "gpt-5.4"]
    m = OpenAIModel(name=name, api_key=api_key, fn=call_llm_fn, rate_limit=rate_limit or (1, 1),
                    context_window=400_000, cost=(pin / 1e6, pout / 1e6),
                    reasoning_effort=EFFORT[name], op=op)
    m.rate_limit = rate_limit                 # None = no staggering (the constructor would look it up)
    m.truncate_fn = truncate_tokens_fn
    m.count_tokens_fn = count_tokens_fn
    return m


def make_session(df, text_col, id_col, api_key, log: UsageLog, seed: int):
    """A ``lloom`` workbench with the paper's models, seeded, logging into ``log``."""
    STATE["log"] = log
    seed_everything(seed)
    b = STATE["batch"] is not None          # batch mode: fire an operator's calls together
    distill = _openai_model(MINI, api_key, None if b else (100, 10), "distill")
    score = _openai_model(MINI, api_key, None if b else (100, 10), "score")
    synth = _openai_model(SYNTH, api_key, None if b else (20, 10), "synth")
    cluster = OpenAIEmbedModel(name=EMBED, api_key=api_key, fn=call_embed_fn, batch_size=2048,
                               cost=(LIST_PRICES[EMBED][0] / 1e6, 0))
    cluster.count_tokens_fn = count_tokens_fn
    sess = WB.lloom(df=df, text_col=text_col, id_col=id_col, distill_model=distill,
                    cluster_model=cluster, synth_model=synth, score_model=score)
    forbid_submit(sess)
    return sess


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    base = CI.umap.UMAP if not hasattr(CI.umap, "_orig_UMAP") else CI.umap._orig_UMAP

    class SeededUMAP(base):
        def __init__(self, *a, **kw):
            kw.setdefault("random_state", seed)
            super().__init__(*a, **kw)

    CI.umap._orig_UMAP = base
    CI.umap.UMAP = SeededUMAP


def non_interactive() -> None:
    def _input(msg=""):
        if "Proceed with" in str(msg):
            print(f"{msg}y  [auto]")
            return "y"
        raise RuntimeError(f"unexpected interactive prompt refused: {msg!r}")
    builtins.input = _input
    builtins.display = lambda *a, **k: None


def _no_submit(*a, **k):
    raise RuntimeError("lloom.submit() uploads the session to a remote server; forbidden")


def forbid_submit(sess=None) -> None:
    """Replace ``lloom.submit`` at class level (keeps sessions picklable)."""
    WB.lloom.submit = _no_submit


async def run_select_auto(sess, max_concepts: int) -> dict:
    """``select_auto`` with a record of whether its ``random.sample`` fallback fired."""
    n_before = len(sess.concepts)
    called = {"fallback": False}
    orig = WB.random.sample

    def _sample(pop, k):
        called["fallback"] = True
        return orig(pop, min(k, len(pop)))
    WB.random.sample = _sample
    try:
        await sess.select_auto(max_concepts=max_concepts)
    finally:
        WB.random.sample = orig
    STATE["select_auto_fallback"] = called["fallback"]
    active = [c for c in sess.concepts.values() if c.active]
    return {"n_generated": n_before, "max_concepts": max_concepts, "n_selected": len(active),
            "random_fallback_fired": called["fallback"]}
