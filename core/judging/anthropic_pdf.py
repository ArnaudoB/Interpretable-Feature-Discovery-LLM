"""A Messages API request whose user turn carries a PDF (Anthropic, base64 ``document`` block).

The Anthropic counterpart of :class:`core.judging.pdf_requests.PdfRequestSpec`. It has the same
duck interface (``custom_id``, ``model``, ``endpoint``, ``cache_version``, ``cache_key()``,
``max_output_tokens``, ``meta``), and its records use the repo cache format
(:mod:`core.judging.cache`): ``text``, ``usage.input_tokens``, ``usage.output_tokens``,
``request_hash``. So ``core.judging.stages.replay`` and the experiment's ``usable`` checks work
unchanged.

* **Cache key.** It hashes ``pdf_key``, the content identity of the cut PDF, never the bytes, a
  path or an upload id. The PDF goes as an Anthropic Files API ``file_id`` when one is set
  (:func:`upload_pdfs`; keeps batch requests small and avoids the 32 MB inline-request limit),
  else inline base64 from ``pdf_path``.
* **Structured output.** ``output_config.format`` carries a ``json_schema``: the same schema dict
  the OpenAI path sends, without its ``name``.
* **Thinking.** It is sent as given (``{"type": "disabled"}`` by default, to match the OpenAI
  generator's no-reasoning setting). Claude Haiku 5.5 accepts ``disabled`` at its default effort.
* **Pinned model.** A response served by any other model raises and is not cached.
* **Refusals.** A response with ``stop_reason == "refusal"`` is cached with ``error`` set, so it
  counts as unusable and goes to the retry path.
* **Batches** (:func:`batch_submit` / :func:`batch_collect`): one Message Batch per chunk. Results
  are keyed by ``custom_id`` because they arrive in any order.
"""
from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from core.judging import cache
from core.judging.cache import request_hash

ANTHROPIC_ENDPOINT = "anthropic:/v1/messages"


@dataclass(frozen=True)
class AnthropicPdfSpec:
    custom_id: str
    model: str
    system: str
    user: str
    pdf_key: str
    max_output_tokens: int
    json_schema: dict | None = None          # {"name": ..., "schema": {...}}; only "schema" is sent
    thinking: str | None = "disabled"
    cache_version: str = "v1"
    endpoint: str = ANTHROPIC_ENDPOINT
    pdf_path: str | None = field(default=None, compare=False)     # not hashed
    file_id: str | None = field(default=None, compare=False)      # Anthropic Files API id; not hashed
    meta: dict = field(default_factory=dict, compare=False)

    def canonical(self) -> dict:
        return {"endpoint": self.endpoint, "model": self.model, "system": self.system,
                "user": self.user, "pdf": self.pdf_key, "max_tokens": self.max_output_tokens,
                "json_schema": self.json_schema, "thinking": self.thinking,
                "cache_version": self.cache_version}

    def cache_key(self) -> str:
        return request_hash(self.canonical())

    def source(self) -> dict:
        """The document source: the uploaded file when ``file_id`` is set, else inline base64."""
        if self.file_id:
            return {"type": "file", "file_id": self.file_id}
        if not self.pdf_path:
            raise ValueError(f"{self.custom_id}: no pdf_path and no file_id")
        data = base64.standard_b64encode(Path(self.pdf_path).read_bytes()).decode("ascii")
        return {"type": "base64", "media_type": "application/pdf", "data": data}

    def params(self) -> dict:
        """Messages API parameters (reads and base64-encodes the PDF unless it was uploaded)."""
        p: dict = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "system": self.system,
            "messages": [{"role": "user", "content": [
                {"type": "document", "source": self.source()},
                {"type": "text", "text": self.user},
            ]}],
        }
        if self.thinking:
            p["thinking"] = {"type": self.thinking}
        if self.json_schema:
            p["output_config"] = {"format": {"type": "json_schema", "schema": self.json_schema["schema"]}}
        return p


def upload_pdfs(client, files: dict, id_map_path, workers: int = 8, log=print) -> dict:
    """Upload ``{pdf_key: path}`` with the Anthropic Files API, once; ``{pdf_key: file_id}`` is
    kept in ``id_map_path`` so a re-run never re-uploads. Uses ``client.beta.files`` (the SDK
    pinned in the venv predates the stable namespace; the uploaded file is the same)."""
    import json as _json
    import threading
    id_map_path = Path(id_map_path)
    ids = _json.loads(id_map_path.read_text()) if id_map_path.exists() else {}
    todo = [(k, Path(v)) for k, v in files.items() if k not in ids]
    lock = threading.Lock()

    def save():
        id_map_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = id_map_path.with_suffix(".tmp")
        tmp.write_text(_json.dumps(ids, indent=0))
        tmp.replace(id_map_path)

    def up(item):
        k, path = item
        return k, client.beta.files.upload(file=(path.name, path.read_bytes(), "application/pdf")).id

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(up, it) for it in todo]):
            k, fid = f.result()
            with lock:
                ids[k] = fid
                done += 1
                if done % 100 == 0 or done == len(todo):
                    save()
                    log(f"[anthropic files] uploaded {done}/{len(todo)}")
    return ids


def with_file_ids(specs, ids: dict) -> list:
    import dataclasses
    return [dataclasses.replace(s, file_id=ids[s.pdf_key]) if s.pdf_key in ids else s for s in specs]


class ServedModelMismatch(RuntimeError):
    pass


def make_client(api_key: str | None = None, max_retries: int = 6):
    import anthropic
    return anthropic.Anthropic(api_key=api_key, max_retries=max_retries) if api_key \
        else anthropic.Anthropic(max_retries=max_retries)


def _usage(u) -> dict:
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    return {"input_tokens": int(u.input_tokens + cr + cw), "uncached_input_tokens": int(u.input_tokens),
            "cache_read_input_tokens": int(cr), "cache_creation_input_tokens": int(cw),
            "output_tokens": int(u.output_tokens)}


def record_from_message(spec: AnthropicPdfSpec, msg, source: str = "realtime",
                        batch_id: str | None = None) -> dict:
    """Repo cache record of one Messages API response (raises on a served-model mismatch)."""
    if msg.model != spec.model:
        raise ServedModelMismatch(f"{spec.custom_id}: served by {msg.model}, pinned {spec.model}")
    text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    err = f"stop_reason={msg.stop_reason}" if msg.stop_reason == "refusal" else None
    return {"custom_id": spec.custom_id, "request_hash": spec.cache_key(), "endpoint": spec.endpoint,
            "model": spec.model, "served_model": msg.model, "text": text, "stop_reason": msg.stop_reason,
            "usage": _usage(msg.usage), "error": err, "source": source, "batch_id": batch_id,
            "message_id": msg.id}


def call(client, spec: AnthropicPdfSpec) -> dict:
    """One realtime call (the SDK retries 429/5xx/connection errors); the record is not cached."""
    return record_from_message(spec, client.messages.create(**spec.params()))


def run_realtime(client, specs, cache_dir, *, max_workers: int = 4, log=print) -> tuple[int, list]:
    """Call every uncached spec realtime and cache it. Returns ``(n_called, errors)``."""
    todo = [s for s in specs if cache.get(cache_dir, s.cache_key()) is None]
    errors = []

    def work(s):
        rec = call(client, s)
        cache.put(cache_dir, s.cache_key(), rec)
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(work, s): s for s in todo}
        for f in as_completed(futs):
            s = futs[f]
            try:
                f.result()
            except Exception as e:  # noqa: BLE001 - reported, left uncached for a re-run
                errors.append((s.custom_id, repr(e)[:300]))
                log(f"[anthropic] {s.custom_id}: {repr(e)[:200]}")
    return len(todo), errors


def batch_submit(client, specs) -> str:
    """Submit one Message Batch (custom ids must be unique and <= 64 chars). Returns its id."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    reqs = [Request(custom_id=s.custom_id, params=MessageCreateParamsNonStreaming(**s.params())) for s in specs]
    return client.messages.batches.create(requests=reqs).id


def batch_collect(client, batch_id: str, specs, cache_dir, *, poll_s: float = 60.0, log=print) -> dict:
    """Wait for a batch to end, cache every succeeded result; returns counts by result type."""
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        rc = b.request_counts
        log(f"[anthropic batch] {batch_id}: {b.processing_status}, processing {rc.processing}, "
            f"succeeded {rc.succeeded}, errored {rc.errored}")
        time.sleep(poll_s)
    by_id = {s.custom_id: s for s in specs}
    counts: dict = {}
    for res in client.messages.batches.results(batch_id):
        t = res.result.type
        counts[t] = counts.get(t, 0) + 1
        s = by_id.get(res.custom_id)
        if s is None or t != "succeeded":
            continue
        cache.put(cache_dir, s.cache_key(), record_from_message(s, res.result.message, "batch", batch_id))
    return counts
