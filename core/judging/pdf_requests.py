"""A request spec whose user turn carries a PDF (OpenAI Responses API ``input_file``).

:class:`PdfRequestSpec` has the duck interface of :class:`core.judging.requests.RequestSpec`
(``custom_id``, ``model``, ``endpoint``, ``cache_version``, ``body()``, ``cache_key()``), so it
runs unchanged through ``core.judging.batch.realtime_call`` / ``build_jsonl_chunked`` /
``collect_into_cache`` and ``core.judging.stages`` (smoke, run_chunked, audit, retry, replay).
``RequestSpec`` itself is not touched.

The PDF travels by Files API id (``purpose="user_data"``), which keeps a batch JSONL line a
few KB instead of megabytes of base64. The id is **not** part of the cache key: an upload id
changes on every upload, so the key hashes ``pdf_key`` (the content identity of the file, see
``core.reviews.pdf.pdf_key``) instead. The id map ``{pdf_key: file_id}`` is kept on disk so a
re-run never re-uploads.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from core.judging.cache import request_hash
from core.judging.requests import RESPONSES_ENDPOINT
from core.judging.retry import with_backoff


@dataclass(frozen=True)
class PdfRequestSpec:
    custom_id: str
    model: str
    system: str
    user: str
    pdf_key: str
    max_output_tokens: int
    json_schema: dict | None = None
    reasoning_effort: str | None = None
    cache_version: str = "v1"
    endpoint: str = RESPONSES_ENDPOINT
    file_id: str | None = field(default=None, compare=False)      # not hashed
    filename: str = field(default="paper.pdf", compare=False)
    meta: dict = field(default_factory=dict, compare=False)

    def canonical(self) -> dict:
        return {"endpoint": self.endpoint, "model": self.model, "system": self.system,
                "user": self.user, "pdf": self.pdf_key,
                "max_output_tokens": self.max_output_tokens, "json_schema": self.json_schema,
                "reasoning_effort": self.reasoning_effort, "cache_version": self.cache_version}

    def cache_key(self) -> str:
        return request_hash(self.canonical())

    def body(self) -> dict:
        if not self.file_id:
            raise ValueError(f"{self.custom_id}: no file_id (upload the PDFs first)")
        body: dict = {
            "model": self.model,
            "input": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": [
                    {"type": "input_file", "file_id": self.file_id},
                    {"type": "input_text", "text": self.user},
                ]},
            ],
            "max_output_tokens": self.max_output_tokens,
        }
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.json_schema:
            body["text"] = {"format": {"type": "json_schema", **self.json_schema, "strict": True}}
        return body


def load_id_map(path: str | Path) -> dict:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def upload_pdfs(client, files: dict, id_map_path: str | Path, log=print) -> dict:
    """Upload every ``{pdf_key: local_path}`` not yet in the id map; return the full map.

    The map is rewritten after each upload, so an interrupted run resumes without
    re-uploading.
    """
    id_map = load_id_map(id_map_path)
    todo = [(k, Path(p)) for k, p in files.items() if k not in id_map]
    for i, (k, p) in enumerate(todo, 1):
        with p.open("rb") as fh:
            up = with_backoff(client.files.create, file=(p.name, fh, "application/pdf"),
                              purpose="user_data")
        id_map[k] = up.id
        Path(id_map_path).write_text(json.dumps(id_map, indent=1, sort_keys=True))
        if i % 50 == 0 or i == len(todo):
            log(f"[upload] {i}/{len(todo)} PDFs uploaded")
    return id_map


def with_file_ids(specs, id_map: dict) -> list:
    """The specs with ``file_id`` filled from the map (cache keys unchanged)."""
    missing = [s.custom_id for s in specs if s.pdf_key not in id_map]
    if missing:
        raise SystemExit(f"{len(missing)} spec(s) have no uploaded PDF: {missing[:5]}")
    return [dataclasses.replace(s, file_id=id_map[s.pdf_key]) for s in specs]
