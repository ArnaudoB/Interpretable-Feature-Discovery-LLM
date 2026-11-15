"""Stage mechanics for an experiment's LLM steps, with a spend guard and a response audit.

Generic version of ``experiments/02_changemyview/scripts/_judge.py`` (whose functions are
re-implemented here unchanged in behaviour: ``guard``, ``replay``, ``smoke``), plus what a
fresh paid run needs and the replay-only CMV port did not:

* :func:`run_chunked` -- submit the uncached specs to the OpenAI Batch API in chunks, one batch
  at a time; after each chunk resolves, compare the realized list-price spend with the
  pro-rata estimate and stop when it exceeds ``max_ratio`` times the estimate. Resumable: a
  chunk that was submitted but not collected is polled and collected first.
* :func:`audit` -- a cached record can be useless although present: ``collect_into_cache``
  files every batch line, including an empty body or a response cut at the token cap. The
  audit lists missing, errored, empty and unparseable records.
* :func:`retry_specs` -- the audited specs with a bumped ``cache_version``, so a retry is a new
  request with its own cache key and the original record is kept; :func:`first_good` resolves
  each spec to its first usable version.

Costs are reported on the two bases of :mod:`core.baselines.ledger`: ``real`` (list prices,
Batch at half price; what the spend guard uses) and ``paper`` (``core.judging.pricing``).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Callable

from core.baselines.ledger import paper_usd, real_usd
from core.judging import cache
from core.judging.batch import (build_jsonl_chunked, collect_into_cache, poll_until_done,
                                realtime_call, submit_batches)
from core.judging.requests import RESPONSES_ENDPOINT

PAID = ("smoke", "submit", "run", "retry", "embed")


def add_stage_args(ap, stages):
    ap.add_argument("stage", choices=stages)
    ap.add_argument("--yes", action="store_true",
                    help="required by every stage that can issue paid API calls")
    ap.add_argument("--allow-missing", action="store_true",
                    help="assemble from whatever is cached instead of raising on misses")
    return ap


def guard(stage: str, yes: bool) -> None:
    if stage in PAID and not yes:
        raise SystemExit(f"`{stage}` can issue paid API calls -- pass --yes to confirm.")


def client():
    from core.openai_client import get_client
    try:
        return get_client()
    except KeyError:
        raise SystemExit("OPENAI_API_KEY is not set (nor in .env); this stage needs the API.") from None


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
def record_usd(rec: dict) -> tuple[float, float]:
    """(real, paper) USD of one cache record; batch records at half price on the real basis."""
    u = rec.get("usage") or {}
    i, o = int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0)
    return (real_usd(rec.get("model", ""), i, o, batch=rec.get("source") == "batch"),
            paper_usd(rec.get("model", ""), i, o))


def usable(rec: dict | None, parse: Callable[[str], object] | None = None) -> bool:
    if rec is None or rec.get("error") or not (rec.get("text") or "").strip():
        return False
    if parse is not None:
        try:
            parse(rec["text"])
        except Exception:  # noqa: BLE001
            return False
    return True


def retry_specs(specs, version: str):
    return [dataclasses.replace(s, cache_version=version) for s in specs]


def first_good(spec, cache_dir, versions, parse=None) -> dict | None:
    """The first usable record among ``spec`` re-keyed at each of ``versions`` (in order)."""
    for v in versions:
        s = spec if v == spec.cache_version else dataclasses.replace(spec, cache_version=v)
        rec = cache.get(cache_dir, s.cache_key())
        if usable(rec, parse):
            return rec
    return None


def audit(specs, cache_dir, parse=None, versions=("v1",)) -> dict:
    """Classify every spec: ok / missing / error / empty / unparseable (after retries)."""
    out = {"ok": [], "missing": [], "error": [], "empty": [], "unparseable": []}
    for s in specs:
        if first_good(s, cache_dir, versions, parse) is not None:
            out["ok"].append(s.custom_id)
            continue
        rec = cache.get(cache_dir, s.cache_key())
        if rec is None:
            out["missing"].append(s.custom_id)
        elif rec.get("error"):
            out["error"].append(s.custom_id)
        elif not (rec.get("text") or "").strip():
            out["empty"].append(s.custom_id)
        else:
            out["unparseable"].append(s.custom_id)
    return out


def replay(specs, cache_dir, *, parse=None, versions=("v1",), allow_missing=False,
           label="") -> dict:
    """``{custom_id: record}`` (first usable version); raises on a miss unless allowed."""
    got, miss = {}, []
    for s in specs:
        rec = first_good(s, cache_dir, versions, parse)
        if rec is None:
            miss.append(s.custom_id)
        else:
            got[s.custom_id] = rec
    print(f"[replay{(' ' + label) if label else ''}] {len(specs)} specs: {len(got)} usable, "
          f"{len(miss)} missing/unusable")
    if miss and not allow_missing:
        raise SystemExit(f"{len(miss)} spec(s) have no usable cached record: {miss[:5]}"
                         f"{' ...' if len(miss) > 5 else ''}")
    return got


def smoke(specs, cache_dir, cl=None, workers: int = 1) -> list[dict | None]:
    """Records for ``specs``: cached ones reused, the rest called realtime and cached.

    With ``workers > 1`` the uncached calls run in a thread pool. A call that raises (after
    ``with_backoff``'s retries) is reported and left uncached, so a re-run retries it; its slot
    in the returned list is ``None``.
    """
    import concurrent.futures as cf
    out: list[dict | None] = [cache.get(cache_dir, s.cache_key()) for s in specs]
    todo = [i for i, r in enumerate(out) if r is None or r.get("error")]
    if not todo:
        return out
    cl = cl or client()

    def work(i):
        rec = realtime_call(cl, specs[i])
        cache.put(cache_dir, specs[i].cache_key(), rec)
        return rec

    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(work, i): i for i in todo}
        for f in cf.as_completed(futs):
            i = futs[f]
            try:
                out[i] = f.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[smoke] {specs[i].custom_id} failed: {str(exc)[:200]}", flush=True)
                out[i] = None
    return out


# --------------------------------------------------------------------------- #
# Chunked batch run with a spend guard
# --------------------------------------------------------------------------- #
def _spent(specs, cache_dir) -> tuple[float, float, int]:
    real = paper = 0.0
    n = 0
    seen = set()
    for s in specs:
        k = s.cache_key()
        if k in seen:
            continue
        seen.add(k)
        rec = cache.get(cache_dir, k)
        if rec is not None:
            r, p = record_usd(rec)
            real += r
            paper += p
            n += 1
    return real, paper, n


def run_chunked(specs, cache_dir, batch_dir: Path, *, chunk_size: int, est_real_per_spec: float,
                max_ratio: float = 1.5, endpoint: str = RESPONSES_ENDPOINT,
                ledger_path: Path | None = None) -> dict:
    """Submit uncached specs chunk by chunk; stop when spend > ``max_ratio`` x estimate.

    The estimate is pro-rata: ``est_real_per_spec`` times the number of distinct requests
    answered so far. Each chunk is one batch under ``batch_dir/chunkNN/``.
    """
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    by_cid = {s.custom_id: s for s in specs}
    cl = client()
    ledger = []
    i = 0
    prev_done = -1
    while True:
        cdir = batch_dir / f"chunk{i:02d}"
        meta_p = cdir / "meta.json"
        submitted_now = False
        if meta_p.exists() and not (cdir / "collect_summary.json").exists():
            meta = json.loads(meta_p.read_text())
            for bid in meta.get("batch_ids", []):
                print(f"[run] chunk {i:02d}: resuming batch {bid}", flush=True)
                b = poll_until_done(cl, bid, interval_s=60)
                collect_into_cache(cl, b, by_cid, cache_dir, cdir)
        elif not meta_p.exists():
            _, todo = cache.partition_cached(cache_dir, specs)
            uniq = list({s.cache_key(): s for s in todo}.values())
            if not uniq:
                print("[run] every spec is cached", flush=True)
                break
            chunk = uniq[:chunk_size]
            paths = build_jsonl_chunked(chunk, cdir)
            meta = submit_batches(cl, paths, endpoint, meta_p)
            submitted_now = True
            print(f"[run] chunk {i:02d}: submitted {len(chunk)} requests "
                  f"({len(uniq) - len(chunk)} left after it) as {meta['batch_ids']}", flush=True)
            for bid in meta["batch_ids"]:
                b = poll_until_done(cl, bid, interval_s=60)
                collect_into_cache(cl, b, by_cid, cache_dir, cdir)
        real, paper, n_done = _spent(specs, cache_dir)
        est = est_real_per_spec * n_done
        entry = {"chunk": i, "answered": n_done, "usd_real": real, "usd_paper": paper,
                 "usd_estimate_prorata": est, "ratio": real / est if est else None}
        ledger.append(entry)
        print(f"[run] after chunk {i:02d}: {n_done} answered, ${real:.2f} real "
              f"(${paper:.2f} paper) vs ${est:.2f} estimated pro rata", flush=True)
        if ledger_path is not None:
            Path(ledger_path).write_text(json.dumps(ledger, indent=2))
        if est and real > max_ratio * est:
            print(f"[run] STOP: spend exceeds {max_ratio:g} x the estimate", flush=True)
            entry["stopped"] = True
            if ledger_path is not None:
                Path(ledger_path).write_text(json.dumps(ledger, indent=2))
            break
        if submitted_now and n_done == prev_done:
            print("[run] STOP: the last chunk answered nothing new (inspect its batch_errors.jsonl)",
                  flush=True)
            break
        prev_done = n_done
        i += 1
    return {"chunks": ledger}
