"""OpenReview access for ICLR 2020-2022 (API v1, ``https://api.openreview.net``).

Probed 2026-11-11: these venues are served by API v1 only (API v2 returns 404 for their notes).

* Submissions are ``ICLR.cc/<year>/Conference/-/Blind_Submission`` notes (withdrawn and
  desk-rejected papers are notes of ``-/Withdrawn_Submission`` / ``-/Desk_Rejected_Submission``);
  official reviews and the decision are direct replies whose invitation ends in
  ``Official_Review`` / ``Decision``.
* Invitations are expired, so they are listed with ``expired=True`` (``get_invitation`` refuses).
* **Revision history.** ``get_references(referent=<blind note id>, original=True)`` returns the
  merged history of the blind and original notes. A reference that changed the PDF carries
  ``content["pdf"]``; ``get_pdf(<reference id>, is_reference=True)`` downloads that version. The
  submitted PDF is the latest PDF revision dated before the paper's first review
  (:func:`pick_submitted_revision`).
* Logins are rate limited (3 per minute); one client is built per process. Requests are
  sequential, and a rate-limit response is retried after the wait the server names.

Only anonymous reviewer signatures are stored; author names and ids are dropped from the
submission records (they are not used, and the submitted PDFs are anonymous).
"""
from __future__ import annotations

import os
import re
import time

V1 = "https://api.openreview.net"
_WAIT = re.compile(r"try again in (\d+) seconds", re.IGNORECASE)
_DROP_CONTENT = ("authors", "authorids")


def make_client(baseurl: str = V1):
    import openreview
    return openreview.Client(baseurl=baseurl, username=os.environ.get("OPENREVIEW_USERNAME"),
                             password=os.environ.get("OPENREVIEW_PASSWORD"))


def call(fn, *args, tries: int = 10, base: float = 5.0, pause: float = 0.4, **kwargs):
    """``fn(*args, **kwargs)`` with back-off on rate limits, 5xx and connection errors."""
    last = None
    for attempt in range(tries):
        try:
            out = fn(*args, **kwargs)
            time.sleep(pause)                       # stay sequential and gentle
            return out
        except Exception as exc:  # noqa: BLE001
            last = exc
            msg = str(exc)
            m = _WAIT.search(msg)
            retryable = (m is not None or "RateLimit" in msg or "429" in msg
                         or any(t in msg for t in ("500", "502", "503", "504", "timed out",
                                                   "Connection", "Max retries")))
            if attempt == tries - 1 or not retryable:
                raise
            time.sleep((int(m.group(1)) + 2) if m else base * (2 ** min(attempt, 5)))
    raise last  # pragma: no cover


def venue(year: int) -> str:
    return f"ICLR.cc/{year}/Conference"


def discover_invitations(client, year: int) -> dict:
    """Venue-level invitations (expired included) and the review form of ``year``."""
    vid = venue(year)
    invs = call(client.get_invitations, regex=f"{vid}/-/", expired=True, limit=500)
    by = {i.id.split("/-/")[-1]: i for i in invs if i.id.startswith(vid + "/-/")}
    need = ["Blind_Submission", "Official_Review", "Submission"]
    optional = ["Decision", "Withdrawn_Submission", "Desk_Rejected_Submission"]
    missing = [n for n in need if n not in by]
    if missing:
        raise RuntimeError(f"{year}: invitations not found: {missing}")
    need += [n for n in optional if n in by]     # 2021 has per-paper Decision invitations only
    review = by["Official_Review"]
    sub = by["Submission"]
    form = {k: {kk: vv for kk, vv in v.items()} for k, v in review.reply["content"].items()}
    return {"year": year, "venue": vid,
            "invitations": {n: by[n].id for n in need},
            "all_invitations": sorted(by),
            "submission_duedate_ms": sub.duedate, "review_duedate_ms": review.duedate,
            "review_form": form}


def _strip(note_json: dict) -> dict:
    c = dict(note_json.get("content") or {})
    for k in _DROP_CONTENT:
        c.pop(k, None)
    out = {k: note_json.get(k) for k in ("id", "original", "forum", "number", "invitation",
                                         "cdate", "tcdate", "tmdate", "pdate")}
    out["content"] = c
    replies = []
    for r in (note_json.get("details") or {}).get("directReplies") or []:
        inv = r.get("invitation", "")
        if not (inv.endswith("Official_Review") or inv.endswith("Decision")
                or inv.endswith("Meta_Review")):
            continue                             # comments are not needed
        replies.append({k: r.get(k) for k in ("id", "invitation", "signatures", "cdate",
                                              "tcdate", "tmdate", "content")})
    out["replies"] = replies
    return out


def fetch_submissions(client, inv: dict, log=print) -> list[dict]:
    """All blind, withdrawn and desk-rejected submissions of a year, with their reviews."""
    import openreview
    out = []
    for kind in ("Blind_Submission", "Withdrawn_Submission", "Desk_Rejected_Submission"):
        if kind not in inv["invitations"]:
            continue
        notes = call(lambda: list(openreview.tools.iterget_notes(
            client, invitation=inv["invitations"][kind], details="directReplies")))
        log(f"[metadata] {inv['year']} {kind}: {len(notes)} notes")
        for n in notes:
            d = _strip({**n.to_json(), "details": n.details})   # to_json() drops details
            d["kind"] = kind
            out.append(d)
    return out


def reviews_of(sub: dict) -> list[dict]:
    return [r for r in sub["replies"] if r["invitation"].endswith("Official_Review")]


def decision_of(sub: dict) -> str:
    """accept / reject / withdrawn / desk_rejected / unknown."""
    if sub["kind"] == "Withdrawn_Submission":
        return "withdrawn"
    if sub["kind"] == "Desk_Rejected_Submission":
        return "desk_rejected"
    for r in sub["replies"]:
        if r["invitation"].endswith("Decision"):
            d = str((r.get("content") or {}).get("decision", "")).lower()
            if d.startswith("accept"):
                return "accept"
            if d.startswith("reject"):
                return "reject"
    return "unknown"


def first_review_ms(sub: dict) -> int | None:
    ts = [min(x for x in (r.get("tcdate"), r.get("cdate")) if x) for r in reviews_of(sub)]
    return min(ts) if ts else None


def pick_submitted_revision(revisions: list[dict], first_review: int | None) -> dict | None:
    """The latest PDF-bearing revision strictly before the first review (None if none).

    ``revisions``: dicts with ``id``, ``tcdate`` and ``has_pdf``. Ties on ``tcdate`` resolve to
    the later entry in input order.
    """
    if first_review is None:
        return None
    cands = [(r["tcdate"], i, r) for i, r in enumerate(revisions)
             if r.get("has_pdf") and r.get("tcdate") is not None and r["tcdate"] < first_review]
    return max(cands, key=lambda t: (t[0], t[1]))[2] if cands else None


def revisions_of(client, blind_id: str) -> list[dict]:
    refs = call(client.get_references, referent=blind_id, original=True)
    return [{"id": r.id, "tcdate": r.tcdate, "invitation": r.invitation,
             "has_pdf": bool((r.content or {}).get("pdf")),
             "pdf": (r.content or {}).get("pdf")} for r in refs]


def download_revision_pdf(client, ref_id: str) -> bytes:
    return call(client.get_pdf, ref_id, is_reference=True)


def download_current_pdf(client, note_id: str) -> bytes:
    return call(client.get_pdf, note_id)
