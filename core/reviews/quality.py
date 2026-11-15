"""Quality checks on generated reviews (Experiment 4).

* **Regurgitation / contamination.** A generator may have seen a paper's public reviews. For an
  AI review, the statistic is its maximum similarity to a paper's human reviews: the maximum
  cosine of ``text-embedding-3-large`` vectors (:func:`max_cosine`), and the maximum share of
  its word 8-grams found in a human review (:func:`ngram_overlap`). :func:`size_matched_null`
  draws the same maximum over as many human reviews of *other* papers as a reference.
* **Anachronisms.** arXiv identifiers whose ``yymm`` is after the paper deadline's month, and
  four-digit years after the deadline's year (the conference's own "ICLR <year>" excepted).
* **Length.** Two-sample KS test of AI vs human word counts and the median ratio, per year.
* **Post-discussion text** (:func:`post_discussion`): a human review edited after the author
  discussion, recognised by its markers; such reviews are not selected as a paper's human review.
"""
from __future__ import annotations

import re

import numpy as np

_TOK = re.compile(r"[a-z0-9]+")
_ARXIV = re.compile(r"(?<![\d.])(?:arxiv[:\s]*)?(\d{2})(\d{2})\.(\d{4,5})(?:v\d+)?(?![\d])", re.I)
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")

#: Text written after the author discussion. OpenReview v1 keeps only a review's latest version
#: (its first version is not recoverable), and an AI review generated from the submitted paper
#: can never contain such text, so a human review carrying it would be labelled by it.
POST_DISCUSSION = re.compile(
    r"post[- ]?(rebuttal|discussion|response|feedback)"
    r"|after (reading )?(the )?(authors?'?s? )?(rebuttal|response|reply|replies|feedback|revision|discussion)"
    r"|^\W*(update|edit)(s|ed)?\b|\b(update|edit)(s|ed)? (after|following|post)\b"
    r"|thanks? (to )?the authors? for (their|the) (response|rebuttal|reply|replies|clarification)"
    r"|in (the|their) (rebuttal|response)|the authors (have )?(addressed|responded)|rebuttal",
    re.I | re.M)


def post_discussion(text: str) -> bool:
    """Whether a review carries text written after the author discussion."""
    return bool(POST_DISCUSSION.search(text or ""))

#: Clear post-discussion statements the marker rule misses (past tense: a concern "has been
#: addressed", a score "raised", "after reading the rebuttal"), for checking the selected human
#: reviews.
POST_DISCUSSION_RESIDUE = re.compile(
    r"(have|has|had) (now |partially |mostly |largely )?(addressed|clarified|resolved|answered) (my|most of my|some of my|all my|the|these|those) (concern|comment|question|issue|point)"
    r"|(raised|increased|upgraded|lowered|updated|changed|revised) my (score|rating|recommendation|evaluation)"
    r"|(have|has) decided to (raise|increase|lower|keep|maintain)"
    r"|authors'? (response|reply|rebuttal|feedback|clarifications?)[^.\n]{0,80}(address|clarif|resolv|answer|convinc)"
    r"|after (reading|considering|checking|going through) (the|their|all the) (rebuttal|response|reply|replies|other reviews?|authors|discussion|revision|comments)"
    r"|i have read (the|their|all the) (rebuttal|response|reply|replies|authors|other reviews?|comments)",
    re.I)


def post_discussion_residue(text: str) -> bool:
    return bool(POST_DISCUSSION_RESIDUE.search(text or ""))


def tokens(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def ngram_set(text: str, n: int = 8) -> set:
    t = tokens(text)
    return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}


def ngram_overlap(a: set, b: set) -> float:
    """Share of ``a``'s n-grams that occur in ``b`` (0 when ``a`` is empty)."""
    return len(a & b) / len(a) if a else 0.0


def max_overlap(a: set, others: list[set]) -> float:
    return max((ngram_overlap(a, b) for b in others), default=0.0)


def max_cosine(v: np.ndarray, others: np.ndarray) -> float:
    if len(others) == 0:
        return float("nan")
    v = v / np.linalg.norm(v)
    o = others / np.linalg.norm(others, axis=1, keepdims=True)
    return float(np.max(o @ v))


def size_matched_null(k_per_item: list[int], pool_ids_per_item: list[np.ndarray],
                      stat_fn, rng: np.random.Generator, draws: int = 20) -> np.ndarray:
    """Null maxima: for item i, ``draws`` times, the max of ``stat_fn(i, j)`` over ``k_i`` pool
    members drawn without replacement from ``pool_ids_per_item[i]``. Returns a flat array."""
    out = []
    for i, (k, pool) in enumerate(zip(k_per_item, pool_ids_per_item)):
        k = min(int(k), len(pool))
        for _ in range(draws):
            js = rng.choice(pool, size=k, replace=False)
            out.append(max(stat_fn(i, int(j)) for j in js))
    return np.asarray(out, dtype=float)


def anachronisms(text: str, deadline_iso: str, conf_year: int) -> dict:
    """arXiv ids after the deadline's month and years after the deadline's year."""
    dy, dm = int(deadline_iso[:4]), int(deadline_iso[5:7])
    late_arxiv = []
    for m in _ARXIV.finditer(text):
        yy, mm = int(m.group(1)), int(m.group(2))
        if 1 <= mm <= 12 and 7 <= yy <= 30 and (2000 + yy, mm) > (dy, dm):
            late_arxiv.append(m.group(0))
    stripped = re.sub(rf"ICLR\s*['’]?\s*{conf_year}", " ", text, flags=re.I)
    late_years = [m.group(1) for m in _YEAR.finditer(stripped) if int(m.group(1)) > dy]
    return {"late_arxiv": late_arxiv, "late_years": late_years,
            "any": bool(late_arxiv or late_years)}


def length_comparison(ai_words, human_words) -> dict:
    from scipy.stats import ks_2samp
    ai, hu = np.asarray(ai_words, float), np.asarray(human_words, float)
    ks = ks_2samp(ai, hu)
    return {"n_ai": int(len(ai)), "n_human": int(len(hu)), "median_ai": float(np.median(ai)),
            "median_human": float(np.median(hu)), "median_ratio": float(np.median(ai) / np.median(hu)),
            "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}
