"""One renderer for human and AI reviews, so format cannot give the label away.

A review is a dict ``{field: text}`` over its year's form fields. :func:`render` writes each
non-empty *text* field as ``Field name:\\n<text>`` in the year's field order; numeric and enum
fields (rating, confidence, ...) never enter the text, they are stored as columns by the caller.

:func:`clean_text` applies the same normalization to every field body:

1. HTML tags dropped and entities unescaped;
2. markdown removed: headings and '#' rules (``#``, ``###Summary##``), bold/italic markers (also
   with inner spaces), inline code, code fences, block quotes, horizontal rules, link/image
   syntax (the link text is kept, the URL in parentheses), LaTeX-style quotes (````...''``);
3. every bullet style (``-``, ``*``, ``+``, ``•``, ``◦``, ...) at any indentation becomes ``- ``
   at the start of the line; numbered items keep their number, without indentation;
4. typographic quotes become ``"``/``'``; the en dash and the minus sign become ``-``, the em
   dash ``--`` (the TeX convention); the ellipsis ``...``; non-breaking and other Unicode spaces
   a plain space;
5. identity markers removed: ``AnonReviewer3``, ``Reviewer_Rdb1`` / ``Reviewer Rdb1``, the number
   of "Official Blind Review #3", ``R2``-style sign-offs and a closing signature line (e.g.
   "Best regards, Reviewer 2");
6. whitespace collapsed: runs of spaces and tabs become one space, trailing spaces go, three or
   more newlines become two.

:func:`word_count` (whitespace-delimited tokens) is the one length definition used everywhere:
the >= 100-word eligibility rule, the generation length target and the #words arm.
"""
from __future__ import annotations

import html
import re
import unicodedata

FIELD_LABELS = {
    "title": "Title",
    "review": "Review",
    "summary_of_the_paper": "Summary of the paper",
    "main_review": "Main review",
    "summary_of_the_review": "Summary of the review",
    "details_of_ethics_concerns": "Details of ethics concerns",
}

_TAG = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>")
_FENCE = re.compile(r"^\s*(```|~~~).*$", re.MULTILINE)
#: A heading or a decorative rule made of '#': "## Summary", "###Summary##", "#########".
#: A '#' followed by a digit ("#1 issue") is text, not a heading.
_HEADING = re.compile(r"^[ \t]*#+(?!\d)[ \t]*(.*?)[ \t]*#*[ \t]*$", re.MULTILINE)
_SETEXT = re.compile(r"^[ \t]*(=+|-{3,})[ \t]*$", re.MULTILINE)
_HRULE = re.compile(r"^[ \t]*([*_-])([ \t]*\1){2,}[ \t]*$", re.MULTILINE)
_QUOTE = re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
_BOLD_LOOSE = re.compile(r"\*\*[ \t]*([^*\n]+?)[ \t]*\*\*")          # "** Post-rebuttal **"
_STRAY = re.compile(r"\*{2,}|_{2,}(?=\s|$)")                             # leftover markers
_STAR_ITEM = re.compile(r"^[ \t]*\*(?=[A-Za-z(])(?![^\n]*\*)", re.MULTILINE)   # "*item" with no closing star
_TEX_QUOTES = re.compile(r"``|''")
_ITAL_STAR = re.compile(r"(?<![\w*\\])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")
_ITAL_UND = re.compile(r"(?<![\w\\])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?!\w)")
_CODE = re.compile(r"`([^`\n]+)`")
_BULLET = re.compile(r"^[ \t]*[-*+•◦▪‣●○■□➢►–—][ \t]+", re.MULTILINE)
_NUMBERED = re.compile(r"^[ \t]+(\(?\d{1,3}[.)]\s)", re.MULTILINE)

_ID_INLINE = re.compile(
    r"\bAnon[_ ]?Reviewer[_ ]?\d+\b|\bReviewer[_ ][A-Za-z0-9]{4}\b(?=[^A-Za-z0-9]|$)",
    re.IGNORECASE)
#: "Official Blind Review #3" (the 2020 form's forced title, often kept in 2021): the number is
#: the reviewer's; the words stay.
_ID_REVIEW_NO = re.compile(r"\b(Official\s+(?:Blind\s+)?Review)\s*#\s*\d+\b", re.IGNORECASE)
_SIGNOFF = re.compile(
    r"^\s*(?:-{1,3}\s*)?(?:best(?: regards| wishes)?|regards|kind regards|sincerely|cheers|"
    r"thanks?(?: you)?|thank you|the reviewer|reviewer\s*#?\s*\w{0,4}|r\s?\d)\s*[,.!]?\s*"
    r"(?:reviewer\s*#?\s*\w{0,4}|r\s?\d)?\s*$",
    re.IGNORECASE)

_CHARMAP = {
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"',
    "»": '"', "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "–": "-", "−": "-", "‐": "-", "‑": "-", "‒": "-",
    "—": "--", "―": "--", "…": "...",
}
_SPACES = re.compile(r"[   -   　]")
_ZEROWIDTH = re.compile(r"[​‌‍⁠﻿]")


def field_label(field: str) -> str:
    return FIELD_LABELS.get(field, field.replace("_", " ").strip().capitalize())


def _strip_markdown(s: str) -> str:
    s = _FENCE.sub("", s)
    s = _HEADING.sub(lambda m: m.group(1) or "", s)
    s = _HRULE.sub("", s)
    s = _SETEXT.sub("", s)
    s = _QUOTE.sub("", s)
    s = _IMAGE.sub(r"\1", s)
    s = _LINK.sub(r"\1 (\2)", s)
    for _ in range(2):                      # nested emphasis (***x***)
        s = _BOLD.sub(r"\2", s)
        s = _ITAL_STAR.sub(r"\1", s)
        s = _ITAL_UND.sub(r"\1", s)
    s = _BOLD_LOOSE.sub(r"\1", s)
    s = _STAR_ITEM.sub("- ", s)
    s = _STRAY.sub("", s)
    s = _CODE.sub(r"\1", s)
    s = _TEX_QUOTES.sub('"', s)
    s = s.replace("`", "'")              # a lone backtick left after inline code is a TeX opening quote
    return s


def _strip_identity(s: str) -> tuple[str, int]:
    n = 0
    s, k = _ID_INLINE.subn("", s)
    n += k
    s, k = _ID_REVIEW_NO.subn(r"\1", s)
    n += k
    lines = s.rstrip().split("\n")
    while lines and _SIGNOFF.match(lines[-1]) and len(lines[-1].split()) <= 5:
        lines.pop()
        n += 1
    return "\n".join(lines), n


def clean_text(s: str | None, *, return_markers: bool = False):
    """Normalize one field body (see the module docstring)."""
    s = "" if s is None else str(s)
    s = unicodedata.normalize("NFC", s).replace("\r\n", "\n").replace("\r", "\n")
    s = _ZEROWIDTH.sub("", _SPACES.sub(" ", s))
    s = _TAG.sub(" ", s)
    s = html.unescape(s)
    s = _strip_markdown(s)
    s = _BULLET.sub("- ", s)                 # before the dash map: "— item" is a bullet too
    s = _NUMBERED.sub(r"\1", s)
    s = s.translate(str.maketrans({k: v for k, v in _CHARMAP.items() if len(v) == 1}))
    for k, v in _CHARMAP.items():
        if len(v) > 1:
            s = s.replace(k, v)
    s, n_id = _strip_identity(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return (s, n_id) if return_markers else s


def word_count(text: str) -> int:
    return len(text.split())


def body_word_count(fields: dict, order) -> int:
    """Words over the cleaned text fields (field labels excluded)."""
    return sum(word_count(clean_text(fields.get(f))) for f in order)


def render(fields: dict, order) -> str:
    """``Field name:\\n<text>`` blocks, in the year's order; empty fields are skipped."""
    blocks = []
    for f in order:
        body = clean_text(fields.get(f))
        if body:
            blocks.append(f"{field_label(f)}:\n{body}")
    return "\n\n".join(blocks)


def markdown_leftovers(text: str) -> dict:
    """Counts of format markers that should not survive :func:`render` (format audit)."""
    return {
        "bold_or_italic": len(re.findall(r"\*\*|__|(?<!\w)\*\w", text)),
        "heading": len(re.findall(r"^#{1,6}\s", text, re.MULTILINE)),
        "html": len(_TAG.findall(text)),
        "backtick": text.count("`"),
        "unicode_quote_dash": sum(text.count(c) for c in _CHARMAP),
        "non_dash_bullet": len(re.findall(r"^[*+•◦▪‣●○■□➢►]\s", text, re.MULTILINE)),
    }
