"""core/baselines/names.py: tolerant criterion-name matching for baseline pointwise panels."""
import json

from core.baselines.names import canonicalize

NAMES = ['Uses labels like \\"feminism\\" as the main subject.',
         "Explicitly mentions marriage or weddings",
         "mentions crime"]


def _panel(*names):
    return json.dumps({"criteria": [{"name": n, "evidence": "", "score": 3} for n in names]})


def test_exact_names_untouched():
    t = _panel(*NAMES)
    assert canonicalize(t, NAMES) == (t, 0)


def test_escape_trailing_colon_and_repeated_name_are_mapped():
    t = _panel('Uses labels like "feminism" as the main subject.',
               "Explicitly mentions marriage or weddings:",
               "mentions crime: mentions crime")
    out, n = canonicalize(t, NAMES)
    assert n == 3
    assert [c["name"] for c in json.loads(out)["criteria"]] == NAMES
    assert [c["score"] for c in json.loads(out)["criteria"]] == [3, 3, 3]


def test_unrelated_name_and_malformed_text_left_alone():
    t = _panel("mentions crimes and prisons")
    assert canonicalize(t, NAMES) == (t, 0)
    assert canonicalize("not json", NAMES) == ("not json", 0)
