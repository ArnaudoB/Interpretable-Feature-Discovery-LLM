"""Inventory of the cached LLM responses behind Table 1, by model and by request kind. No API call.

    python scripts/24_cache_inventory.py

Reads every record of the content-addressed response cache (raw/cache/responses/): the
comparative judge, the taxonomy, rubric elicitations and fusion, every pointwise scorer, and
the bootstrap taxonomies and elicitations. Each record carries the model id the API returned.
The HypotheSAEs and LLooM baselines (steps 18-23) keep their own caches and are not counted.

Writes results/additional/cache_inventory.json (App. ``app:reb-synth-extra``).
"""

from __future__ import annotations

import json
from collections import Counter

from _additional import OUT, ROOT

CACHE = ROOT / "raw" / "cache" / "responses"


def kind(rec: dict) -> str:
    """The request family, from the custom id (``cmp:000123`` -> ``cmp``)."""
    cid = str(rec.get("custom_id") or rec.get("key") or "")
    return cid.split(":", 1)[0] if ":" in cid else "other"


def main() -> int:
    by_model: Counter = Counter()
    by_kind: dict[str, Counter] = {}
    n = 0
    for p in sorted(CACHE.rglob("*.json")):
        rec = json.loads(p.read_text())
        n += 1
        m = str(rec.get("model"))
        by_model[m] += 1
        by_kind.setdefault(m, Counter())[kind(rec)] += 1
    out = {
        "n_records": n,
        "by_model": dict(by_model.most_common()),
        "by_model_and_kind": {m: dict(c.most_common()) for m, c in by_kind.items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cache_inventory.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("n_records", "by_model")}, indent=1))
    print("[24] wrote results/additional/cache_inventory.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
