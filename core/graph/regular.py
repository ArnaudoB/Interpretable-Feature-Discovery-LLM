"""Nested, exactly d-regular comparison graphs for any item count (odd n included).

:func:`core.graph.matching.build_nested_pairs` builds a ``d``-regular graph as the union of
``d`` perfect matchings, which needs an even number of items. With odd ``n`` no perfect
matching exists, but a ``d``-regular graph does whenever ``d`` is even (``n*d`` must be even).
This module builds one from the same unit, :func:`core.graph.matching.random_perfect_matching`:

* the graph grows in **blocks** of ``block`` (even) degree;
* inside a block, each of the ``block`` matchings is a perfect matching of the ``n - 1`` items
  left after setting one item aside (its "bye"); the ``block`` byes of a block are distinct;
* a closing perfect matching over the ``block`` byes gives each of them its missing edge.

After every block the graph is exactly regular (degree ``block * b`` after ``b`` blocks), has
no self-pair and no repeated unordered pair (one global ``used`` set, as in
``matching.build_nested_pairs``), so a prefix ending on a block boundary is itself a regular
graph: ``degrees=[20, 40, 60]`` gives three nested designs from one build. With even ``n`` the
byes are skipped and each block is ``block`` plain perfect matchings.

The A/B slot of each pair is drawn independently with ``RandomState(seed + 1)``, frozen in
build order, exactly as in ``matching.build_nested_pairs``.

Pure data wrangling -- no LLM calls, no cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from core.graph._unionfind import UnionFind
from core.graph.matching import random_perfect_matching


def _edge(i: int, j: int) -> tuple[int, int]:
    return (i, j) if i < j else (j, i)


def build_regular_pairs(item_ids, degrees, *, seed: int = 42, block: int | None = None) -> pd.DataFrame:
    """Ordered pair list whose prefixes at ``n * d / 2`` are ``d``-regular for each ``d``.

    Args:
        item_ids: ``n`` unique ids, used in the order given as node indices ``0..n-1``.
        degrees: increasing degrees; each must be a multiple of ``block``.
        seed: RNG seed; graph construction uses ``seed``, the A/B slot ``seed + 1``.
        block: degree added per block (even). Defaults to ``min(degrees)``.

    Returns:
        DataFrame in build order: ``pair_index, item_a_id, item_b_id, shown_first, block``.
        ``item_a_id < item_b_id`` by node index; ``shown_first`` is the id put in slot A.
    """
    ids = list(map(str, item_ids))
    n = len(ids)
    if len(set(ids)) != n:
        raise ValueError("item_ids must be unique")
    degrees = sorted(int(d) for d in degrees)
    block = int(block or degrees[0])
    if block % 2:
        raise ValueError("block degree must be even (the closing matching pairs the byes)")
    if any(d % block for d in degrees):
        raise ValueError(f"every degree must be a multiple of block={block}")
    n_blocks = degrees[-1] // block
    odd = n % 2 == 1
    if odd and n_blocks * block > n:
        raise ValueError("odd n needs n >= max degree distinct byes")
    if degrees[-1] >= n:
        raise ValueError("degree must be < n")

    rng = np.random.RandomState(int(seed))
    nodes = list(range(n))
    byes_all = rng.permutation(n)[: n_blocks * block].tolist() if odd else []
    used: set = set()
    rows: list[tuple[int, int, int]] = []          # (i, j, block)
    for b in range(n_blocks):
        byes = byes_all[b * block:(b + 1) * block]
        for m in range(block):
            sub = [v for v in nodes if v != byes[m]] if odd else nodes
            matching = random_perfect_matching(sub, used, rng)
            used.update(matching)
            rows.extend((i, j, b) for i, j in matching)
        if odd:
            closing = random_perfect_matching(sorted(byes), used, rng)
            used.update(closing)
            rows.extend((i, j, b) for i, j in closing)

    rng_ab = np.random.RandomState(int(seed) + 1)
    out = []
    for k, (i, j, b) in enumerate(rows):
        a_id, b_id = ids[i], ids[j]
        first = a_id if rng_ab.randint(2) == 0 else b_id
        out.append((k, a_id, b_id, first, b))
    return pd.DataFrame(out, columns=["pair_index", "item_a_id", "item_b_id", "shown_first", "block"])


def graph_report(pairs: pd.DataFrame, item_ids) -> dict:
    """Invariants of one pair list: degree range, components, Fiedler value, duplicates."""
    ids = list(map(str, item_ids))
    idx = {x: i for i, x in enumerate(ids)}
    n = len(ids)
    a = pairs["item_a_id"].map(idx).to_numpy()
    b = pairs["item_b_id"].map(idx).to_numpy()
    deg = np.bincount(np.concatenate([a, b]), minlength=n)
    uf = UnionFind(n)
    for i, j in zip(a, b):
        uf.union(int(i), int(j))
    lap = np.zeros((n, n))
    np.add.at(lap, (a, b), -1.0)
    np.add.at(lap, (b, a), -1.0)
    lap[np.arange(n), np.arange(n)] = deg
    keys = [_edge(int(i), int(j)) for i, j in zip(a, b)]
    return {
        "n_items": n, "n_pairs": int(len(pairs)),
        "deg_min": int(deg.min()), "deg_max": int(deg.max()),
        "regular": bool(deg.min() == deg.max()),
        "components": int(uf.n_components()),
        "fiedler": float(np.linalg.eigvalsh(lap)[1]),
        "n_duplicate_pairs": int(len(keys) - len(set(keys))),
        "n_self_pairs": int((a == b).sum()),
    }
