"""Step 0: download the MAST traces and the SWE-bench outcomes at pinned revisions.

    python scripts/00_fetch.py            # idempotent: files already present and verified are kept

Downloads every file listed in ``raw/mast/MANIFEST.json`` (263 files, about 53 MB) from its
pinned URL and checks its SHA-256; a mismatch is an error. The files are not redistributed with
this repository, and nothing else in the experiment downloads anything:

* the MAST repository (``multi-agent-systems-failure-taxonomy/MAST``, ``sources.mast_github``
  in config.yaml): the top-level execution traces of the two systems we use,
  ``traces/AG2/*.json`` (38) and ``traces/HyperAgent/*.json`` (223), and the definitions of the
  14 final failure modes (``taxonomy_definitions_examples/definitions.txt``);
* the SWE-bench experiments repository (``sources.swebench``): ``results/results.json`` of the
  HyperAgent SWE-bench Lite submission, which gives each HyperAgent task's outcome.

Every URL embeds the commit pinned in config.yaml, which is checked too.

Writes raw/mast/{github,swebench}/...
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import time
import urllib.error
import urllib.request

import _mast_paths as P

UA = {"User-Agent": "mast-traces-repro"}


def _get(url: str, tries: int = 5, timeout: int = 300) -> bytes:
    err: Exception | None = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed to fetch {url}: {err}")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(entry: dict) -> bool:
    """Download one manifest entry unless an identical file is present; True if downloaded."""
    path = P.MAST / entry["path"]
    if path.exists() and _sha256(path.read_bytes()) == entry["sha256"]:
        return False
    data = _get(entry["url"])
    if _sha256(data) != entry["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {entry['url']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def main() -> int:
    man = json.loads((P.MAST / "MANIFEST.json").read_text())
    pins = P.cfg()["sources"]
    for key, src in man["sources"].items():
        if src["revision"] != pins[key]["commit"] or src["repo"] != pins[key]["repo"]:
            raise SystemExit(f"[fetch] MANIFEST.json and config.yaml disagree on {key}")
    commits = tuple(f"/{s['commit']}/" for s in pins.values())
    bad = [e["url"] for e in man["files"] if not any(c in e["url"] for c in commits)]
    if bad:
        raise SystemExit(f"[fetch] URLs not at a pinned commit: {bad[:3]}")
    with cf.ThreadPoolExecutor(8) as ex:
        got = list(ex.map(fetch, man["files"]))
    n_bytes = sum(e["bytes"] for e in man["files"])
    print(f"[fetch] {len(got)} files ({n_bytes / 1e6:.1f} MB) verified; {sum(got)} downloaded now")
    for key, src in man["sources"].items():
        print(f"  {key}: {src['repo']} @ {src['revision'][:12]} | license: {src['license']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
