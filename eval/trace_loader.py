"""Load conversation traces in whatever format SHL ships them.

SHL's trace format isn't published, so this loader is intentionally
forgiving. It recognizes:

* a directory of ``.json`` files, each containing one trace dict OR a
  list of trace dicts
* a single ``.json`` or ``.jsonl`` file containing many traces

Each trace is normalized into ``Trace``:

  Trace(
      trace_id="...",
      persona="...",
      facts=[...],
      expected=[...],            # names, URLs, or entity_ids of relevant items
      seed_message="...",        # optional opening user message
  )

Unknown fields are preserved on ``Trace.raw`` for debugging.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)


@dataclass
class Trace:
    trace_id: str
    persona: str
    facts: list[str] = field(default_factory=list)
    expected: list[str] = field(default_factory=list)
    seed_message: str = ""
    raw: dict = field(default_factory=dict)


_FIELD_ALIASES = {
    "trace_id": ("trace_id", "id", "name"),
    "persona": ("persona", "role", "description"),
    "facts": ("facts", "context", "details"),
    "expected": (
        "expected",
        "expected_shortlist",
        "labels",
        "labeled_shortlist",
        "ground_truth",
        "relevant",
        "relevant_assessments",
    ),
    "seed_message": ("seed_message", "first_message", "opening", "user_seed"),
}


def _pick(d: dict, key: str, default=None):
    for k in _FIELD_ALIASES[key]:
        if k in d:
            return d[k]
    return default


def _normalize(raw: dict, fallback_id: str) -> Trace | None:
    if not isinstance(raw, dict):
        return None
    expected = _pick(raw, "expected", []) or []
    # Items in 'expected' may be strings or dicts ({name, url, entity_id, ...}).
    flat: list[str] = []
    for item in expected:
        if isinstance(item, str):
            flat.append(item)
        elif isinstance(item, dict):
            # prefer URL > entity_id > name for matching
            for k in ("url", "link", "entity_id", "id", "name"):
                if k in item and item[k]:
                    flat.append(str(item[k]))
                    break
    facts = _pick(raw, "facts", []) or []
    if isinstance(facts, str):
        facts = [facts]
    return Trace(
        trace_id=str(_pick(raw, "trace_id", fallback_id)),
        persona=str(_pick(raw, "persona", "") or ""),
        facts=[str(f) for f in facts],
        expected=flat,
        seed_message=str(_pick(raw, "seed_message", "") or ""),
        raw=raw,
    )


def _iter_json_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}:
            yield p


def load_traces(root: Path | str) -> list[Trace]:
    root = Path(root)
    if not root.exists():
        return []

    traces: list[Trace] = []
    files = list(_iter_json_files(root)) if root.is_dir() else [root]

    for fp in files:
        try:
            text = fp.read_text(encoding="utf-8")
        except OSError as e:
            log.warning("Could not read %s: %s", fp, e)
            continue

        if fp.suffix.lower() == ".jsonl":
            for i, line in enumerate(text.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    log.warning("%s:%d invalid JSONL: %s", fp, i + 1, e)
                    continue
                t = _normalize(obj, f"{fp.stem}#{i}")
                if t:
                    traces.append(t)
            continue

        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            log.warning("%s invalid JSON: %s", fp, e)
            continue

        if isinstance(obj, list):
            for i, sub in enumerate(obj):
                t = _normalize(sub, f"{fp.stem}#{i}")
                if t:
                    traces.append(t)
        elif isinstance(obj, dict):
            # The dict could itself be a single trace, or a {traces: [...]} wrapper.
            if "traces" in obj and isinstance(obj["traces"], list):
                for i, sub in enumerate(obj["traces"]):
                    t = _normalize(sub, f"{fp.stem}#{i}")
                    if t:
                        traces.append(t)
            else:
                t = _normalize(obj, fp.stem)
                if t:
                    traces.append(t)

    log.info("Loaded %d trace(s) from %s", len(traces), root)
    return traces
