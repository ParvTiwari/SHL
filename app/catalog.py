"""Catalog loading + normalization.

The scraped JSON uses verbose category names in the ``keys`` field
("Knowledge & Skills", "Personality & Behavior", ...). The evaluator expects
single-letter SHL test-type codes. The mapping below is the canonical one
from the SHL catalog footer legend.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)


KEY_TO_CODE: dict[str, str] = {
    "ability & aptitude": "A",
    "biodata & situational judgement": "B",
    "biodata & situational judgment": "B",
    "competencies": "C",
    "development & 360": "D",
    "assessment exercises": "E",
    "knowledge & skills": "K",
    "personality & behavior": "P",
    "personality & behaviour": "P",
    "simulations": "S",
}

CODE_TO_LABEL: dict[str, str] = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def _keys_to_codes(keys: Iterable[str]) -> list[str]:
    """Translate the catalog 'keys' list to single-letter codes, dedup, stable order."""
    out: list[str] = []
    seen: set[str] = set()
    for k in keys or []:
        code = KEY_TO_CODE.get(k.strip().lower())
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


@dataclass(frozen=True)
class Assessment:
    """Canonical in-memory record for a single SHL assessment."""

    catalog_id: str
    name: str
    url: str
    description: str
    test_type_codes: list[str]
    test_type_labels: list[str]
    job_levels: list[str]
    languages: list[str]
    duration: str
    remote: bool
    adaptive: bool

    @property
    def primary_test_type(self) -> str:
        """Single-letter code the evaluator expects in the response.

        When an item is tagged with multiple categories, we return the first
        in catalog order. Callers that need all codes use ``test_type_codes``.
        """
        return self.test_type_codes[0] if self.test_type_codes else ""

    def to_recommendation(self) -> dict:
        return {
            "name": self.name,
            "url": self.url,
            "test_type": self.primary_test_type,
        }

    def search_text(self) -> str:
        """Free-text bag used by BM25 and the dense embedder."""
        parts: list[str] = [self.name, self.description]
        parts.extend(self.test_type_labels)
        if self.job_levels:
            parts.append("Job levels: " + ", ".join(self.job_levels))
        if self.languages:
            parts.append("Languages: " + ", ".join(self.languages))
        if self.duration:
            parts.append(f"Duration: {self.duration}")
        if self.remote:
            parts.append("Remote testing supported")
        if self.adaptive:
            parts.append("Adaptive / IRT")
        return "\n".join(p for p in parts if p)


@dataclass
class Catalog:
    """In-memory catalog. Cheap O(N) loops are fine — N < 1000."""

    assessments: list[Assessment]
    by_url: dict[str, Assessment] = field(default_factory=dict)
    by_id: dict[str, Assessment] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_url = {a.url: a for a in self.assessments}
        self.by_id = {a.catalog_id: a for a in self.assessments}

    def __len__(self) -> int:
        return len(self.assessments)

    def lookup(self, url_or_id: str) -> Assessment | None:
        return self.by_url.get(url_or_id) or self.by_id.get(url_or_id)


def _coerce_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).strip().lower() in {"y", "yes", "true", "1"}


def load_catalog(path: Path | str) -> Catalog:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Catalog file not found at {path}. Run scripts/scrape_catalog.py "
            f"or drop a JSON array of assessments at this path."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Catalog JSON must be a list of records.")

    assessments: list[Assessment] = []
    seen_urls: set[str] = set()
    skipped = 0

    for rec in raw:
        url = (rec.get("link") or rec.get("url") or "").strip()
        name = (rec.get("name") or "").strip()
        if not url or not name:
            skipped += 1
            continue
        if url in seen_urls:
            # Catalogs occasionally dupe entries across pages.
            skipped += 1
            continue
        seen_urls.add(url)

        codes = _keys_to_codes(rec.get("keys") or [])
        labels = [CODE_TO_LABEL[c] for c in codes]

        assessments.append(
            Assessment(
                catalog_id=str(rec.get("entity_id") or url),
                name=name,
                url=url,
                description=(rec.get("description") or "").strip(),
                test_type_codes=codes,
                test_type_labels=labels,
                job_levels=list(rec.get("job_levels") or []),
                languages=list(rec.get("languages") or []),
                duration=(rec.get("duration") or "").strip(),
                remote=_coerce_bool(rec.get("remote")),
                adaptive=_coerce_bool(rec.get("adaptive")),
            )
        )

    if skipped:
        log.info("load_catalog: skipped %d records (missing url/name or duplicates)", skipped)

    if not assessments:
        raise ValueError(f"No usable assessments parsed from {path}.")

    log.info("Loaded %d assessments from %s", len(assessments), path)
    return Catalog(assessments=assessments)
