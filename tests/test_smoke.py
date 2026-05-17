"""Smoke tests — no network, no LLM. They exercise the pieces we own."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.catalog import KEY_TO_CODE, Catalog, load_catalog
from app.retriever import Retriever, _tokenize
from app.schemas import ChatRequest, ChatResponse, Recommendation


REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE = REPO_ROOT / "data" / "catalog.json"


@pytest.fixture(scope="module")
def catalog() -> Catalog:
    if not SAMPLE.exists():
        pytest.skip(f"No catalog at {SAMPLE} — drop one to run retrieval tests.")
    return load_catalog(SAMPLE)


@pytest.fixture(scope="module")
def retriever(catalog: Catalog) -> Retriever:
    return Retriever(catalog, lexical_only=True)


def test_key_to_code_covers_all_labels():
    """Every test-type code we expose must round-trip via KEY_TO_CODE."""
    codes = set(KEY_TO_CODE.values())
    # 8 SHL categories: A B C D E K P S
    assert codes == {"A", "B", "C", "D", "E", "K", "P", "S"}


def test_tokenizer_preserves_technical_tokens():
    toks = _tokenize("Looking for .NET, C++ and C# experts")
    assert ".net" in toks
    assert "c++" in toks
    assert "c#" in toks


def test_schema_rejects_empty_messages():
    with pytest.raises(Exception):
        ChatRequest(messages=[])


def test_schema_truncates_too_many_recs():
    items = [Recommendation(name=f"r{i}", url=f"https://x/{i}", test_type="K") for i in range(15)]
    resp = ChatResponse(reply="x", recommendations=items)
    assert len(resp.recommendations) == 10


def test_catalog_loads(catalog: Catalog):
    assert len(catalog) > 0
    # Every record has the required output fields populated.
    for a in catalog.assessments:
        assert a.name and a.url
        assert a.url.startswith("http")


def test_retriever_finds_obvious_match(retriever: Retriever, catalog: Catalog):
    # Some name in the catalog should be retrievable by the bag-of-words
    # tokens of its own name.
    a = catalog.assessments[0]
    hits = retriever.search(a.name, top_k=5)
    assert hits, "retriever returned nothing for an exact-name query"
    assert a.url in {h.assessment.url for h in hits[:5]}
