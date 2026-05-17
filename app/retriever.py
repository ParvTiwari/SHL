"""Hybrid retrieval over the SHL catalog.

We deliberately avoid heavyweight embedding models. Two reasons:

1. Free-tier hosts (Render free) have ~512 MB RAM. Loading sentence-transformers
   pulls in torch (~600 MB) and blows the budget.
2. The catalog is small (<1k docs) and dominated by short technical names
   (".NET MVC (New)", "Java 8 (New)", "OPQ32r"). Lexical signal is strong;
   pure dense models often UNDER-perform on this kind of corpus.

So we run two complementary lexical channels and fuse them with Reciprocal
Rank Fusion (RRF), which sidesteps the score-normalization headache:

  * BM25 over whitespace-tokenized text — strong for keyword matches.
  * TF-IDF with char-ngrams (3-5) over the same text — handles technical
    tokens like "C++", ".NET", "MVVM", and partial spellings.

For a heavier semantic layer, an env switch could plug in a small embedder
later; the public API of ``Retriever.search`` is intentionally stable.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from .catalog import Assessment, Catalog

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9\+\#\.]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that preserves +, #, . inside tokens.

    This matters: "C++", "C#" and ".NET" would be destroyed by a vanilla
    \\w+ tokenizer.
    """
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


@dataclass
class SearchHit:
    assessment: Assessment
    score: float
    rank: int


class Retriever:
    """In-memory hybrid retriever. Build once at startup, query per request."""

    def __init__(self, catalog: Catalog, lexical_only: bool = False):
        self.catalog = catalog
        self.lexical_only = lexical_only
        self._docs: list[str] = [a.search_text() for a in catalog.assessments]
        self._tokenized: list[list[str]] = [_tokenize(d) for d in self._docs]

        log.info("Building BM25 index over %d docs", len(self._docs))
        self._bm25 = BM25Okapi(self._tokenized)

        log.info("Building TF-IDF (char_wb 3-5) index")
        self._tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
        )
        self._tfidf_mat = self._tfidf.fit_transform(self._docs)

    @staticmethod
    def _rrf_merge(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
        """Reciprocal Rank Fusion. ``rankings`` is a list of per-channel
        argsort results (descending by score). Returns (doc_idx, score) sorted desc."""
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, doc_idx in enumerate(ranking):
                scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def _bm25_rank(self, query: str, top_n: int) -> list[int]:
        toks = _tokenize(query)
        if not toks:
            return []
        scores = self._bm25.get_scores(toks)
        # argpartition is cheaper than full argsort for large N
        n = min(top_n, len(scores))
        top = np.argpartition(-scores, n - 1)[:n]
        return [int(i) for i in top[np.argsort(-scores[top])]]

    def _tfidf_rank(self, query: str, top_n: int) -> list[int]:
        q_vec = self._tfidf.transform([query])
        # cosine on l2-normalized TF-IDF == dot product
        sims = (self._tfidf_mat @ q_vec.T).toarray().ravel()
        n = min(top_n, len(sims))
        top = np.argpartition(-sims, n - 1)[:n]
        return [int(i) for i in top[np.argsort(-sims[top])]]

    def search(self, query: str, top_k: int = 30) -> list[SearchHit]:
        """Return up to ``top_k`` hits ranked by RRF over BM25 + TF-IDF."""
        query = (query or "").strip()
        if not query:
            return []
        pool = max(top_k * 3, 50)
        rankings = [self._bm25_rank(query, pool)]
        if not self.lexical_only:
            rankings.append(self._tfidf_rank(query, pool))

        merged = self._rrf_merge(rankings)[:top_k]
        return [
            SearchHit(assessment=self.catalog.assessments[idx], score=score, rank=i + 1)
            for i, (idx, score) in enumerate(merged)
        ]

    def by_names(self, names: list[str]) -> list[Assessment]:
        """Resolve a list of assessment names against the catalog. Case-insensitive
        with a fuzzy fallback for noisy LLM outputs (e.g., 'OPQ' -> 'OPQ32r').

        Used by the compare path, where the LLM might mention assessments by
        a casual name.
        """
        if not names:
            return []
        # exact lookups first
        idx = {a.name.lower(): a for a in self.catalog.assessments}
        out: list[Assessment] = []
        seen: set[str] = set()
        for n in names:
            if not n:
                continue
            key = n.strip().lower()
            if key in idx and idx[key].url not in seen:
                out.append(idx[key])
                seen.add(idx[key].url)
                continue
            # fall back: substring (handles "OPQ" -> "OPQ32r" or aliases)
            for a in self.catalog.assessments:
                if key and key in a.name.lower() and a.url not in seen:
                    out.append(a)
                    seen.add(a.url)
                    break
        return out
