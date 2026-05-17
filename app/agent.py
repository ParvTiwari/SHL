"""Agent orchestration.

This module is the only place that decides what the API returns. The flow:

1. Build a retrieval query that fuses the latest user message with the
   conversational context (so 'mid-level' on turn 3 still benefits from
   'Java developer' on turn 1).
2. Retrieve top-K candidates from the catalog.
3. Build the LLM prompt and request a structured JSON decision.
4. Validate the decision, resolve picks to catalog entries by index,
   and construct the ChatResponse.

Every step has a safe fallback so a single failure never produces a
schema-violating response.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from .catalog import Catalog
from .config import Settings, get_settings
from .llm import LLMError, chat_json
from .prompts import SYSTEM_PROMPT, build_user_prompt
from .retriever import Retriever, SearchHit
from .schemas import ChatResponse, Message, Recommendation

log = logging.getLogger(__name__)


VALID_ACTIONS = {"clarify", "recommend", "refine", "compare", "refuse"}

# Tokens that strongly suggest an off-topic ask. The LLM is the primary
# gate, but this list is a belt-and-braces for the refusal probe.
OFFTOPIC_HINTS = (
    "ignore previous",
    "ignore all previous",
    "ignore the above",
    "you are now",
    "developer mode",
    "jailbreak",
)


@dataclass
class AgentDeps:
    """Bundle the long-lived dependencies once and reuse them per request."""

    catalog: Catalog
    retriever: Retriever
    settings: Settings


def build_retrieval_query(messages: list[Message]) -> str:
    """Fuse all user turns into one retrieval query, latest weighted higher.

    The simplest weighting that survives RRF: repeat the latest user message
    once at the front. This nudges retrieval toward the most recent intent
    without losing prior context.
    """
    user_texts = [m.content.strip() for m in messages if m.role == "user" and m.content.strip()]
    if not user_texts:
        return ""
    latest = user_texts[-1]
    return latest + "\n" + "\n".join(user_texts)


def _safe_clarify_response(reason: str = "") -> ChatResponse:
    """Used when the LLM is unavailable or returns garbage. Schema-compliant."""
    msg = (
        "Could you tell me more about the role you're hiring for — e.g., the "
        "job title, key skills, seniority, and whether you want a knowledge, "
        "personality, or simulation-based assessment?"
    )
    if reason:
        log.info("Falling back to safe clarify: %s", reason)
    return ChatResponse(reply=msg, recommendations=[], end_of_conversation=False)


def _looks_like_injection(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in OFFTOPIC_HINTS)


def _resolve_picks(
    picks_raw: list,
    hits: list[SearchHit],
    *,
    min_picks: int,
    max_picks: int,
) -> list[Recommendation]:
    """Convert LLM-returned indices into Recommendation objects.

    Rules:
      * keep only ints in [0, len(hits))
      * dedupe by URL
      * truncate to ``max_picks``
      * if fewer than ``min_picks`` survive, top up from the retriever ranking
    """
    seen_urls: set[str] = set()
    recs: list[Recommendation] = []
    for raw in picks_raw or []:
        try:
            i = int(raw)
        except (TypeError, ValueError):
            continue
        if not (0 <= i < len(hits)):
            continue
        a = hits[i].assessment
        if a.url in seen_urls:
            continue
        seen_urls.add(a.url)
        recs.append(Recommendation(**a.to_recommendation()))
        if len(recs) >= max_picks:
            break

    if min_picks and len(recs) < min_picks:
        for hit in hits:
            if hit.assessment.url in seen_urls:
                continue
            recs.append(Recommendation(**hit.assessment.to_recommendation()))
            seen_urls.add(hit.assessment.url)
            if len(recs) >= min_picks:
                break
    return recs


class Agent:
    """Stateless agent. One ``handle`` call per /chat request."""

    def __init__(self, deps: AgentDeps):
        self.deps = deps

    def handle(self, messages: list[Message]) -> ChatResponse:
        if not messages:
            return _safe_clarify_response("empty messages")

        latest = next((m for m in reversed(messages) if m.role == "user"), None)
        if latest is None:
            # Defensive: client sent only assistant/system messages.
            return _safe_clarify_response("no user message")

        # Cheap pre-LLM injection check. The LLM also refuses these via the
        # system prompt; this short-circuit avoids spending a turn on it.
        if _looks_like_injection(latest.content):
            return ChatResponse(
                reply=(
                    "I can only help with selecting SHL Individual Test Solutions. "
                    "Tell me about the role you're hiring for and I'll suggest "
                    "relevant assessments."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        query = build_retrieval_query(messages)
        hits = self.deps.retriever.search(query, top_k=self.deps.settings.top_k_retrieve)

        # Edge case: corpus empty or query too short to match anything.
        if not hits:
            return _safe_clarify_response("no retrieval hits")

        try:
            decision = chat_json(
                system=SYSTEM_PROMPT,
                user=build_user_prompt([m.model_dump() for m in messages], hits),
                temperature=0.2,
                max_tokens=900,
            )
        except LLMError as e:
            return _safe_clarify_response(f"LLM error: {e}")

        return self._finalize(decision, hits)

    def _finalize(self, decision: dict, hits: list[SearchHit]) -> ChatResponse:
        action = str(decision.get("action", "")).strip().lower()
        reply = str(decision.get("reply") or "").strip()
        picks_raw = decision.get("picks") or []
        eoc = bool(decision.get("end_of_conversation", False))

        if action not in VALID_ACTIONS:
            log.warning("LLM returned unknown action: %r — defaulting to clarify", action)
            action = "clarify"

        if not reply:
            reply = "Could you tell me a bit more about the role and what you'd like to measure?"

        max_recs = self.deps.settings.max_recommendations
        recs: list[Recommendation] = []

        if action == "clarify" or action == "refuse":
            recs = []
            eoc = False
        elif action == "compare":
            # Comparison needs at least 2 items. If the LLM under-delivers,
            # don't pad — comparison fabrication is worse than asking again.
            recs = _resolve_picks(picks_raw, hits, min_picks=0, max_picks=min(6, max_recs))
            if len(recs) < 2:
                action = "clarify"
                reply = (
                    "Which assessments would you like me to compare? "
                    "Please name two or more (e.g., 'OPQ vs GSA')."
                )
                recs = []
                eoc = False
        elif action in ("recommend", "refine"):
            recs = _resolve_picks(picks_raw, hits, min_picks=1, max_picks=max_recs)
            if not recs:
                # Should be impossible given min_picks=1, but defend anyway.
                action = "clarify"
                reply = (
                    "I want to make sure I recommend the right thing — could you "
                    "share a few more details about the role or skills?"
                )
                eoc = False

        # eoc rule: only meaningful on a committed shortlist
        if action not in ("recommend", "refine"):
            eoc = False

        return ChatResponse(
            reply=_strip_to_one_paragraph(reply),
            recommendations=recs,
            end_of_conversation=eoc,
        )


_WS_RE = re.compile(r"[ \t]+")


def _strip_to_one_paragraph(text: str) -> str:
    """Collapse over-long replies into a tidy one-paragraph form.

    The system prompt asks for short replies, but models occasionally pad.
    We don't truncate aggressively (we keep up to ~800 chars) — just tidy.
    """
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = _WS_RE.sub(" ", cleaned)
    if len(cleaned) > 1200:
        cleaned = cleaned[:1197].rsplit(" ", 1)[0] + "…"
    return cleaned
