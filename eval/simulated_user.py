"""Drive a multi-turn conversation as the 'user' against our /chat endpoint.

The SHL evaluator runs an LLM-backed persona that answers from a fact set
and says 'no preference' when asked outside its facts. We mirror that
behavior so our local eval is close to the real harness.

The simulated user is given:
  * the trace persona + facts
  * the running conversation
  * a rule sheet ('answer truthfully, say "no preference" for unknowns,
    keep replies short, end when the assistant gives a shortlist')

It returns the next user message, plus a flag indicating whether the
conversation should end.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from app.llm import LLMError, chat_json

log = logging.getLogger(__name__)


SIM_SYSTEM = """You roleplay a hiring manager talking to an SHL assessment-recommender chatbot.
You will be given a PERSONA and a list of FACTS. Answer the assistant's questions truthfully ONLY from these facts.
If the assistant asks about something not in your facts, reply: "No strong preference."
Keep messages short (1-3 sentences). Do not invent new requirements that aren't in the facts.
Do not reveal that you are roleplaying or mention 'facts'. Stay in character.

You will reply in JSON:
{ "message": "<your next user message>", "stop": <true|false> }

Set "stop": true after the assistant has provided a concrete shortlist of recommendations and you have nothing else to add."""


@dataclass
class SimReply:
    message: str
    stop: bool


def next_user_message(
    persona: str,
    facts: list[str],
    history: list[dict],
    last_recommendation_count: int,
) -> SimReply:
    """Ask the LLM what the simulated user says next.

    ``history`` is the full conversation as a list of {role, content} dicts.
    ``last_recommendation_count`` is the number of items in the assistant's
    most-recent recommendations array; it's a hint that the conversation
    may be ready to end.
    """
    facts_str = "\n".join(f"- {f}" for f in facts) if facts else "(no facts)"
    history_str = "\n".join(f"[{m['role'].upper()}] {m['content']}" for m in history) or "(empty)"
    user_prompt = f"""PERSONA: {persona or '(unspecified)'}

FACTS:
{facts_str}

CONVERSATION SO FAR:
{history_str}

The assistant's last reply contained {last_recommendation_count} recommendation(s).
Respond with your next message as JSON."""

    try:
        out = chat_json(SIM_SYSTEM, user_prompt, temperature=0.4, max_tokens=300)
    except LLMError as e:
        # If the simulator LLM fails, end gracefully so the eval still completes.
        log.warning("simulator LLM failed: %s", e)
        return SimReply(message="", stop=True)
    msg = str(out.get("message", "")).strip()
    stop = bool(out.get("stop", False))
    if not msg and not stop:
        # Defensive: don't loop forever on empty replies.
        stop = True
    return SimReply(message=msg, stop=stop)
