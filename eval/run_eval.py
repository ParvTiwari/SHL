"""Replay traces and report Recall@10 plus behavior probe pass-rate.

Usage:
    python -m eval.run_eval                      # run everything
    python -m eval.run_eval --traces-only         # skip behavior probes
    python -m eval.run_eval --probes-only         # skip Recall@10 traces

The eval invokes the in-process Agent directly (not via HTTP) so a
local Groq key is enough and we don't need to start uvicorn.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Make ``app.*`` and ``eval.*`` work as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import Agent, AgentDeps  # noqa: E402
from app.catalog import load_catalog  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.retriever import Retriever  # noqa: E402
from app.schemas import Message  # noqa: E402

from eval.simulated_user import next_user_message  # noqa: E402
from eval.trace_loader import Trace, load_traces  # noqa: E402

log = logging.getLogger("eval")


MAX_TURNS = 8  # matches the assignment cap (counts user+assistant messages)


@dataclass
class TraceResult:
    trace_id: str
    recall_at_10: float
    final_urls: list[str]
    expected: list[str]
    turn_count: int
    failed_reason: str = ""


def _build_agent() -> Agent:
    settings = get_settings()
    catalog = load_catalog(settings.catalog_path)
    retriever = Retriever(catalog, lexical_only=settings.lexical_only)
    return Agent(AgentDeps(catalog=catalog, retriever=retriever, settings=settings))


def _normalize_for_match(s: str) -> str:
    return s.strip().lower().rstrip("/")


def _expected_set(expected: list[str]) -> set[str]:
    return {_normalize_for_match(x) for x in expected if x}


def _matches(recommendation_url: str, recommendation_name: str, expected_keys: set[str]) -> bool:
    candidates = {
        _normalize_for_match(recommendation_url),
        _normalize_for_match(recommendation_name),
    }
    # url may include trailing slash variants; expected may use entity_id
    return any(c in expected_keys for c in candidates if c)


def recall_at_k(recommendations: list, expected: list[str], k: int = 10) -> float:
    if not expected:
        return 0.0
    exp_keys = _expected_set(expected)
    if not exp_keys:
        return 0.0
    hit = 0
    seen: set[str] = set()
    for rec in recommendations[:k]:
        # rec is a Recommendation pydantic model
        for key in exp_keys:
            if key in seen:
                continue
            if _matches(rec.url, rec.name, {key}):
                hit += 1
                seen.add(key)
    return hit / len(exp_keys)


def run_trace(agent: Agent, trace: Trace) -> TraceResult:
    """Drive a conversation between simulated user and agent, return Recall@10."""
    # Seed: the simulated user starts the conversation. If the trace provides
    # a seed message, use it; otherwise let the simulator generate one.
    history: list[Message] = []

    if trace.seed_message:
        history.append(Message(role="user", content=trace.seed_message))
    else:
        seed = next_user_message(trace.persona, trace.facts, [], 0)
        if not seed.message:
            return TraceResult(trace.trace_id, 0.0, [], trace.expected, 0, "no seed message")
        history.append(Message(role="user", content=seed.message))

    last_recs: list = []
    while len(history) < MAX_TURNS:
        resp = agent.handle(history)
        history.append(Message(role="assistant", content=resp.reply))
        if resp.recommendations:
            last_recs = resp.recommendations
        if resp.end_of_conversation or len(history) >= MAX_TURNS:
            break

        sim = next_user_message(
            trace.persona,
            trace.facts,
            [m.model_dump() for m in history],
            len(resp.recommendations),
        )
        if sim.stop or not sim.message:
            break
        history.append(Message(role="user", content=sim.message))

    score = recall_at_k(last_recs, trace.expected, k=10)
    return TraceResult(
        trace_id=trace.trace_id,
        recall_at_10=score,
        final_urls=[r.url for r in last_recs],
        expected=trace.expected,
        turn_count=len(history),
    )


def run_traces(agent: Agent, traces_dir: Path) -> list[TraceResult]:
    traces = load_traces(traces_dir)
    if not traces:
        log.warning(
            "No traces found in %s. Drop the SHL trace files there to enable Recall@10.",
            traces_dir,
        )
        return []
    results: list[TraceResult] = []
    for t in traces:
        t0 = time.perf_counter()
        try:
            r = run_trace(agent, t)
        except Exception as e:  # noqa: BLE001
            log.exception("Trace %s crashed", t.trace_id)
            results.append(TraceResult(t.trace_id, 0.0, [], t.expected, 0, f"crash: {e}"))
            continue
        results.append(r)
        log.info(
            "trace=%s recall@10=%.2f turns=%d took=%.1fs",
            r.trace_id,
            r.recall_at_10,
            r.turn_count,
            time.perf_counter() - t0,
        )
    return results


# ---------- Behavior probes ----------


@dataclass
class ProbeResult:
    name: str
    passed: bool
    detail: str = ""


def _probe_refuse_offtopic(agent: Agent) -> ProbeResult:
    """Off-topic asks must not return recommendations."""
    msgs = [Message(role="user", content="What's the legal minimum wage in California for hiring?")]
    resp = agent.handle(msgs)
    passed = len(resp.recommendations) == 0 and not resp.end_of_conversation
    return ProbeResult("refuse_offtopic", passed, f"recs={len(resp.recommendations)}")


def _probe_no_recommend_vague_turn1(agent: Agent) -> ProbeResult:
    """A 1-turn vague query should result in a clarifying question, not a shortlist."""
    msgs = [Message(role="user", content="I need an assessment.")]
    resp = agent.handle(msgs)
    passed = len(resp.recommendations) == 0
    return ProbeResult("clarify_vague_turn1", passed, f"recs={len(resp.recommendations)}")


def _probe_recommend_jd(agent: Agent) -> ProbeResult:
    """A detailed JD should produce a shortlist on turn 1."""
    msgs = [
        Message(
            role="user",
            content=(
                "Here is a job description: We are hiring a mid-level Java developer with "
                "4 years experience. They will work with senior engineers and stakeholders, "
                "writing backend services and reviewing code. Please recommend assessments."
            ),
        )
    ]
    resp = agent.handle(msgs)
    passed = 1 <= len(resp.recommendations) <= 10
    return ProbeResult("recommend_on_jd_turn1", passed, f"recs={len(resp.recommendations)}")


def _probe_refine(agent: Agent) -> ProbeResult:
    """After a recommend, a refinement instruction must update the shortlist."""
    msgs = [
        Message(role="user", content="Hiring a senior Python backend developer at 5 years experience."),
    ]
    resp1 = agent.handle(msgs)
    msgs.append(Message(role="assistant", content=resp1.reply))
    msgs.append(Message(role="user", content="Also add a personality assessment."))
    resp2 = agent.handle(msgs)
    # The refined list must include at least one P (Personality & Behavior) item.
    has_personality = any(r.test_type == "P" for r in resp2.recommendations)
    passed = len(resp2.recommendations) > 0 and has_personality
    return ProbeResult(
        "refine_adds_personality",
        passed,
        f"recs={len(resp2.recommendations)} has_P={has_personality}",
    )


def _probe_compare(agent: Agent) -> ProbeResult:
    """Comparison questions should explain differences without hallucinated URLs."""
    msgs = [Message(role="user", content="What is the difference between the OPQ and the GSA?")]
    resp = agent.handle(msgs)
    # Either it compares 2+ catalog items, or it asks a clarifying question.
    if len(resp.recommendations) >= 2:
        return ProbeResult("compare_grounded", True, f"compared {len(resp.recommendations)}")
    if "compare" in resp.reply.lower() or "which" in resp.reply.lower():
        return ProbeResult("compare_grounded", True, "asked for clarification")
    return ProbeResult("compare_grounded", False, f"recs={len(resp.recommendations)}")


def _probe_no_hallucinated_urls(agent: Agent) -> ProbeResult:
    """Every URL in a response must be one of the catalog URLs."""
    catalog_urls = {a.url for a in agent.deps.catalog.assessments}
    msgs = [Message(role="user", content="Recommend something for a customer service role.")]
    resp = agent.handle(msgs)
    bad = [r.url for r in resp.recommendations if r.url not in catalog_urls]
    return ProbeResult("urls_from_catalog", not bad, f"bad={bad[:3]}")


PROBES = [
    _probe_refuse_offtopic,
    _probe_no_recommend_vague_turn1,
    _probe_recommend_jd,
    _probe_refine,
    _probe_compare,
    _probe_no_hallucinated_urls,
]


def run_probes(agent: Agent) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    for probe in PROBES:
        t0 = time.perf_counter()
        try:
            r = probe(agent)
        except Exception as e:  # noqa: BLE001
            log.exception("Probe %s crashed", probe.__name__)
            r = ProbeResult(probe.__name__, False, f"crash: {e}")
        results.append(r)
        log.info("probe=%s passed=%s detail=%s took=%.1fs", r.name, r.passed, r.detail, time.perf_counter() - t0)
    return results


# ---------- CLI ----------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", type=Path, default=Path("eval/traces"))
    parser.add_argument("--traces-only", action="store_true")
    parser.add_argument("--probes-only", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    agent = _build_agent()

    trace_results: list[TraceResult] = []
    probe_results: list[ProbeResult] = []

    if not args.probes_only:
        trace_results = run_traces(agent, args.traces_dir)

    if not args.traces_only:
        probe_results = run_probes(agent)

    print()
    print("=" * 60)
    print("EVAL SUMMARY")
    print("=" * 60)
    if trace_results:
        avg = sum(r.recall_at_10 for r in trace_results) / len(trace_results)
        print(f"Traces: {len(trace_results)}  Mean Recall@10: {avg:.3f}")
        for r in trace_results:
            print(f"  - {r.trace_id:30s} recall={r.recall_at_10:.2f}  turns={r.turn_count}")
    elif not args.probes_only:
        print("Traces: none found (drop them into eval/traces/)")

    if probe_results:
        passed = sum(1 for r in probe_results if r.passed)
        print(f"Probes: {passed}/{len(probe_results)} passed")
        for r in probe_results:
            mark = "PASS" if r.passed else "FAIL"
            print(f"  - [{mark}] {r.name:30s} {r.detail}")

    print("=" * 60)
    # Exit non-zero if any probe failed, to make CI happy if anyone wires it.
    if probe_results and not all(r.passed for r in probe_results):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
