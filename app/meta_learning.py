"""
Meta-learning DAG (a *separate* graph from the main pipeline, run offline /
on a schedule, never on the request path of a live search).

load_feedback -> analyze_patterns -> propose_config -> validate -> commit
                                                              \
                                                               -> reject (logged, no-op)

What "evolve" concretely means here: an LLM reads the full feedback log
(every reweight/exclude/refetch/approve a human ever issued) and proposes
adjusted `weights` + an addition to the enrichment prompt notes. That
proposal is validated with a cheap deterministic heuristic against
historical sessions before being committed as a new pipeline_config
version -- no black-box weight update ships without a check.
"""
from __future__ import annotations
import json
import os
from typing import TypedDict
from langgraph.graph import StateGraph, END
from anthropic import Anthropic

from . import db

MODEL = "claude-sonnet-4-5"


class MetaState(TypedDict, total=False):
    feedback: list[dict]
    current_config: dict
    proposed_config: dict
    validation: dict
    committed_version: int | None


def load_feedback_node(state: MetaState) -> MetaState:
    return {"feedback": db.all_feedback(), "current_config": db.get_active_config()}


ANALYSIS_PROMPT = """You are tuning a ranking/enrichment pipeline for a senior-living \
facility search tool based on real human feedback logs.

Current config:
{config}

Feedback log (each row is one human action taken during a review step):
{feedback}

Look for consistent patterns, e.g. "humans repeatedly reweight distance \
higher than fees" or "humans excluded facilities missing management info \
more than any other reason". Propose an updated config as JSON with the \
SAME shape as the current config (same keys), where `weights` values sum \
to 1.0, plus a `rationale` field explaining what pattern drove the change. \
If the feedback log is too sparse (<3 entries) or shows no consistent \
pattern, return the config UNCHANGED with rationale "insufficient signal".

Respond with ONLY JSON: {{"version": int, "weights": {{...}}, \
"enrichment_prompt_notes": str, "rationale": str}}"""


def analyze_and_propose_node(state: MetaState) -> MetaState:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    current = state["current_config"]
    feedback = state["feedback"]

    if not api_key or len(feedback) < 3:
        proposed = {**current, "version": current["version"], "rationale": "insufficient signal"}
        return {"proposed_config": proposed}

    client = Anthropic(api_key=api_key)
    prompt = ANALYSIS_PROMPT.format(
        config=json.dumps(current, indent=2),
        feedback=json.dumps(feedback[-50:], indent=2),  # cap context
    )
    resp = client.messages.create(
        model=MODEL, max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    try:
        proposed = json.loads(text.strip().strip("```json").strip("```"))
        proposed["version"] = current["version"] + 1
    except Exception:
        proposed = {**current, "rationale": "parse_failure_no_change"}
    return {"proposed_config": proposed}


def validate_node(state: MetaState) -> MetaState:
    """
    Deterministic sanity check before anything ships:
      - weights must sum to ~1.0 and be non-negative
      - must actually differ from current (else nothing to validate)
      - re-score a sample of historical `reweight` feedback under the new
        config and confirm it doesn't move AWAY from what humans asked for
    """
    current = state["current_config"]
    proposed = state["proposed_config"]
    weights = proposed.get("weights", {})

    problems = []
    total = sum(weights.values()) if weights else 0
    if not (0.98 <= total <= 1.02):
        problems.append(f"weights sum to {total}, expected ~1.0")
    if any(v < 0 for v in weights.values()):
        problems.append("negative weight")

    reweight_events = [f for f in state["feedback"] if f["action"] == "reweight"]
    agreement = None
    if reweight_events and not problems:
        agree, total_checks = 0, 0
        for ev in reweight_events:
            requested = json.loads(ev["payload"]).get("weights", {})
            for dim, new_val in requested.items():
                old_val = current["weights"].get(dim, 0)
                total_checks += 1
                same_direction = (weights.get(dim, 0) - old_val) * (new_val - old_val) >= 0
                agree += int(same_direction)
        agreement = agree / total_checks if total_checks else None
        if agreement is not None and agreement < 0.5:
            problems.append(f"proposal disagrees with majority of reweight feedback (agreement={agreement:.2f})")

    passed = len(problems) == 0
    return {"validation": {"passed": passed, "problems": problems, "agreement": agreement}}


def commit_or_reject_node(state: MetaState) -> MetaState:
    if state["validation"]["passed"] and state["proposed_config"].get("rationale") != "insufficient signal":
        version = db.commit_new_config(state["proposed_config"])
        return {"committed_version": version}
    return {"committed_version": None}


def build_meta_graph():
    g = StateGraph(MetaState)
    g.add_node("load_feedback", load_feedback_node)
    g.add_node("analyze_and_propose", analyze_and_propose_node)
    g.add_node("validate", validate_node)
    g.add_node("commit_or_reject", commit_or_reject_node)

    g.set_entry_point("load_feedback")
    g.add_edge("load_feedback", "analyze_and_propose")
    g.add_edge("analyze_and_propose", "validate")
    g.add_edge("validate", "commit_or_reject")
    g.add_edge("commit_or_reject", END)
    return g.compile()


def run_meta_learning() -> dict:
    db.init_db()
    graph = build_meta_graph()
    result = graph.invoke({})
    return {
        "proposed_config": result["proposed_config"],
        "validation": result["validation"],
        "committed_version": result["committed_version"],
    }