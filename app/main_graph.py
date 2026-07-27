"""
Main LangGraph pipeline.

fetch_facilities -> enrich_facilities -> score_and_sort -> human_review(interrupt)
                                                                  |
                                                    apply_feedback (loops back
                                                    to score_and_sort / fetch_facilities,
                                                    or proceeds to finalize)

Every human_review response is logged to feedback_log -- that's the only
input the meta-learning DAG (meta_learning.py) ever sees.
"""
from __future__ import annotations
import uuid
from typing import TypedDict, Annotated
from dataclasses import asdict

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt, Command
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

from . import db, tools, agent


class PipelineState(TypedDict, total=False):
    session_id: str
    zip_code: str
    facilities: list[dict]
    config_version: int
    weights: dict
    prompt_notes: str
    excluded_ids: list[str]
    review_result: dict
    status: str  # "in_review" | "done"


def fetch_facilities_node(state: PipelineState) -> PipelineState:
    raw = tools.fetch_facilities(state["zip_code"])
    excluded = set(state.get("excluded_ids", []))
    facilities = [asdict(f) for f in raw if f.facility_id not in excluded]
    return {"facilities": facilities}


def enrich_facilities_node(state: PipelineState) -> PipelineState:
    notes = state.get("prompt_notes", "")
    enriched = []
    for f in state["facilities"]:
        cached = db.cache_get(f["facility_id"])
        if cached:
            f.update(**{}) # no-op, cached record kept as-is for provenance
            import json as _json
            enriched_data = _json.loads(cached["enriched_json"])
        else:
            enriched_data = agent.enrich_facility(f, prompt_notes=notes)
            db.cache_put(f["facility_id"], state["zip_code"], f, enriched_data)
        f["management"] = enriched_data.get("management") or f.get("management")
        f["acos"] = enriched_data.get("acos") or f.get("acos", [])
        f["services"] = enriched_data.get("services") or f.get("services", [])
        enriched.append(f)
    return {"facilities": enriched}


def score_and_sort_node(state: PipelineState) -> PipelineState:
    w = state["weights"]
    facs = state["facilities"]
    if not facs:
        return {"facilities": facs}

    max_dist = max(f["distance_miles"] for f in facs) or 1
    max_beds = max(f["beds"] for f in facs) or 1
    max_fee = max((f["avg_monthly_fee"] for f in facs), default=1) or 1

    def score(f):
        dist_score = 1 - (f["distance_miles"] / max_dist)       # closer = higher
        beds_score = f["beds"] / max_beds                        # more beds = higher
        fee_score = 1 - (f["avg_monthly_fee"] / max_fee) if f["avg_monthly_fee"] else 0.5  # cheaper = higher
        return (w["distance"] * dist_score + w["beds"] * beds_score + w["avg_fees"] * fee_score)

    ranked = sorted(facs, key=score, reverse=True)
    for i, f in enumerate(ranked):
        f["rank"] = i + 1
    return {"facilities": ranked}


def human_review_node(state: PipelineState) -> PipelineState:
    """
    Real interrupt: execution pauses here and the graph checkpoints. The
    caller (FastAPI / CLI) resumes with Command(resume=<feedback dict>).
    """
    table_preview = [
        {"rank": f["rank"], "name": f["name"], "distance_miles": f["distance_miles"],
         "beds": f["beds"], "avg_monthly_fee": f["avg_monthly_fee"],
         "management": f.get("management"), "acos": f.get("acos"),
         "services": f.get("services"), "facility_id": f["facility_id"]}
        for f in state["facilities"]
    ]
    feedback = interrupt({"table": table_preview, "message": "Review results. Reply with an action."})
    return {"review_result": feedback}


def apply_feedback_node(state: PipelineState) -> PipelineState:
    fb = state["review_result"] or {"action": "approve"}
    db.log_feedback(state["session_id"], state["zip_code"], fb.get("action", "approve"),
                     fb, state["config_version"])

    action = fb.get("action", "approve")
    updates: PipelineState = {}
    if action == "reweight":
        new_weights = {**state["weights"], **fb.get("weights", {})}
        updates["weights"] = new_weights
        updates["status"] = "in_review"
    elif action == "exclude":
        excluded = set(state.get("excluded_ids", []))
        excluded.update(fb.get("facility_ids", []))
        updates["excluded_ids"] = list(excluded)
        # exclude loops back to score_and_sort (not fetch), so filter the
        # in-memory list directly rather than relying on a re-fetch.
        updates["facilities"] = [f for f in state["facilities"] if f["facility_id"] not in excluded]
        updates["status"] = "in_review"
    elif action == "refetch":
        updates["status"] = "in_review"
    else:  # approve
        updates["status"] = "done"
    return updates


def route_after_feedback(state: PipelineState) -> str:
    action = (state.get("review_result") or {}).get("action", "approve")
    if action == "reweight":
        return "score_and_sort"
    if action == "exclude":
        return "score_and_sort"
    if action == "refetch":
        return "fetch_facilities"
    return "finalize"


def finalize_node(state: PipelineState) -> PipelineState:
    return {"status": "done"}


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("fetch_facilities", fetch_facilities_node)
    g.add_node("enrich_facilities", enrich_facilities_node)
    g.add_node("score_and_sort", score_and_sort_node)
    g.add_node("human_review", human_review_node)
    g.add_node("apply_feedback", apply_feedback_node)
    g.add_node("finalize", finalize_node)

    g.set_entry_point("fetch_facilities")
    g.add_edge("fetch_facilities", "enrich_facilities")
    g.add_edge("enrich_facilities", "score_and_sort")
    g.add_edge("score_and_sort", "human_review")
    g.add_edge("human_review", "apply_feedback")
    g.add_conditional_edges("apply_feedback", route_after_feedback, {
        "score_and_sort": "score_and_sort",
        "fetch_facilities": "fetch_facilities",
        "finalize": "finalize",
    })
    g.add_edge("finalize", END)

    conn = sqlite3.connect(str(db.DB_PATH), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return g.compile(checkpointer=checkpointer)


def start_session(zip_code: str) -> tuple[str, dict]:
    db.init_db()
    config = db.get_active_config()
    graph = build_graph()
    session_id = str(uuid.uuid4())
    thread = {"configurable": {"thread_id": session_id}}
    initial_state: PipelineState = {
        "session_id": session_id,
        "zip_code": zip_code,
        "config_version": config["version"],
        "weights": config["weights"],
        "prompt_notes": config.get("enrichment_prompt_notes", ""),
        "excluded_ids": [],
    }
    result = graph.invoke(initial_state, thread)
    # LangGraph surfaces the interrupt payload in __interrupt__
    interrupt_payload = result.get("__interrupt__")
    payload = interrupt_payload[0].value if interrupt_payload else result
    return session_id, payload


def resume_session(session_id: str, feedback: dict) -> dict:
    graph = build_graph()
    thread = {"configurable": {"thread_id": session_id}}
    result = graph.invoke(Command(resume=feedback), thread)
    interrupt_payload = result.get("__interrupt__")
    if interrupt_payload:
        return interrupt_payload[0].value
    return {"status": "done", "table": result.get("facilities", [])}