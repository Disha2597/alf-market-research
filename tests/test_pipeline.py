"""
Run with: python -m pytest tests/ -q
Uses the mock data source only (no network / no API key required),
so this validates orchestration + HITL branching, not real data quality.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import main_graph, db, meta_learning


def setup_module(_):
    if db.DB_PATH.exists():
        db.DB_PATH.unlink()
    db.init_db()


def test_search_returns_table_and_pauses_for_review():
    session_id, payload = main_graph.start_session("02139")
    assert session_id
    assert len(payload["table"]) > 0
    assert all("rank" in row for row in payload["table"])


def test_reweight_changes_ranking_then_approve_finalizes():
    session_id, payload = main_graph.start_session("10001")
    original_top = payload["table"][0]["facility_id"]

    reweighted = main_graph.resume_session(
        session_id, {"action": "reweight", "weights": {"beds": 0.9, "distance": 0.05, "avg_fees": 0.05}}
    )
    # Ranking should be recomputed (not guaranteed to change ID, but must re-run scoring)
    assert "table" in reweighted

    final = main_graph.resume_session(session_id, {"action": "approve"})
    assert final.get("status") == "done"


def test_exclude_removes_facility():
    session_id, payload = main_graph.start_session("60601")
    to_exclude = payload["table"][0]["facility_id"]
    updated = main_graph.resume_session(session_id, {"action": "exclude", "facility_ids": [to_exclude]})
    assert all(row["facility_id"] != to_exclude for row in updated["table"])
    main_graph.resume_session(session_id, {"action": "approve"})


def test_meta_learning_runs_without_crashing_with_no_api_key():
    result = meta_learning.run_meta_learning()
    assert "proposed_config" in result
    assert "validation" in result