"""
Entrypoints:
  CLI:      python -m app.main cli --zip 02139
  Service:  uvicorn app.main:api --reload
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import main_graph, meta_learning, db

api = FastAPI(title="ALF Market Research Agent")

# Demo-only CORS: allow the bundled frontend (and any local dev origin) to
# call this API. Tighten allow_origins before deploying publicly.
api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
api.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")


class SearchRequest(BaseModel):
    zip_code: str


class FeedbackRequest(BaseModel):
    session_id: str
    action: str  # approve | reweight | exclude | refetch
    weights: dict | None = None
    facility_ids: list[str] | None = None


@api.get("/")
def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/ui/")


@api.on_event("startup")
def _startup():
    db.init_db()


@api.post("/search")
def search(req: SearchRequest):
    session_id, payload = main_graph.start_session(req.zip_code)
    return {"session_id": session_id, **payload}


@api.post("/feedback")
def feedback(req: FeedbackRequest):
    fb = {"action": req.action}
    if req.weights:
        fb["weights"] = req.weights
    if req.facility_ids:
        fb["facility_ids"] = req.facility_ids
    payload = main_graph.resume_session(req.session_id, fb)
    return {"session_id": req.session_id, **payload}


@api.post("/meta/evolve")
def meta_evolve():
    return meta_learning.run_meta_learning()


def _print_table(rows: list[dict]):
    cols = ["rank", "name", "distance_miles", "beds", "avg_monthly_fee", "management", "services"]
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols} if rows else {}
    print(" | ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def cli(zip_code: str):
    db.init_db()
    session_id, payload = main_graph.start_session(zip_code)
    while True:
        print(f"\n--- session {session_id} ---")
        _print_table(payload["table"])
        print("\nActions: approve | reweight | exclude | refetch")
        action = input("action> ").strip().lower()
        fb = {"action": action}
        if action == "reweight":
            print("Enter new weights (blank to skip a dimension), must roughly sum to 1.0")
            weights = {}
            for dim in ["distance", "beds", "avg_fees"]:
                v = input(f"  {dim}> ").strip()
                if v:
                    weights[dim] = float(v)
            fb["weights"] = weights
        elif action == "exclude":
            ids = input("facility_ids (comma separated)> ").strip()
            fb["facility_ids"] = [i.strip() for i in ids.split(",") if i.strip()]

        payload = main_graph.resume_session(session_id, fb)
        if payload.get("status") == "done" or "table" not in payload:
            print("\nFinal table:")
            _print_table(payload.get("table", []))
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    cli_parser = sub.add_parser("cli")
    cli_parser.add_argument("--zip", required=True)
    meta_parser = sub.add_parser("evolve")
    args = parser.parse_args()

    if args.cmd == "cli":
        cli(args.zip)
    elif args.cmd == "evolve":
        print(json.dumps(meta_learning.run_meta_learning(), indent=2, default=str))
    else:
        parser.print_help()