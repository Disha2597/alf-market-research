"""
The research agent: given a facility that's missing management/ACO/service
info, decides whether/how to search for it and returns structured data.

This is the "Agent SDK" piece. It's written against the plain `anthropic`
client with manual tool-calling for portability + minimal dependency
surface; swap `client.messages.create(...)` for
`claude_agent_sdk`'s session API 1:1 if you want the fuller agent harness
(subagents, richer tool permissions, etc.) -- the tool schema and system
prompt below are already shaped for that.

The `web_search` tool here is a STUB: it returns a canned "search result"
so the agent's reasoning loop is exercised end-to-end without needing
live internet from this sandbox. In production, point it at Anthropic's
hosted `web_search` tool or your own search API.
"""
from __future__ import annotations
import json
import os
from anthropic import Anthropic

MODEL = "claude-sonnet-4-5"

TOOLS = [
    {
        "name": "web_search",
        "description": "Search the web for information about a senior living facility "
                        "(management company, ACO affiliations, licensed service types).",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
]


def _stub_web_search(query: str) -> str:
    """Placeholder search backend. Replace with a real search tool call."""
    return (
        f"[stubbed search result for: {query}] "
        "No live network access in this environment; in production this "
        "returns real snippets from state licensing directories / facility "
        "websites / news coverage of acquisitions."
    )


SYSTEM_PROMPT = """You are a market-research analyst enriching senior living \
facility records. For the given facility, determine (a) its management/operating \
company, (b) any ACOs (Accountable Care Organizations) it partners with for \
care coordination, and (c) confirm which service lines it actually offers \
from this fixed set: SNF, IL, AL, Memory Care, Home Health.

Use the web_search tool when the record is missing this info or looks \
low-confidence. Prefer primary sources (state licensing site, the \
facility's own site) over aggregators when they conflict. If you cannot \
determine a field, return null / empty list rather than guessing -- do not \
invent management companies or ACO names.

{extra_notes}

Respond with ONLY a JSON object: \
{{"management": str|null, "acos": [str], "services": [str]}}"""


def enrich_facility(facility: dict, prompt_notes: str = "") -> dict:
    """
    facility: dict with at least name, address, zip_code, and whatever
    services/management/acos are already known (possibly empty).
    Returns: {"management":..., "acos":[...], "services":[...]}
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        # No key available (e.g. offline demo run) -- pass through existing data.
        return {
            "management": facility.get("management"),
            "acos": facility.get("acos", []),
            "services": facility.get("services", []),
        }

    client = Anthropic(api_key=api_key)
    system = SYSTEM_PROMPT.format(extra_notes=prompt_notes)
    messages = [{
        "role": "user",
        "content": f"Facility record:\n{json.dumps(facility, indent=2)}",
    }]

    for _ in range(4):  # bounded agent loop
        resp = client.messages.create(
            model=MODEL, max_tokens=1024, system=system,
            tools=TOOLS, messages=messages,
        )
        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if not tool_uses:
            text = "".join(b.text for b in resp.content if b.type == "text")
            try:
                return json.loads(text.strip().strip("```json").strip("```"))
            except Exception:
                return {"management": None, "acos": [], "services": facility.get("services", [])}

        messages.append({"role": "assistant", "content": resp.content})
        tool_results = []
        for tu in tool_uses:
            result = _stub_web_search(tu.input.get("query", ""))
            tool_results.append({
                "type": "tool_result", "tool_use_id": tu.id, "content": result,
            })
        messages.append({"role": "user", "content": tool_results})

    return {"management": None, "acos": [], "services": facility.get("services", [])}