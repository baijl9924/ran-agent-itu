"""Full conversation trace recorder and FAQ-compliance validator.

Enforces Zindi x ITU AI Agents for RAN Challenge FAQ rules (thread #37707):
- Complete message sequence including LLM text/explanations, tool_calls, tool
  responses, and final answer.
- Explicit separation of GiuliaAPI server calls vs local RF helper calls.
- Snapshot/rollback audit trail for reproducibility and 48h code review.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from .schemas import GIULIA_TOOL_NAMES


@dataclass
class TraceRecord:
    """Structured execution trace for one RAN engineering task."""

    problem_id: str
    model: str
    seed: int
    prompt: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    final_answer: str = ""
    simulations_used: int = 0
    simulation_steps_used: int = 0
    giulia_api_calls: int = 0
    giulia_cache_hits: int = 0
    local_helper_calls: int = 0
    rollbacks: int = 0
    safety_blocks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

    def add_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)

    def log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        self.events.append(
            {
                "ts": round(time.time(), 3),
                "type": event_type,
                **payload,
            }
        )

    def finalize(self, final_answer: str) -> None:
        self.final_answer = final_answer
        self.finished_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "model": self.model,
            "seed": self.seed,
            "prompt": self.prompt,
            "messages": self.messages,
            "events": self.events,
            "final_answer": self.final_answer,
            "metrics": {
                "simulations_used": self.simulations_used,
                "simulation_steps_used": self.simulation_steps_used,
                "giulia_api_calls": self.giulia_api_calls,
                "giulia_cache_hits": self.giulia_cache_hits,
                "local_helper_calls": self.local_helper_calls,
                "rollbacks": self.rollbacks,
                "safety_blocks": self.safety_blocks,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "elapsed_s": round(max(self.finished_at - self.started_at, 0.0), 3),
            },
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=False)


def validate_trace_payload(trace: dict[str, Any], max_simulations: int | None = None) -> list[str]:
    """Validate that a trace satisfies Zindi FAQ #1/#4/#5 structural requirements."""
    errors: list[str] = []
    if not isinstance(trace, dict):
        return ["Trace must be a JSON object."]

    for key in ("problem_id", "model", "messages", "final_answer"):
        if key not in trace:
            errors.append(f"Missing required trace key: {key}")

    messages = trace.get("messages", [])
    if not isinstance(messages, list) or len(messages) < 2:
        errors.append("Trace messages must contain at least 2 entries (prompt + assistant output).")
        return errors

    assistant_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    if not assistant_msgs:
        errors.append("Trace must include at least one assistant message from the required LLM.")

    has_explanation = any(bool(str(m.get("content") or "").strip()) for m in assistant_msgs)
    if not has_explanation:
        errors.append("Trace must contain assistant text/explanations, not bare tool calls.")

    tool_call_ids: set[str] = set()
    tool_resp_ids: set[str] = set()
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                tc_id = tc.get("id")
                if not tc_id:
                    errors.append("Assistant tool_call missing id.")
                else:
                    tool_call_ids.add(tc_id)
                fn = tc.get("function", {})
                if not fn.get("name"):
                    errors.append("Assistant tool_call missing function.name.")
        elif m.get("role") == "tool":
            tc_id = m.get("tool_call_id")
            if tc_id:
                tool_resp_ids.add(tc_id)

    unmatched = tool_call_ids - tool_resp_ids
    if unmatched:
        errors.append(f"Unmatched tool_call_ids without tool responses: {sorted(unmatched)}")

    if not str(trace.get("final_answer") or "").strip():
        errors.append("Trace final_answer must be non-empty.")

    metrics = trace.get("metrics", {})
    if max_simulations is not None and isinstance(metrics, dict):
        used = int(metrics.get("simulations_used", 0))
        if used > max_simulations:
            errors.append(f"Simulation budget exceeded: used {used} > max {max_simulations}.")

    # Flag if a trace claims to have used Giulia tools without recording any tool response.
    used_giulia = any(
        tc.get("function", {}).get("name") in GIULIA_TOOL_NAMES
        for m in assistant_msgs
        for tc in (m.get("tool_calls") or [])
    )
    if used_giulia and not tool_resp_ids:
        errors.append("Giulia tool calls present without corresponding tool responses.")

    return errors
