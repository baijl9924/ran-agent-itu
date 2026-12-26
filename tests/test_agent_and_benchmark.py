"""Integration tests for RANAgent safety/rollback guards and 20-task benchmark."""

import json

from ran_agent.agent import RANAgent
from ran_agent.giulia_client import GiuliaClient
from ran_agent.llm_client import LLMResponse
from ran_agent.sim_mock import MockGiuliaServer
from ran_agent.tasks import run_benchmark


class _SafetyAndRollbackTestLLM:
    def __init__(self):
        self.model = "Qwen/Qwen3.6-35B-A3B"
        self.step = 0
        self.base_sid = ""
        self.cand_sid = ""

    def chat(self, messages, tools=None, tool_choice="auto"):
        for m in reversed(messages):
            if m.get("role") == "tool":
                payload = json.loads(m["content"])
                if m["name"] == "create_simulation":
                    self.base_sid = payload["sim_id"]
                elif m["name"] == "clone_simulation":
                    self.cand_sid = payload["sim_id"]
                break
        s = self.step
        self.step += 1
        if s == 0:
            return LLMResponse(
                content="Creating baseline UMa simulation.",
                tool_calls=[
                    {
                        "id": "c0",
                        "type": "function",
                        "function": {
                            "name": "create_simulation",
                            "arguments": json.dumps(
                                {
                                    "scenario_model": "ITU_R_M2135_UMa",
                                    "ue_distribution": "uniform",
                                    "link_direction": "downlink",
                                }
                            ),
                        },
                    }
                ],
            )
        if s == 1:
            return LLMResponse(
                content="Running baseline.",
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "run_simulation", "arguments": json.dumps({"sim_id": self.base_sid})}}
                ],
            )
        if s == 2:
            # Deliberately try an unsafe mutation (65 dBm) AND clone.
            return LLMResponse(
                content="Cloning baseline; testing safety guard on out-of-bounds Tx power.",
                tool_calls=[
                    {
                        "id": "c2a",
                        "type": "function",
                        "function": {
                            "name": "set_engineering_parameter",
                            "arguments": json.dumps(
                                {"sim_id": self.base_sid, "parameter": "BS_tx_power_max_dBm", "value": 65.0, "cells": ["cell_0"]}
                            ),
                        },
                    },
                    {"id": "c2b", "type": "function", "function": {"name": "clone_simulation", "arguments": json.dumps({"source_sim_id": self.base_sid})}},
                ],
            )
        if s == 3:
            # Apply a degrading change (turn cell_0 off) to trigger rollback recommendation.
            return LLMResponse(
                content="Testing cell_0 shutdown to check rollback guard.",
                tool_calls=[
                    {
                        "id": "c3a",
                        "type": "function",
                        "function": {
                            "name": "set_engineering_parameter",
                            "arguments": json.dumps(
                                {"sim_id": self.cand_sid, "parameter": "BS_tx_power_max_dBm", "value": -999.0, "cells": ["cell_0"]}
                            ),
                        },
                    },
                    {"id": "c3b", "type": "function", "function": {"name": "run_simulation", "arguments": json.dumps({"sim_id": self.cand_sid})}},
                ],
            )
        if s == 4:
            return LLMResponse(
                content="Candidate degraded throughput; rolling back to baseline.",
                tool_calls=[
                    {"id": "c4", "type": "function", "function": {"name": "rollback_to_best", "arguments": json.dumps({"reason": "throughput dropped"})}}
                ],
            )
        return LLMResponse(content=f"Rolled back to verified baseline {self.base_sid}.", tool_calls=[])


def test_agent_safety_block_and_rollback():
    server = MockGiuliaServer(seed=5, num_sites=7, isd_m=400.0, ues_per_ep=30)
    client = GiuliaClient(api_key="mock", transport=server.transport)
    agent = RANAgent(
        llm=_SafetyAndRollbackTestLLM(),
        giulia=client,
        max_simulations=3,
        score_fn=lambda s: float(s.get("mean_cell_throughput_Mbps") or 0.0),
    )
    res = agent.solve("TEST_RB", "Optimize throughput safely.")
    assert res.trace.safety_blocks == 1
    assert res.trace.rollbacks == 1
    assert res.best_sim_id is not None
    assert "Rolled back" in res.answer


def test_20_task_benchmark_smart_beats_naive():
    report = run_benchmark()
    assert report["task_count"] == 20
    smart = report["agents"]["physics_plan_verify_rollback"]
    naive = report["agents"]["naive_single_shot"]
    assert smart["pass_count"] == 20
    assert smart["total_violations"] == 0
    assert smart["pass_rate_pct"] > naive["pass_rate_pct"]
    assert smart["mean_delta_cell_tput_Mbps"] > naive["mean_delta_cell_tput_Mbps"]
    assert smart["mean_energy_saved_W"] > naive["mean_energy_saved_W"]
