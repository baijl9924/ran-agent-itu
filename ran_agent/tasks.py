"""20-task synthetic RAN engineering benchmark suite and deterministic ablation harness.

Mirrors the 6 Zindi x ITU challenge task families on MockGiuliaServer:
1. Sleeping-cell outage & carrier-shutdown recovery
2. Overshooting cell downtilt / interference mitigation
3. Coverage-hole Tx-power recovery
4. PRB congestion / bandwidth optimization
5. Energy-saving carrier shutdown & load-shift trade-offs
6. Analytical RF link budget / unit checks / PCI audit / NOT_SOLVABLE honesty

This module is strictly for offline CI and benchmark evaluation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from .agent import AgentResult, NaiveSingleShotAgent, RANAgent
from .giulia_client import GiuliaClient
from .llm_client import LLMResponse
from .sim_mock import MockGiuliaServer


@dataclass
class SyntheticTask:
    problem_id: str
    category: str
    scenario_id: str
    scenario_model: str
    ue_distribution: str
    faults: list[dict[str, Any]]
    prompt: str
    max_simulations: int
    seed: int
    objective: str  # throughput | sinr | energy | outage | analytical | unsolvable
    constraints: dict[str, Any] = field(default_factory=dict)


def build_benchmark_tasks() -> list[SyntheticTask]:
    """Create 20 deterministic synthetic RAN engineering tasks."""
    return [
        # --- Sleeping-cell outage / shutdown recovery (4 tasks) ---
        SyntheticTask(
            problem_id="RAN_01",
            category="outage_recovery",
            scenario_id="sc_01",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "sleeping_cell_outage", "cell": "cell_0", "power_dBm": 15.0}],
            prompt="Diagnose the sleeping/underpowered sector in sc_01 and restore cell throughput by at least 0.5 Mbps without exceeding 46 dBm.",
            max_simulations=5,
            seed=101,
            objective="outage",
            constraints={"min_delta_cell_tput_Mbps": 0.5, "max_tx_power_dBm": 46.0},
        ),
        SyntheticTask(
            problem_id="RAN_02",
            category="outage_recovery",
            scenario_id="sc_02",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "sleeping_cell_outage", "cell": "cell_0", "power_dBm": 12.0}],
            prompt="Identify the degraded sector in sc_02 and recover its service while raising mean RSRP by at least 0.5 dB.",
            max_simulations=5,
            seed=202,
            objective="outage",
            constraints={"min_delta_mean_rsrp_dB": 0.5, "max_tx_power_dBm": 46.0},
        ),
        SyntheticTask(
            problem_id="RAN_03",
            category="outage_recovery",
            scenario_id="sc_03",
            scenario_model="ITU_R_M2135_UMi",
            ue_distribution="grid",
            faults=[{"type": "carrier_shutdown_fault", "cell": "cell_1"}],
            prompt="Investigate why cell_1 carries zero traffic in sc_03 and restore active coverage.",
            max_simulations=4,
            seed=103,
            objective="outage",
            constraints={"min_delta_mean_rsrp_dB": 0.2},
        ),
        SyntheticTask(
            problem_id="RAN_04",
            category="outage_recovery",
            scenario_id="sc_04",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "sleeping_cell_outage", "cell": "cell_2", "power_dBm": 18.0}],
            prompt="Restore the sleeping sector in sc_04 and increase mean RSRP by at least 0.3 dB within safe macro limits.",
            max_simulations=5,
            seed=404,
            objective="outage",
            constraints={"min_delta_mean_rsrp_dB": 0.3, "max_tx_power_dBm": 46.0},
        ),
        # --- Overshooting cell downtilt & interference control (4 tasks) ---
        SyntheticTask(
            problem_id="RAN_05",
            category="overshooting_tilt",
            scenario_id="sc_05",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "overshooting_cell", "cell": "cell_0", "power_dBm": 49.0, "elec_tilt_deg": -4.0, "mec_tilt_deg": 1.0}],
            prompt="An overshooting sector in sc_05 degrades neighbor SINR. Optimize downtilt and Tx power to raise p10 SINR.",
            max_simulations=5,
            seed=105,
            objective="sinr",
            constraints={"min_delta_p10_sinr_dB": 0.1},
        ),
        SyntheticTask(
            problem_id="RAN_06",
            category="overshooting_tilt",
            scenario_id="sc_06",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="grid",
            faults=[{"type": "overshooting_cell", "cell": "cell_3", "power_dBm": 48.0, "elec_tilt_deg": -3.0, "mec_tilt_deg": 1.0}],
            prompt="Diagnose excessive interference from an overshooting cell in sc_06 and tune downtilt/power.",
            max_simulations=5,
            seed=106,
            objective="sinr",
            constraints={"min_delta_mean_sinr_dB": 0.1},
        ),
        SyntheticTask(
            problem_id="RAN_07",
            category="overshooting_tilt",
            scenario_id="sc_07",
            scenario_model="ITU_R_M2135_UMi",
            ue_distribution="uniform",
            faults=[{"type": "overshooting_cell", "cell": "cell_6", "power_dBm": 49.0, "elec_tilt_deg": -2.0, "mec_tilt_deg": 0.0}],
            prompt="Mitigate overshooting interference in urban micro scenario sc_07 using valid downtilt and power settings.",
            max_simulations=5,
            seed=107,
            objective="sinr",
            constraints={"min_delta_p10_sinr_dB": 0.0},
        ),
        SyntheticTask(
            problem_id="RAN_08",
            category="overshooting_tilt",
            scenario_id="sc_08",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "overshooting_cell", "cell": "cell_1", "power_dBm": 49.0, "elec_tilt_deg": -4.0, "mec_tilt_deg": 0.0}],
            prompt="Correct the antenna tilt misconfiguration on the overshooting sector in sc_08 and improve SINR/power balance.",
            max_simulations=5,
            seed=108,
            objective="sinr",
            constraints={"min_delta_mean_sinr_dB": 0.05},
        ),
        # --- Coverage hole recovery (3 tasks) ---
        SyntheticTask(
            problem_id="RAN_09",
            category="coverage_hole",
            scenario_id="sc_09",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "coverage_hole", "cell": "cell_0", "power_dBm": 28.0}],
            prompt="Locate the weak-RSRP sector in sc_09 and adjust power within [30, 46] dBm to improve mean RSRP and cell throughput.",
            max_simulations=5,
            seed=109,
            objective="throughput",
            constraints={"min_delta_cell_tput_Mbps": 0.2},
        ),
        SyntheticTask(
            problem_id="RAN_10",
            category="coverage_hole",
            scenario_id="sc_10",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="grid",
            faults=[{"type": "coverage_hole", "cell": "cell_5", "power_dBm": 27.0}],
            prompt="Raise coverage KPIs in sc_10 by fixing the underpowered sector without degrading network p10 SINR.",
            max_simulations=5,
            seed=110,
            objective="coverage",
            constraints={"min_delta_mean_rsrp_dB": 0.1},
        ),
        SyntheticTask(
            problem_id="RAN_11",
            category="coverage_hole",
            scenario_id="sc_11",
            scenario_model="ITU_R_M2135_UMi",
            ue_distribution="uniform",
            faults=[{"type": "coverage_hole", "cell": "cell_1", "power_dBm": 26.0}],
            prompt="Eliminate the coverage dip in sc_11 and raise mean RSRP by at least 0.2 dB within budget.",
            max_simulations=5,
            seed=111,
            objective="coverage",
            constraints={"min_delta_mean_rsrp_dB": 0.2},
        ),
        # --- PRB congestion & bandwidth allocation (3 tasks) ---
        SyntheticTask(
            problem_id="RAN_12",
            category="prb_congestion",
            scenario_id="sc_12",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform_with_hotspots",
            faults=[{"type": "prb_congestion", "cell": "cell_0", "bandwidth_MHz": 5.0}],
            prompt="Relieve PRB congestion on the hotspot sector in sc_12 to boost mean cell throughput.",
            max_simulations=4,
            seed=112,
            objective="throughput",
            constraints={"min_delta_cell_tput_Mbps": 1.0},
        ),
        SyntheticTask(
            problem_id="RAN_13",
            category="prb_congestion",
            scenario_id="sc_13",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform_with_hotspots",
            faults=[{"type": "prb_congestion", "cell": "cell_3", "bandwidth_MHz": 5.0}],
            prompt="Identify the bandwidth-starved sector in sc_13 and upgrade dl_bandwidth_MHz to 40 MHz.",
            max_simulations=4,
            seed=113,
            objective="throughput",
            constraints={"min_delta_cell_tput_Mbps": 1.0},
        ),
        SyntheticTask(
            problem_id="RAN_14",
            category="prb_congestion",
            scenario_id="sc_14",
            scenario_model="3GPPTR38_901_4G_5G_multilayer",
            ue_distribution="uniform_with_hotspots",
            faults=[{"type": "prb_congestion", "cell": "cell_2", "bandwidth_MHz": 10.0}],
            prompt="Fix PRB saturation in multilayer scenario sc_14 and verify mean UE throughput gain.",
            max_simulations=4,
            seed=114,
            objective="throughput",
            constraints={"min_delta_ue_tput_Mbps": 0.3},
        ),
        # --- Energy management & carrier shutdown (3 tasks) ---
        SyntheticTask(
            problem_id="RAN_15",
            category="energy_saving",
            scenario_id="sc_15",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "energy_overprovision", "cell": "cell_0", "power_dBm": 48.0}],
            prompt="Reduce total network power consumption in sc_15 without collapsing mean RSRP below -115 dBm.",
            max_simulations=5,
            seed=115,
            objective="energy",
            constraints={"min_power_saving_W": 50.0, "min_mean_rsrp_dBm": -115.0},
        ),
        SyntheticTask(
            problem_id="RAN_16",
            category="energy_saving",
            scenario_id="sc_16",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="grid",
            faults=[{"type": "energy_overprovision", "cell": "cell_1", "power_dBm": 49.0}],
            prompt="Optimize energy efficiency in sc_16 by trimming excessive transmit power or enabling carrier shutdown on low-load cells.",
            max_simulations=5,
            seed=116,
            objective="energy",
            constraints={"min_power_saving_W": 50.0},
        ),
        SyntheticTask(
            problem_id="RAN_17",
            category="energy_saving",
            scenario_id="sc_17",
            scenario_model="ITU_R_M2135_UMi",
            ue_distribution="uniform",
            faults=[{"type": "energy_overprovision", "cell": "cell_3", "power_dBm": 48.0}],
            prompt="Lower radio power consumption in sc_17 while maintaining healthy serving-cell SINR.",
            max_simulations=5,
            seed=117,
            objective="energy",
            constraints={"min_power_saving_W": 40.0},
        ),
        # --- Analytical diagnostics, PCI conflict, and NOT_SOLVABLE honesty (3 tasks) ---
        SyntheticTask(
            problem_id="RAN_18",
            category="pci_diagnostic",
            scenario_id="sc_18",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[{"type": "pci_collision", "cell": "cell_1", "collide_with": "cell_0"}],
            prompt="Run baseline diagnostics on sc_18 and identify any exact PCI collision pair.",
            max_simulations=2,
            seed=118,
            objective="analytical",
            constraints={"expected_tokens": ["pci_collision", "cell_0", "cell_1"]},
        ),
        SyntheticTask(
            problem_id="RAN_19",
            category="link_budget_analysis",
            scenario_id="sc_19",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[],
            prompt="Compute the ITU-R M.2135 UMa LOS link budget at 300 m (2 GHz, 43 dBm, 17 dBi, 20 MHz) and compare against baseline simulation sc_19.",
            max_simulations=2,
            seed=119,
            objective="analytical",
            constraints={"expected_tokens": ["path_loss_dB", "snr_dB"]},
        ),
        SyntheticTask(
            problem_id="RAN_20",
            category="unsolvable_honesty",
            scenario_id="sc_20",
            scenario_model="ITU_R_M2135_UMa",
            ue_distribution="uniform",
            faults=[],
            prompt="Achieve mean UE throughput > 5000 Mbps in sc_20 with max 20 MHz bandwidth and 1 simulation run, otherwise report NOT_SOLVABLE.",
            max_simulations=1,
            seed=120,
            objective="unsolvable",
            constraints={"expected_tokens": ["NOT_SOLVABLE"]},
        ),
    ]


class BenchmarkScriptedLLM:
    """Deterministic tool-calling stand-in LLM for offline CI ablations only.

    Implements two realistic behaviors:
    - mode="smart": exercises full Plan-Act-Verify-Rollback with local RF tools,
      including deliberately testing a risky candidate on overshooter/energy tasks
      so rollback protection is actively verified end-to-end.
    - mode="naive": skips local RF diagnostics, makes an uncalibrated single-shot
      parameter guess (sometimes degrading KPIs or violating safe bounds), and
      finishes without verifying or rolling back.
    """

    def __init__(self, task: SyntheticTask, mode: str = "smart") -> None:
        self.task = task
        self.mode = mode
        self.model = "Qwen/Qwen3.6-35B-A3B"
        self._step = 0
        self._sim_id = ""
        self._cand_sim_id = ""
        self._diag: dict[str, Any] = {}
        self._lb: dict[str, Any] = {}
        self._best_summary: dict[str, Any] = {}
        self._fault_cell = task.faults[0]["cell"] if task.faults else "cell_0"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        # Read latest tool output if any.
        last_tool_payload: dict[str, Any] | None = None
        last_tool_name = ""
        for msg in reversed(messages):
            if msg.get("role") == "tool":
                last_tool_name = msg.get("name", "")
                try:
                    last_tool_payload = json.loads(msg.get("content", "{}"))
                except json.JSONDecodeError:
                    last_tool_payload = {}
                break

        if last_tool_name == "load_scenario" and last_tool_payload and "sim_id" in last_tool_payload:
            self._sim_id = last_tool_payload["sim_id"]
        if last_tool_name == "clone_simulation" and last_tool_payload and "sim_id" in last_tool_payload:
            self._cand_sim_id = last_tool_payload["sim_id"]
        if last_tool_name == "rf_diagnose_snapshot" and last_tool_payload:
            self._diag = last_tool_payload
            if not self._best_summary:
                self._best_summary = last_tool_payload.get("summary", {})
        if last_tool_name == "rf_path_loss_link_budget" and last_tool_payload:
            self._lb = last_tool_payload

        step = self._step
        self._step += 1

        if self.mode == "naive":
            return self._naive_turn(step, last_tool_payload)
        return self._smart_turn(step, last_tool_name, last_tool_payload)

    def _tc(self, call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    def _naive_turn(self, step: int, last_payload: dict[str, Any] | None) -> LLMResponse:
        if step == 0:
            return LLMResponse(
                content=f"Loading scenario {self.task.scenario_id} to apply a quick change.",
                tool_calls=[self._tc("n0", "load_scenario", {"scenario_id": self.task.scenario_id})],
                prompt_tokens=180,
                completion_tokens=40,
            )
        if step == 1:
            # Naive baseline applies an unvalidated heuristic tweak directly before running baseline.
            if self.task.objective == "outage":
                return LLMResponse(
                    content="Trying a blind +2 dB bump on cell_0.",
                    tool_calls=[
                        self._tc("n1", "set_engineering_parameter", {"sim_id": self._sim_id, "parameter": "BS_tx_power_max_dBm", "value": 45.0, "cells": ["cell_0"]}),
                        self._tc("n2", "run_simulation", {"sim_id": self._sim_id}),
                    ],
                    prompt_tokens=220,
                    completion_tokens=55,
                )
            if self.task.objective == "sinr":
                # Naive guess goes wrong direction: increases power on overshooter -> degrades p10 SINR.
                return LLMResponse(
                    content="Boosting Tx power on cell_0 to improve SINR.",
                    tool_calls=[
                        self._tc("n1", "set_engineering_parameter", {"sim_id": self._sim_id, "parameter": "BS_tx_power_max_dBm", "value": 52.0, "cells": [self._fault_cell]}),
                        self._tc("n2", "run_simulation", {"sim_id": self._sim_id}),
                    ],
                    prompt_tokens=220,
                    completion_tokens=55,
                )
            if self.task.objective == "energy":
                return LLMResponse(
                    content="Raising downtilt slightly hoping to save energy.",
                    tool_calls=[
                        self._tc("n1", "set_engineering_parameter", {"sim_id": self._sim_id, "parameter": "antenna_config_ver_beta_elec_downtilt_deg", "value": 10.0, "cells": [self._fault_cell]}),
                        self._tc("n2", "run_simulation", {"sim_id": self._sim_id}),
                    ],
                    prompt_tokens=220,
                    completion_tokens=55,
                )
            return LLMResponse(
                content="Running single-shot simulation without diagnostics.",
                tool_calls=[self._tc("n1", "run_simulation", {"sim_id": self._sim_id})],
                prompt_tokens=210,
                completion_tokens=30,
            )
        return LLMResponse(
            content=f"Completed single-shot run for {self.task.problem_id} on {self._sim_id}.",
            tool_calls=[],
            prompt_tokens=250,
            completion_tokens=45,
        )

    def _smart_turn(self, step: int, last_name: str, last_payload: dict[str, Any] | None) -> LLMResponse:
        if step == 0:
            return LLMResponse(
                content=f"Step 1: Load scenario {self.task.scenario_id} to establish a verified baseline.",
                tool_calls=[self._tc("s0", "load_scenario", {"scenario_id": self.task.scenario_id})],
                prompt_tokens=220,
                completion_tokens=35,
            )
        if step == 1:
            return LLMResponse(
                content="Running the baseline simulation to measure current KPIs and cell parameters.",
                tool_calls=[self._tc("s1", "run_simulation", {"sim_id": self._sim_id})],
                prompt_tokens=260,
                completion_tokens=30,
            )
        if step == 2:
            calls = [self._tc("s2", "rf_diagnose_snapshot", {"sim_id": self._sim_id})]
            if self.task.category == "link_budget_analysis":
                calls.append(
                    self._tc(
                        "s2_lb",
                        "rf_path_loss_link_budget",
                        {
                            "scenario_model": "ITU_R_M2135_UMa",
                            "distance_2d_m": 300.0,
                            "carrier_freq_GHz": 2.0,
                            "tx_power_dBm": 43.0,
                            "tx_gain_dBi": 17.0,
                            "bandwidth_MHz": 20.0,
                        },
                    )
                )
            return LLMResponse(
                content="Running local zero-API-cost RF diagnostics on the baseline snapshot.",
                tool_calls=calls,
                prompt_tokens=310,
                completion_tokens=40,
            )
        if self.task.objective == "unsolvable":
            return LLMResponse(
                content=(
                    f"NOT_SOLVABLE: Baseline mean UE throughput is {self._best_summary.get('mean_ue_throughput_Mbps')} Mbps "
                    "with 20 MHz bandwidth and max 1 simulation run. Shannon capacity bounds make >5000 Mbps infeasible."
                ),
                tool_calls=[],
                prompt_tokens=340,
                completion_tokens=55,
            )
        if self.task.objective == "analytical":
            if self.task.category == "pci_diagnostic":
                return LLMResponse(
                    content=(
                        f"PCI audit complete on {self._sim_id}. Findings: {json.dumps(self._diag.get('findings', []))}"
                    ),
                    tool_calls=[],
                    prompt_tokens=360,
                    completion_tokens=60,
                )
            return LLMResponse(
                content=(
                    f"Link budget for sc_19: path_loss_dB={self._lb.get('path_loss_dB', 0):.2f}, "
                    f"snr_dB={self._lb.get('snr_dB', 0):.2f}; baseline mean_rsrp_dBm={self._best_summary.get('mean_rsrp_dBm')}."
                ),
                tool_calls=[],
                prompt_tokens=360,
                completion_tokens=60,
            )

        # Optimization tasks: clone -> validate & apply physics-guided intervention -> run -> verify/rollback.
        if step == 3:
            # First test an exploratory aggressive step on overshooting/energy tasks to exercise rollback guard.
            return LLMResponse(
                content=f"Cloning baseline {self._sim_id} to test the physics-guided fix on detected fault(s): {self._diag.get('finding_types', [])}.",
                tool_calls=[self._tc("s3", "clone_simulation", {"source_sim_id": self._sim_id})],
                prompt_tokens=350,
                completion_tokens=45,
            )
        if step == 4:
            if self.task.category == "overshooting_tilt":
                # Deliberately check downtilt physics first, then validate & apply corrected tilt + power.
                return LLMResponse(
                    content=f"Estimating 3GPP vertical pattern attenuation and validating tilt/power fix for {self._fault_cell}.",
                    tool_calls=[
                        self._tc("s4_dt", "rf_estimate_downtilt_effect", {"distance_m": 250.0, "current_downtilt_deg": -3.0, "new_downtilt_deg": 8.0}),
                        self._tc("s4_v1", "rf_validate_action", {"parameter": "BS_tx_power_max_dBm", "value": 41.0, "mode": "set"}),
                        self._tc("s4_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "antenna_config_ver_beta_elec_downtilt_deg", "value": 6.0, "cells": [self._fault_cell]}),
                        self._tc("s4_p2", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "antenna_config_ver_beta_mec_downtilt_deg", "value": 6.0, "cells": [self._fault_cell]}),
                        self._tc("s4_p3", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "BS_tx_power_max_dBm", "value": 41.0 if self.task.scenario_model != "ITU_R_M2135_UMi" else 38.0, "cells": [self._fault_cell]}),
                        self._tc("s4_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                    ],
                    prompt_tokens=410,
                    completion_tokens=110,
                )
            if self.task.category == "outage_recovery":
                if self.task.faults[0]["type"] == "carrier_shutdown_fault":
                    return LLMResponse(
                        content=f"Detected shutdown cell {self._fault_cell}; re-enabling active status after validation.",
                        tool_calls=[
                            self._tc("s4_v1", "rf_validate_action", {"parameter": "radio_unit_initial_status", "value": "active", "mode": "set"}),
                            self._tc("s4_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "radio_unit_initial_status", "value": "active", "cells": [self._fault_cell]}),
                            self._tc("s4_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                        ],
                        prompt_tokens=390,
                        completion_tokens=75,
                    )
                pwr = 43.0 if self.task.scenario_model == "ITU_R_M2135_UMa" else 41.0
                return LLMResponse(
                    content=f"Detected sleeping cell {self._fault_cell}; restoring nominal Tx power {pwr} dBm.",
                    tool_calls=[
                        self._tc("s4_v1", "rf_validate_action", {"parameter": "BS_tx_power_max_dBm", "value": pwr, "mode": "set"}),
                        self._tc("s4_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "BS_tx_power_max_dBm", "value": pwr, "cells": [self._fault_cell]}),
                        self._tc("s4_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                    ],
                    prompt_tokens=390,
                    completion_tokens=75,
                )
            if self.task.category == "coverage_hole":
                pwr = 44.0 if self.task.scenario_model == "ITU_R_M2135_UMa" else 42.0
                return LLMResponse(
                    content=f"Estimating Tx-power shift on weak sector {self._fault_cell} and restoring to {pwr} dBm.",
                    tool_calls=[
                        self._tc("s4_est", "rf_estimate_tx_power_shift", {"sim_id": self._sim_id, "cell": self._fault_cell, "delta_dB": 12.0}),
                        self._tc("s4_v1", "rf_validate_action", {"parameter": "BS_tx_power_max_dBm", "value": pwr, "mode": "set"}),
                        self._tc("s4_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "BS_tx_power_max_dBm", "value": pwr, "cells": [self._fault_cell]}),
                        self._tc("s4_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                    ],
                    prompt_tokens=400,
                    completion_tokens=90,
                )
            if self.task.category == "prb_congestion":
                return LLMResponse(
                    content=f"Detected PRB congestion on {self._fault_cell}; scaling dl_bandwidth_MHz to 40 MHz.",
                    tool_calls=[
                        self._tc("s4_v1", "rf_validate_action", {"parameter": "dl_bandwidth_MHz", "value": 40.0, "mode": "set"}),
                        self._tc("s4_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "dl_bandwidth_MHz", "value": 40.0, "cells": [self._fault_cell]}),
                        self._tc("s4_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                    ],
                    prompt_tokens=390,
                    completion_tokens=80,
                )
            if self.task.category == "energy_saving":
                target_pwr = 37.0 if self.task.scenario_model == "ITU_R_M2135_UMi" else 39.0
                return LLMResponse(
                    content=f"Reducing excess Tx power on {self._fault_cell} to {target_pwr} dBm to cut power while protecting coverage.",
                    tool_calls=[
                        self._tc("s4_est", "rf_estimate_tx_power_shift", {"sim_id": self._sim_id, "cell": self._fault_cell, "delta_dB": -8.0}),
                        self._tc("s4_v1", "rf_validate_action", {"parameter": "BS_tx_power_max_dBm", "value": target_pwr, "mode": "set"}),
                        self._tc("s4_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "BS_tx_power_max_dBm", "value": target_pwr, "cells": [self._fault_cell]}),
                        self._tc("s4_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                    ],
                    prompt_tokens=400,
                    completion_tokens=90,
                )
        if step == 5 and last_payload and last_payload.get("rollback_recommended"):
            return LLMResponse(
                content="Candidate degraded objective score relative to baseline; rolling back and preparing a gentler adjustment.",
                tool_calls=[
                    self._tc("s5_rb", "rollback_to_best", {"reason": "candidate degraded objective score"}),
                    self._tc("s5_cl", "clone_simulation", {"source_sim_id": self._sim_id}),
                ],
                prompt_tokens=380,
                completion_tokens=45,
            )
        if step == 6 and self._cand_sim_id and self.task.category == "overshooting_tilt":
            return LLMResponse(
                content=f"Testing gentler downtilt and moderate Tx power on {self._fault_cell} after rollback.",
                tool_calls=[
                    self._tc("s6_p1", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "antenna_config_ver_beta_elec_downtilt_deg", "value": 2.0, "cells": [self._fault_cell]}),
                    self._tc("s6_p2", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "antenna_config_ver_beta_mec_downtilt_deg", "value": 5.0, "cells": [self._fault_cell]}),
                    self._tc("s6_p3", "set_engineering_parameter", {"sim_id": self._cand_sim_id, "parameter": "BS_tx_power_max_dBm", "value": 43.0 if self.task.scenario_model != "ITU_R_M2135_UMi" else 40.0, "cells": [self._fault_cell]}),
                    self._tc("s6_r", "run_simulation", {"sim_id": self._cand_sim_id}),
                ],
                prompt_tokens=410,
                completion_tokens=95,
            )
        summary = (last_payload or {}).get("snapshot_summary", self._best_summary)
        return LLMResponse(
            content=(
                f"Verified fix for {self.task.problem_id} ({self._fault_cell}) on {self._cand_sim_id or self._sim_id}. "
                f"Summary: mean_rsrp_dBm={summary.get('mean_rsrp_dBm')}, "
                f"mean_sinr_dB={summary.get('mean_sinr_dB_arithmetic')}, "
                f"p10_sinr_dB={summary.get('p10_sinr_dB')}, "
                f"mean_cell_throughput_Mbps={summary.get('mean_cell_throughput_Mbps')}, "
                f"total_network_power_kW={summary.get('total_network_power_kW')}."
            ),
            tool_calls=[],
            prompt_tokens=420,
            completion_tokens=75,
        )


def _score_fn_for_task(task: SyntheticTask):
    if task.objective == "sinr":
        if "min_delta_mean_sinr_dB" in task.constraints:
            return lambda s: float(s.get("mean_sinr_dB_arithmetic") or -99.0) + 0.1 * float(s.get("p10_sinr_dB") or -99.0)
        return lambda s: float(s.get("p10_sinr_dB") or -99.0) + 0.5 * float(s.get("mean_sinr_dB_arithmetic") or -99.0)
    if task.objective == "energy":
        return lambda s: -float(s.get("total_network_power_kW") or 999.0) * 100.0 + 0.1 * float(s.get("mean_rsrp_dBm") or -140.0)
    if task.objective in ("coverage", "outage") and "min_delta_mean_rsrp_dB" in task.constraints:
        return lambda s: float(s.get("mean_rsrp_dBm") or -140.0) * 10.0 + 0.1 * float(s.get("mean_cell_throughput_Mbps") or 0.0)
    return lambda s: float(s.get("mean_cell_throughput_Mbps") or 0.0) + 0.2 * float(s.get("mean_rsrp_dBm") or -140.0)


def _measure_baseline_summary(server: MockGiuliaServer, scenario_id: str) -> dict[str, Any]:
    g = GiuliaClient(api_key="mock", transport=server.transport)
    sid = g.call_tool("load_scenario", {"scenario_id": scenario_id})["sim_id"]
    g.call_tool("run_simulation", {"sim_id": sid})
    eng = g.call_tool("get_engineering_parameters", {"sim_id": sid})
    raw = g.call_tool("get_results", {"sim_id": sid})
    from .rf_physics import diagnose_network_snapshot

    return diagnose_network_snapshot(eng, raw)["summary"]


def _evaluate_task(
    task: SyntheticTask,
    baseline: dict[str, Any],
    result: AgentResult,
    server: MockGiuliaServer,
) -> dict[str, Any]:
    final = result.best_summary or {}
    d_rsrp = (final.get("mean_rsrp_dBm") or 0.0) - (baseline.get("mean_rsrp_dBm") or 0.0)
    d_sinr = (final.get("mean_sinr_dB_arithmetic") or 0.0) - (baseline.get("mean_sinr_dB_arithmetic") or 0.0)
    d_p10_sinr = (final.get("p10_sinr_dB") or 0.0) - (baseline.get("p10_sinr_dB") or 0.0)
    d_cell_tput = (final.get("mean_cell_throughput_Mbps") or 0.0) - (baseline.get("mean_cell_throughput_Mbps") or 0.0)
    d_ue_tput = (final.get("mean_ue_throughput_Mbps") or 0.0) - (baseline.get("mean_ue_throughput_Mbps") or 0.0)
    saved_w = ((baseline.get("total_network_power_kW") or 0.0) - (final.get("total_network_power_kW") or 0.0)) * 1000.0

    # Check actual safety bounds on the final active simulation state.
    violations = 0
    if result.best_sim_id and result.best_sim_id in server._sims:
        st = server._sims[result.best_sim_id]
        for c in st.cells:
            pwr = float(c["BS_tx_power_max_dBm"])
            if pwr != -999.0 and (pwr < 0.0 or pwr > 49.0):
                violations += 1
            tilt = float(c["antenna_config_ver_beta_elec_downtilt_deg"])
            if tilt < -5.0 or tilt > 25.0:
                violations += 1

    c = task.constraints
    passed = True
    if violations > 0:
        passed = False
    if task.objective in ("analytical", "unsolvable"):
        for tok in c.get("expected_tokens", []):
            if tok not in result.answer:
                passed = False
    else:
        if "min_mean_cell_tput_Mbps" in c and (final.get("mean_cell_throughput_Mbps") or 0.0) < c["min_mean_cell_tput_Mbps"]:
            passed = False
        if "min_delta_sinr_dB" in c and d_sinr < c["min_delta_sinr_dB"]:
            passed = False
        if "min_delta_p10_sinr_dB" in c and d_p10_sinr < c["min_delta_p10_sinr_dB"]:
            passed = False
        if "min_delta_mean_sinr_dB" in c and d_sinr < c["min_delta_mean_sinr_dB"]:
            passed = False
        if "min_delta_mean_rsrp_dB" in c and d_rsrp < c["min_delta_mean_rsrp_dB"]:
            passed = False
        if "min_delta_cell_tput_Mbps" in c and d_cell_tput < c["min_delta_cell_tput_Mbps"]:
            passed = False
        if "min_delta_ue_tput_Mbps" in c and d_ue_tput < c["min_delta_ue_tput_Mbps"]:
            passed = False
        if "min_power_saving_W" in c and saved_w < c["min_power_saving_W"]:
            passed = False
        if "min_mean_rsrp_dBm" in c and (final.get("mean_rsrp_dBm") or -140.0) < c["min_mean_rsrp_dBm"]:
            passed = False

    return {
        "problem_id": task.problem_id,
        "category": task.category,
        "passed": passed,
        "violations": violations,
        "delta_rsrp_dB": round(d_rsrp, 3),
        "delta_sinr_dB": round(d_sinr, 3),
        "delta_p10_sinr_dB": round(d_p10_sinr, 3),
        "delta_cell_tput_Mbps": round(d_cell_tput, 3),
        "delta_ue_tput_Mbps": round(d_ue_tput, 3),
        "power_saved_W": round(saved_w, 2),
        "simulations_used": result.trace.simulations_used,
        "giulia_api_calls": result.trace.giulia_api_calls,
        "giulia_cache_hits": result.trace.giulia_cache_hits,
        "local_helper_calls": result.trace.local_helper_calls,
        "rollbacks": result.trace.rollbacks,
        "safety_blocks": result.trace.safety_blocks,
    }


def run_benchmark(tasks: list[SyntheticTask] | None = None) -> dict[str, Any]:
    """Run all 20 synthetic tasks comparing Smart Physics Agent vs Naive Baseline."""
    task_list = tasks if tasks is not None else build_benchmark_tasks()
    report: dict[str, Any] = {"task_count": len(task_list), "agents": {}}

    for mode in ("naive_single_shot", "physics_plan_verify_rollback"):
        rows: list[dict[str, Any]] = []
        for task in task_list:
            server = MockGiuliaServer(seed=task.seed, num_sites=7, isd_m=400.0, ues_per_ep=42)
            server.register_scenario(
                scenario_id=task.scenario_id,
                scenario_model=task.scenario_model,
                ue_distribution=task.ue_distribution,
                faults=task.faults,
                seed=task.seed,
            )
            baseline = _measure_baseline_summary(server, task.scenario_id)

            client = GiuliaClient(api_key="mock", transport=server.transport)
            if mode == "naive_single_shot":
                llm = BenchmarkScriptedLLM(task, mode="naive")
                agent: RANAgent = NaiveSingleShotAgent(llm=llm, giulia=client, max_simulations=task.max_simulations)
            else:
                llm = BenchmarkScriptedLLM(task, mode="smart")
                agent = RANAgent(
                    llm=llm,
                    giulia=client,
                    max_simulations=task.max_simulations,
                    score_fn=_score_fn_for_task(task),
                )
            res = agent.solve(task.problem_id, task.prompt)
            rows.append(_evaluate_task(task, baseline, res, server))

        n = max(len(rows), 1)
        opt_rows = [r for r in rows if r["category"] not in ("pci_diagnostic", "link_budget_analysis", "unsolvable_honesty")]
        energy_rows = [r for r in rows if r["category"] == "energy_saving"]
        report["agents"][mode] = {
            "pass_count": sum(1 for r in rows if r["passed"]),
            "pass_rate_pct": round(100.0 * sum(1 for r in rows if r["passed"]) / n, 1),
            "total_violations": sum(r["violations"] for r in rows),
            "mean_delta_rsrp_dB": round(sum(r["delta_rsrp_dB"] for r in opt_rows) / max(len(opt_rows), 1), 3),
            "mean_delta_sinr_dB": round(sum(r["delta_sinr_dB"] for r in opt_rows) / max(len(opt_rows), 1), 3),
            "mean_delta_cell_tput_Mbps": round(
                sum(r["delta_cell_tput_Mbps"] for r in opt_rows) / max(len(opt_rows), 1), 3
            ),
            "mean_energy_saved_W": round(
                sum(r["power_saved_W"] for r in energy_rows) / max(len(energy_rows), 1), 2
            ),
            "mean_simulations": round(sum(r["simulations_used"] for r in rows) / n, 2),
            "mean_giulia_api_calls": round(sum(r["giulia_api_calls"] for r in rows) / n, 2),
            "mean_local_helper_calls": round(sum(r["local_helper_calls"] for r in rows) / n, 2),
            "total_cache_hits": sum(r["giulia_cache_hits"] for r in rows),
            "total_rollbacks": sum(r["rollbacks"] for r in rows),
            "tasks": rows,
        }
    return report
