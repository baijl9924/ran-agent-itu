"""Plan-Act-Verify-Rollback autonomous RAN engineering agent harness.

Design principles aligned with Zindi x ITU FAQ (#37707, #37291, #37282, #37097):
- The required LLM (Qwen/Qwen3.6-35B-A3B) always interprets the task, selects
  experiments, evaluates observations, and emits the final answer.
- Local RF physics tools perform pure deterministic calculations strictly on
  current-task GiuliaAPI measurements (zero server tool-call cost, zero fitting).
- Strict schema validation and safe-bounds guards block invalid mutations before
  hitting GiuliaAPI.
- Immutable simulation snapshots and rollback tracking prevent degraded changes
  from overwriting the best verified configuration.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .giulia_client import GiuliaAPIError, GiuliaClient
from .llm_client import LLMResponse
from .rf_physics import (
    calc_units,
    diagnose_network_snapshot,
    estimate_downtilt_effect,
    estimate_tx_power_shift,
    link_budget,
    validate_action,
)
from .schemas import (
    DEFAULT_SEED,
    GIULIA_TOOL_NAMES,
    build_openai_tool_specs,
)
from .trace import TraceRecord

SYSTEM_PROMPT = """You are an autonomous 5G NR Radio Access Network (RAN) engineering agent operating the GiuliaAPI simulator.

Follow this disciplined workflow on every task:
1. Interpret the scenario, objective, constraints, simulation budget, and exact answer format from the problem statement.
2. Create or load the simulation once, inspect engineering parameters once, and run the baseline simulation. Fetch needed KPIs in a single batched get_results/get_aggregated_results call to minimize server API calls.
3. Before modifying parameters, call rf_diagnose_snapshot (local, zero API cost) on the baseline simulation. Use rf_calc_units, rf_path_loss_link_budget, rf_estimate_tx_power_shift, and rf_estimate_downtilt_effect to reason analytically in dB/W/Mbps without rounding mistakes.
4. Before every mutation, call rf_validate_action (or rely on safe-bounds checking). Always clone_simulation from the best verified sim_id before changing parameters because completed Giulia simulations are immutable.
5. Run the candidate simulation, inspect KPIs, and compare against your best verified snapshot. If a candidate degrades the target metric or violates any constraint, call rollback_to_best and adjust your next hypothesis.
6. Respect the simulation budget strictly. Only report numeric values directly observed from Giulia simulations in this task. If the objective cannot be satisfied or verified within the budget, explicitly answer NOT_SOLVABLE and explain why.

Keep explanations concise, factual, and grounded in measured KPIs."""


@dataclass
class SimulationSnapshot:
    sim_id: str
    label: str
    score: float | None
    summary: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResult:
    problem_id: str
    answer: str
    trace: TraceRecord
    best_sim_id: str | None
    best_summary: dict[str, Any]
    constraint_violations: int = 0
    error: str | None = None


ScoreFn = Callable[[dict[str, Any]], float]


class RANAgent:
    """Physics-tool-augmented Plan-Act-Verify-Rollback RAN engineering agent."""

    def __init__(
        self,
        llm: Any,
        giulia: GiuliaClient,
        max_simulations: int = 6,
        max_turns: int = 24,
        system_prompt: str = SYSTEM_PROMPT,
        use_local_helpers: bool = True,
        enable_rollback_guard: bool = True,
        enable_safety_guard: bool = True,
        seed: int = DEFAULT_SEED,
        score_fn: ScoreFn | None = None,
    ) -> None:
        self.llm = llm
        self.giulia = giulia
        self.max_simulations = max_simulations
        self.max_turns = max_turns
        self.system_prompt = system_prompt
        self.use_local_helpers = use_local_helpers
        self.enable_rollback_guard = enable_rollback_guard
        self.enable_safety_guard = enable_safety_guard
        self.seed = seed
        self.score_fn = score_fn
        self.tools = build_openai_tool_specs(include_local_helpers=use_local_helpers)
        self._tool_schemas = {t["function"]["name"]: t["function"]["parameters"] for t in self.tools}

    def solve(self, problem_id: str, prompt: str, scenario_hint: dict[str, Any] | None = None) -> AgentResult:
        """Solve a single RAN engineering task within budget and record a full trace."""
        model_name = getattr(self.llm, "model", "unknown-model")
        trace = TraceRecord(problem_id=problem_id, model=model_name, seed=self.seed, prompt=prompt)
        user_content = prompt
        if scenario_hint:
            user_content = f"{prompt}\n\nSimulation budget: max {self.max_simulations} simulation runs."
        else:
            user_content = f"{prompt}\n\nSimulation budget: max {self.max_simulations} simulation runs."

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]
        trace.add_message(messages[0])
        trace.add_message(messages[1])

        # Local working memory for current task only (zero cross-task leakage).
        sim_params: dict[str, dict[str, Any]] = {}
        sim_raw_results: dict[str, dict[str, Any]] = {}
        sim_carrier_cfg: dict[str, dict[str, Any]] = {}
        snapshots: dict[str, SimulationSnapshot] = {}
        best_sim_id: str | None = None
        active_ref_sim_id: str | None = None
        baseline_sim_id: str | None = None
        sims_used = 0
        final_answer = ""
        error_msg: str | None = None

        def _capture_snapshot(sim_id: str) -> SimulationSnapshot:
            if sim_id not in sim_params:
                try:
                    sim_params[sim_id] = self.giulia.call_tool("get_engineering_parameters", {"sim_id": sim_id})
                except GiuliaAPIError:
                    sim_params[sim_id] = {}
            if sim_id not in sim_raw_results:
                try:
                    sim_raw_results[sim_id] = self.giulia.call_tool("get_results", {"sim_id": sim_id})
                except GiuliaAPIError:
                    sim_raw_results[sim_id] = {}
            diag = diagnose_network_snapshot(sim_params.get(sim_id, {}), sim_raw_results.get(sim_id, {}))
            summary = diag["summary"]
            score = self.score_fn(summary) if self.score_fn is not None else None
            label = "baseline" if baseline_sim_id is None else f"candidate_{len(snapshots)}"
            snap = SimulationSnapshot(
                sim_id=sim_id,
                label=label,
                score=score,
                summary=summary,
                params=sim_params.get(sim_id, {}),
            )
            snapshots[sim_id] = snap
            return snap

        for _turn in range(self.max_turns):
            resp: LLMResponse = self.llm.chat(messages, tools=self.tools, tool_choice="auto")
            trace.prompt_tokens += resp.prompt_tokens
            trace.completion_tokens += resp.completion_tokens

            assistant_msg = resp.raw_message or {"role": "assistant", "content": resp.content}
            if resp.tool_calls and "tool_calls" not in assistant_msg:
                assistant_msg["tool_calls"] = resp.tool_calls
            messages.append(assistant_msg)
            trace.add_message(assistant_msg)

            if not resp.tool_calls:
                final_answer = resp.content.strip() or "NOT_SOLVABLE"
                break

            for tc in resp.tool_calls:
                tc_id = tc.get("id", f"call_{len(trace.events)}")
                fn = tc.get("function", {})
                name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")

                parsed_args, parse_err = _parse_tool_args(raw_args)
                if parse_err is not None:
                    tool_out: dict[str, Any] = {"error": f"Invalid JSON arguments: {parse_err}"}
                else:
                    schema_err = _validate_args_against_schema(name, parsed_args, self._tool_schemas)
                    if schema_err is not None:
                        tool_out = {"error": schema_err}
                    elif name in GIULIA_TOOL_NAMES:
                        # Enforce hard simulation budget before executing run_simulation.
                        if name == "run_simulation" and sims_used >= self.max_simulations:
                            tool_out = {
                                "error": (
                                    f"Simulation budget exhausted ({sims_used}/{self.max_simulations}). "
                                    "Conclude using verified snapshots or return NOT_SOLVABLE."
                                )
                            }
                            trace.log_event("budget_block", {"tool": name, "sims_used": sims_used})
                        else:
                            tool_out = self._dispatch_giulia(
                                name=name,
                                args=parsed_args,
                                trace=trace,
                                sim_params=sim_params,
                                sim_raw_results=sim_raw_results,
                                sim_carrier_cfg=sim_carrier_cfg,
                            )
                            if name == "run_simulation" and "error" not in tool_out:
                                sims_used += 1
                                run_sid = tool_out.get("sim_id") or parsed_args.get("sim_id") or ""
                                if run_sid:
                                    snap = _capture_snapshot(run_sid)
                                    if baseline_sim_id is None:
                                        baseline_sim_id = run_sid
                                        best_sim_id = run_sid
                                        active_ref_sim_id = run_sid
                                        trace.log_event(
                                            "snapshot_saved",
                                            {"sim_id": run_sid, "role": "baseline", "summary": snap.summary},
                                        )
                                    else:
                                        prev_best = snapshots.get(best_sim_id or "")
                                        degraded = (
                                            self.enable_rollback_guard
                                            and prev_best is not None
                                            and snap.score is not None
                                            and prev_best.score is not None
                                            and snap.score < prev_best.score
                                        )
                                        if degraded and prev_best is not None:
                                            tool_out["rollback_recommended"] = True
                                            tool_out["best_sim_id"] = prev_best.sim_id
                                            tool_out["candidate_score"] = round(snap.score or 0.0, 4)
                                            tool_out["best_score"] = round(prev_best.score or 0.0, 4)
                                            trace.log_event(
                                                "candidate_degraded",
                                                {
                                                    "candidate_sim_id": run_sid,
                                                    "best_sim_id": prev_best.sim_id,
                                                    "candidate_score": snap.score,
                                                    "best_score": prev_best.score,
                                                },
                                            )
                                        elif (
                                            prev_best is None
                                            or snap.score is None
                                            or prev_best.score is None
                                            or snap.score >= prev_best.score
                                        ):
                                            best_sim_id = run_sid
                                            active_ref_sim_id = run_sid
                                            trace.log_event(
                                                "snapshot_promoted",
                                                {"sim_id": run_sid, "score": snap.score, "summary": snap.summary},
                                            )
                                    tool_out["snapshot_summary"] = snap.summary
                    else:
                        tool_out, rolled_back = self._dispatch_local(
                            name=name,
                            args=parsed_args,
                            trace=trace,
                            sim_params=sim_params,
                            sim_raw_results=sim_raw_results,
                            best_sim_id=best_sim_id,
                            snapshots=snapshots,
                        )
                        if rolled_back and best_sim_id is not None:
                            active_ref_sim_id = best_sim_id

                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": name,
                    "content": json.dumps(tool_out, ensure_ascii=False),
                }
                messages.append(tool_msg)
                trace.add_message(tool_msg)
        else:
            error_msg = f"Reached max_turns={self.max_turns} without final assistant answer."
            final_answer = "NOT_SOLVABLE"

        trace.simulations_used = self.giulia.simulations_run
        trace.simulation_steps_used = self.giulia.simulation_steps_run
        trace.giulia_api_calls = self.giulia.server_calls
        trace.giulia_cache_hits = self.giulia.cache_hits
        trace.log_event(
            "task_complete",
            {
                "best_sim_id": best_sim_id,
                "active_ref_sim_id": active_ref_sim_id,
                "simulations_used": sims_used,
                "error": error_msg,
            },
        )
        trace.finalize(final_answer)

        best_summary = snapshots[best_sim_id].summary if best_sim_id and best_sim_id in snapshots else {}
        return AgentResult(
            problem_id=problem_id,
            answer=final_answer,
            trace=trace,
            best_sim_id=best_sim_id,
            best_summary=best_summary,
            constraint_violations=0,
            error=error_msg,
        )

    def _dispatch_giulia(
        self,
        name: str,
        args: dict[str, Any],
        trace: TraceRecord,
        sim_params: dict[str, dict[str, Any]],
        sim_raw_results: dict[str, dict[str, Any]],
        sim_carrier_cfg: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        # Pre-flight safety-bounds check before hitting GiuliaAPI.
        if self.enable_safety_guard:
            if name in ("set_engineering_parameter", "set_ue_parameter"):
                check = validate_action(
                    parameter=str(args.get("parameter", "")),
                    value=args.get("value"),
                    mode=str(args.get("mode", "set")),
                    current_value=None,
                )
                if not check["valid"]:
                    trace.safety_blocks += 1
                    trace.log_event("safety_block", {"tool": name, "args": args, "errors": check["errors"]})
                    return {"error": "Safety guard rejected action.", "validation": check}
            elif name == "set_carrier_management_config":
                for upd in args.get("updates", []):
                    sd_t = upd.get("carrier_shutdown_currentCell_usage_threshold")
                    wk_t = upd.get("carrier_wakeUp_pairedCell__currentCell_usage_threshold")
                    for field_name, val in upd.items():
                        if field_name == "cell":
                            continue
                        check = validate_action(field_name, val, mode="set")
                        if not check["valid"]:
                            trace.safety_blocks += 1
                            trace.log_event("safety_block", {"tool": name, "update": upd, "errors": check["errors"]})
                            return {"error": "Safety guard rejected carrier update.", "validation": check}
                    if sd_t is not None and wk_t is not None and float(sd_t) > float(wk_t):
                        trace.safety_blocks += 1
                        return {
                            "error": (
                                f"Safety guard rejected hysteresis inversion: shutdown threshold {sd_t} "
                                f"> wakeup threshold {wk_t}."
                            )
                        }

            # Reject direct edits on completed immutable simulations.
            if name in ("set_engineering_parameter", "set_carrier_management_config", "set_ue_parameter"):
                sid = args.get("sim_id")
                if sid and self.giulia.is_completed(sid):
                    trace.safety_blocks += 1
                    return {
                        "error": (
                            f"Simulation '{sid}' is completed and immutable. "
                            "Call clone_simulation first before modifying parameters."
                        )
                    }

        try:
            out = self.giulia.call_tool(name, args)
        except (GiuliaAPIError, ValueError) as exc:
            trace.log_event("giulia_error", {"tool": name, "error": str(exc)})
            return {"error": str(exc)}

        sid = out.get("sim_id") or args.get("sim_id")
        if name == "get_engineering_parameters" and sid and not args.get("parameters") and not args.get("cells"):
            sim_params[sid] = out
        elif name == "get_results" and sid and not args.get("kpis") and not args.get("cells") and not args.get("ues"):
            sim_raw_results[sid] = out
        elif name == "get_carrier_management_config" and sid:
            sim_carrier_cfg[sid] = out
        elif name in ("set_engineering_parameter", "set_carrier_management_config", "set_ue_parameter") and sid:
            sim_params.pop(sid, None)
            sim_raw_results.pop(sid, None)
        return out

    def _dispatch_local(
        self,
        name: str,
        args: dict[str, Any],
        trace: TraceRecord,
        sim_params: dict[str, dict[str, Any]],
        sim_raw_results: dict[str, dict[str, Any]],
        best_sim_id: str | None,
        snapshots: dict[str, SimulationSnapshot],
    ) -> tuple[dict[str, Any], bool]:
        trace.local_helper_calls += 1
        try:
            if name == "rf_diagnose_snapshot":
                sid = str(args["sim_id"])
                if sid not in sim_params:
                    sim_params[sid] = self.giulia.call_tool("get_engineering_parameters", {"sim_id": sid})
                if sid not in sim_raw_results:
                    sim_raw_results[sid] = self.giulia.call_tool("get_results", {"sim_id": sid})
                return (
                    diagnose_network_snapshot(
                        eng_params=sim_params[sid],
                        raw_results=sim_raw_results[sid],
                        min_rsrp_dBm=float(args.get("min_rsrp_dBm", -110.0)),
                        min_sinr_dB=float(args.get("min_sinr_dB", 0.0)),
                        target_rate_Mbps=float(args.get("target_rate_Mbps", 5.0)),
                    ),
                    False,
                )
            if name == "rf_estimate_tx_power_shift":
                sid = str(args["sim_id"])
                if sid not in sim_params:
                    sim_params[sid] = self.giulia.call_tool("get_engineering_parameters", {"sim_id": sid})
                if sid not in sim_raw_results:
                    sim_raw_results[sid] = self.giulia.call_tool("get_results", {"sim_id": sid})
                return (
                    estimate_tx_power_shift(
                        raw_results=sim_raw_results[sid],
                        eng_params=sim_params[sid],
                        target_cell=str(args["cell"]),
                        delta_dB=float(args["delta_dB"]),
                    ),
                    False,
                )
            if name == "rf_estimate_downtilt_effect":
                return (
                    estimate_downtilt_effect(
                        distance_m=float(args["distance_m"]),
                        current_downtilt_deg=float(args["current_downtilt_deg"]),
                        new_downtilt_deg=float(args["new_downtilt_deg"]),
                        bs_height_m=float(args.get("bs_height_m", 25.0)),
                        ue_height_m=float(args.get("ue_height_m", 1.5)),
                        theta_3dB_deg=float(args.get("theta_3dB_deg", 10.0)),
                        sla_v_dB=float(args.get("sla_v_dB", 30.0)),
                    ),
                    False,
                )
            if name == "rf_path_loss_link_budget":
                return (
                    link_budget(
                        scenario_model=str(args["scenario_model"]),
                        distance_2d_m=float(args["distance_2d_m"]),
                        carrier_freq_ghz=float(args.get("carrier_freq_GHz", 2.0)),
                        tx_power_dBm=float(args.get("tx_power_dBm", 43.0)),
                        tx_gain_dBi=float(args.get("tx_gain_dBi", 17.0)),
                        bandwidth_MHz=float(args.get("bandwidth_MHz", 20.0)),
                        noise_figure_dB=float(args.get("noise_figure_dB", 9.0)),
                        bs_height_m=float(args.get("bs_height_m", 25.0)),
                        ue_height_m=float(args.get("ue_height_m", 1.5)),
                        los=bool(args.get("los", True)),
                    ),
                    False,
                )
            if name == "rf_calc_units":
                return calc_units(str(args["operation"]), [float(x) for x in args["values"]]), False
            if name == "rf_validate_action":
                return (
                    validate_action(
                        parameter=str(args["parameter"]),
                        value=args["value"],
                        mode=str(args.get("mode", "set")),
                        current_value=args.get("current_value"),
                    ),
                    False,
                )
            if name == "rollback_to_best":
                trace.rollbacks += 1
                reason = str(args.get("reason", "candidate degraded KPIs"))
                best = snapshots.get(best_sim_id or "")
                trace.log_event("rollback", {"best_sim_id": best_sim_id, "reason": reason})
                return (
                    {
                        "rolled_back": True,
                        "best_sim_id": best_sim_id,
                        "best_summary": best.summary if best else {},
                        "reason": reason,
                    },
                    True,
                )
            return {"error": f"Unknown local helper tool: {name}"}, False
        except Exception as exc:
            return {"error": f"{name} failed: {exc}"}, False


class NaiveSingleShotAgent(RANAgent):
    """Baseline single-shot agent without local physics tools, guards, or rollback."""

    def __init__(self, llm: Any, giulia: GiuliaClient, max_simulations: int = 2, seed: int = DEFAULT_SEED) -> None:
        super().__init__(
            llm=llm,
            giulia=giulia,
            max_simulations=max_simulations,
            max_turns=8,
            system_prompt="Solve the radio network task directly using GiuliaAPI tools.",
            use_local_helpers=False,
            enable_rollback_guard=False,
            enable_safety_guard=False,
            seed=seed,
        )


def _parse_tool_args(raw_args: Any) -> tuple[dict[str, Any], str | None]:
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str):
        return {}, f"Expected JSON object string, got {type(raw_args).__name__}."
    try:
        parsed = json.loads(raw_args or "{}")
    except json.JSONDecodeError as exc:
        return {}, str(exc)
    if not isinstance(parsed, dict):
        return {}, "Tool arguments must decode to a JSON object."
    return parsed, None


def _validate_args_against_schema(
    tool_name: str,
    args: dict[str, Any],
    schemas: dict[str, dict[str, Any]],
) -> str | None:
    schema = schemas.get(tool_name)
    if schema is None:
        return f"Unknown or disabled tool: {tool_name}"
    required = schema.get("required", [])
    missing = [k for k in required if k not in args]
    if missing:
        return f"Missing required arguments for {tool_name}: {missing}"
    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = [k for k in args if k not in props]
        if extra:
            return f"Unexpected arguments for {tool_name}: {extra}"
    for key, val in args.items():
        spec = props.get(key, {})
        expected_type = spec.get("type")
        if expected_type and not _matches_json_type(val, expected_type):
            return f"Argument '{key}' for {tool_name} must be of type {expected_type}."
        if "enum" in spec and val not in spec["enum"]:
            return f"Argument '{key}' for {tool_name} must be one of {spec['enum']}, got {val!r}."
    return None


def _matches_json_type(value: Any, expected: str | list[str]) -> bool:
    if isinstance(expected, list):
        return any(_matches_json_type(value, t) for t in expected)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True
