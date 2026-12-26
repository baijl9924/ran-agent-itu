"""Exact GiuliaAPI tool, parameter, KPI, and safe-bounds constants.

Verified directly against https://www.giuliaapi.com/docs/ (tools, parameters,
kpis, api, workspaces) and Zindi competition rules for ai-agents-for-ran-challenge.
"""

from __future__ import annotations

from typing import Any

# Official service endpoints and mandatory model identifier.
GIULIA_ORIGIN = "https://platform.giuliaapi.com"
GIULIA_REST_BASE = f"{GIULIA_ORIGIN}/api"
GIULIA_MCP_URL = f"{GIULIA_ORIGIN}/mcp"
DEFAULT_BASE_MODEL = "Qwen/Qwen3.6-35B-A3B"
DEFAULT_SEED = 42

# Exact 15 GiuliaAPI tools.
GIULIA_TOOL_NAMES: tuple[str, ...] = (
    "create_simulation",
    "load_scenario",
    "list_simulations",
    "clone_simulation",
    "delete_simulation",
    "get_engineering_parameters",
    "set_engineering_parameter",
    "get_carrier_management_config",
    "set_carrier_management_config",
    "run_simulation",
    "get_aggregated_results",
    "get_results",
    "get_available_results",
    "get_ue_parameters",
    "set_ue_parameter",
)

GIULIA_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "list_simulations",
        "get_engineering_parameters",
        "get_carrier_management_config",
        "get_aggregated_results",
        "get_results",
        "get_available_results",
        "get_ue_parameters",
    }
)

# Exact enum values documented by GiuliaAPI.
GIULIA_SCENARIO_MODELS: tuple[str, ...] = (
    "ITU_R_M2135_UMa",
    "ITU_R_M2135_UMi",
    "ITU_R_M2135_UMa_multilayer",
    "3GPPTR38_901_4G_5G_multilayer",
)

GIULIA_UE_DISTRIBUTIONS: tuple[str, ...] = (
    "uniform",
    "uniform_with_hotspots",
    "inhomogeneous_per_cell",
    "grid",
)

GIULIA_LINK_DIRECTIONS: tuple[str, ...] = (
    "downlink",
    "uplink",
    "downlink_uplink",
)

GIULIA_GROUP_BY: tuple[str, ...] = (
    "all",
    "cells",
    "ues",
    "episodes",
    "radios",
)

GIULIA_AGG_METRICS: tuple[str, ...] = (
    "mean",
    "median",
    "min",
    "max",
    "std",
    "p5",
    "p10",
    "p25",
    "p75",
    "p90",
    "p95",
    "p99",
)

# Exact 11 KPIs documented by GiuliaAPI.
GIULIA_KPI_NAMES: tuple[str, ...] = (
    "RSRP_ue_to_cell_dBm",
    "RS_sinr_ue_to_cell_dB",
    "best_serving_cell_coupling_gain_dB",
    "best_serving_cell_distance_3d_m",
    "best_serving_rsrp_per_ue_dBm",
    "best_serving_cell_ID",
    "cell_throughput_Mbps",
    "power_consumption_per_radio_unit_incl_bbu_kW",
    "total_network_power_consumption_kW",
    "ue_throughput_Mbps",
    "ues_per_cell",
)

# Writable engineering parameters documented by GiuliaAPI.
WRITABLE_ENGINEERING_PARAMS: frozenset[str] = frozenset(
    {
        "radio_unit_type",
        "radio_unit_initial_status",
        "radio_unit_ID",
        "bbu_ID",
        "bbu_type",
        "BS_tx_power_max_dBm",
        "dl_bandwidth_MHz",
        "antenna_config_max_gain_dBi",
        "antenna_config_hor_phi_3dB_deg",
        "antenna_config_hor_alpha_mec_bearing_deg",
        "antenna_config_hor_alpha_elec_bearing_deg",
        "antenna_config_ver_theta_3dB_deg",
        "antenna_config_ver_beta_mec_downtilt_deg",
        "antenna_config_ver_beta_elec_downtilt_deg",
        "antenna_config_gamma_mec_slant_deg",
        "antenna_config_hor_A_m_dB",
        "antenna_config_ver_SLA_dB",
        "antenna_config_gamma_elec_slant_deg",
        "position_x_m",
        "position_y_m",
        "position_z_m",
    }
)

WRITABLE_UE_PARAMS: frozenset[str] = frozenset(
    {
        "noise_figure_dB",
        "UE_tx_power_max_dBm",
        "ue_target_rate_Mbps",
        "traffic_generation_model",
        "category",
    }
)

TRAFFIC_MODELS: tuple[str, ...] = (
    "strict_prb_fair_per_cell_beam",
    "rate_requirement",
)

RADIO_UNIT_STATUSES: tuple[str, ...] = ("active", "carrier_shutdown")
CELL_ROLES: tuple[str, ...] = ("coverage", "capacity")

ALLOWED_BANDWIDTHS_MHZ: frozenset[float] = frozenset(
    {1.4, 3.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0}
)

# Conservative engineering safe bounds for action validation.
# Special sentinel BS_tx_power_max_dBm == -999.0 turns a cell off in GiuliaAPI.
NUMERIC_SAFE_BOUNDS: dict[str, tuple[float, float]] = {
    "BS_tx_power_max_dBm": (0.0, 49.0),
    "dl_bandwidth_MHz": (1.4, 100.0),
    "antenna_config_max_gain_dBi": (0.0, 30.0),
    "antenna_config_hor_phi_3dB_deg": (10.0, 120.0),
    "antenna_config_hor_alpha_mec_bearing_deg": (-180.0, 360.0),
    "antenna_config_hor_alpha_elec_bearing_deg": (-90.0, 90.0),
    "antenna_config_ver_theta_3dB_deg": (3.0, 60.0),
    "antenna_config_ver_beta_mec_downtilt_deg": (-5.0, 25.0),
    "antenna_config_ver_beta_elec_downtilt_deg": (-5.0, 25.0),
    "antenna_config_gamma_mec_slant_deg": (-90.0, 90.0),
    "antenna_config_gamma_elec_slant_deg": (-90.0, 90.0),
    "antenna_config_hor_A_m_dB": (5.0, 40.0),
    "antenna_config_ver_SLA_dB": (5.0, 40.0),
    "position_x_m": (-10000.0, 10000.0),
    "position_y_m": (-10000.0, 10000.0),
    "position_z_m": (1.5, 100.0),
    "noise_figure_dB": (0.0, 20.0),
    "UE_tx_power_max_dBm": (0.0, 33.0),
    "ue_target_rate_Mbps": (0.0, 2000.0),
    "carrier_shutdown_currentCell_usage_threshold": (0.0, 1.0),
    "carrier_wakeUp_pairedCell__currentCell_usage_threshold": (0.0, 1.0),
}

CELL_OFF_POWER_DBM = -999.0


def build_openai_tool_specs(include_local_helpers: bool = True) -> list[dict[str, Any]]:
    """Return OpenAI Chat Completions tool definitions for GiuliaAPI and local RF helpers."""
    tools: list[dict[str, Any]] = [
        _fn(
            "create_simulation",
            "Create a new GiuliaAPI simulation and return sim_id.",
            {
                "scenario_model": {"type": "string", "enum": list(GIULIA_SCENARIO_MODELS)},
                "ue_distribution": {"type": "string", "enum": list(GIULIA_UE_DISTRIBUTIONS)},
                "link_direction": {"type": "string", "enum": list(GIULIA_LINK_DIRECTIONS)},
                "number_of_episodes": {"type": "integer", "minimum": 1, "default": 1},
                "number_of_steps": {"type": "integer", "minimum": 1, "default": 1},
            },
            ["scenario_model", "ue_distribution", "link_direction"],
        ),
        _fn(
            "load_scenario",
            "Load a pre-configured GiuliaAPI scenario by scenario_id.",
            {"scenario_id": {"type": "string"}},
            ["scenario_id"],
        ),
        _fn(
            "clone_simulation",
            "Clone an existing simulation into a new editable sim_id before changing parameters.",
            {
                "source_sim_id": {"type": "string"},
                "number_of_episodes": {"type": "integer", "minimum": 1},
            },
            [],
        ),
        _fn(
            "delete_simulation",
            "Delete a simulation and release workspace state.",
            {"sim_id": {"type": "string"}},
            [],
        ),
        _fn(
            "list_simulations",
            "List retained simulations in the current workspace.",
            {},
            [],
        ),
        _fn(
            "get_engineering_parameters",
            "Read cell and site engineering parameters (read-only).",
            {
                "sim_id": {"type": "string"},
                "parameters": {"type": "array", "items": {"type": "string"}},
                "cells": {"type": "array", "items": {"type": "string"}},
            },
            [],
        ),
        _fn(
            "set_engineering_parameter",
            "Set one writable engineering parameter before run_simulation. Use mode='set' or 'delta'.",
            {
                "sim_id": {"type": "string"},
                "parameter": {"type": "string", "enum": sorted(WRITABLE_ENGINEERING_PARAMS)},
                "value": {"type": ["number", "string", "boolean"]},
                "cells": {"type": "array", "items": {"type": "string"}, "default": ["all"]},
                "mode": {"type": "string", "enum": ["set", "delta"], "default": "set"},
            },
            ["parameter", "value"],
        ),
        _fn(
            "get_carrier_management_config",
            "Read cell roles, pairings, and carrier-shutdown thresholds.",
            {
                "sim_id": {"type": "string"},
                "cells": {"type": "array", "items": {"type": "string"}},
            },
            [],
        ),
        _fn(
            "set_carrier_management_config",
            "Update carrier-management settings for one or more cells before run_simulation.",
            {
                "sim_id": {"type": "string"},
                "updates": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cell": {"type": "string"},
                            "cell_role": {"type": "string", "enum": list(CELL_ROLES)},
                            "paired_cell": {"type": "array", "items": {"type": "integer"}},
                            "radio_enable_carrier_shutdown": {"type": "boolean"},
                            "carrier_shutdown_currentCell_usage_threshold": {"type": "number"},
                            "carrier_wakeUp_pairedCell__currentCell_usage_threshold": {"type": "number"},
                        },
                        "required": ["cell"],
                    },
                },
            },
            ["updates"],
        ),
        _fn(
            "run_simulation",
            "Execute a configured simulation. Consumes simulation budget; completed simulations are frozen.",
            {"sim_id": {"type": "string"}},
            [],
        ),
        _fn(
            "get_aggregated_results",
            "Return KPI summary statistics for a completed simulation.",
            {
                "sim_id": {"type": "string"},
                "kpis": {"type": "array", "items": {"type": "string", "enum": list(GIULIA_KPI_NAMES)}},
                "group_by": {"type": "string", "enum": list(GIULIA_GROUP_BY), "default": "all"},
                "metrics": {"type": "array", "items": {"type": "string", "enum": list(GIULIA_AGG_METRICS)}},
                "episodes": {"type": "array", "items": {"type": "integer"}},
                "cells": {"type": "array", "items": {"type": "string"}},
                "ues": {"type": "array", "items": {"type": "string"}},
                "radios": {"type": "array", "items": {"type": "string"}},
                "round_digits": {"type": "integer", "minimum": 0, "maximum": 12},
            },
            [],
        ),
        _fn(
            "get_results",
            "Return per-episode KPI values for a completed simulation.",
            {
                "sim_id": {"type": "string"},
                "kpis": {"type": "array", "items": {"type": "string", "enum": list(GIULIA_KPI_NAMES)}},
                "episodes": {"type": "array", "items": {"type": "integer"}},
                "cells": {"type": "array", "items": {"type": "string"}},
                "ues": {"type": "array", "items": {"type": "string"}},
                "radios": {"type": "array", "items": {"type": "string"}},
            },
            [],
        ),
        _fn(
            "get_available_results",
            "Return the GiuliaAPI KPI catalog.",
            {},
            [],
        ),
        _fn(
            "get_ue_parameters",
            "Read UE deployment parameters for a completed simulation.",
            {
                "sim_id": {"type": "string"},
                "parameters": {"type": "array", "items": {"type": "string"}},
                "ues": {"type": "array", "items": {"type": "string"}},
                "episodes": {"type": "array", "items": {"type": "integer"}},
            },
            [],
        ),
        _fn(
            "set_ue_parameter",
            "Set one writable UE parameter before run_simulation.",
            {
                "sim_id": {"type": "string"},
                "parameter": {"type": "string", "enum": sorted(WRITABLE_UE_PARAMS)},
                "value": {"type": ["number", "string"]},
                "categories": {"type": "array", "items": {"type": "string"}},
                "mode": {"type": "string", "enum": ["set", "delta"], "default": "set"},
            },
            ["parameter", "value"],
        ),
    ]

    if include_local_helpers:
        tools.extend(
            [
                _fn(
                    "rf_diagnose_snapshot",
                    "Local zero-API-cost diagnostic on current-run Giulia parameters and KPIs. Detects overshooting cells, coverage holes, pilot pollution, PCI mod-3/mod-30 collisions, PRB congestion, sleeping-cell outages, ping-pong risk, and energy-saving candidates.",
                    {
                        "sim_id": {"type": "string"},
                        "min_rsrp_dBm": {"type": "number", "default": -110.0},
                        "min_sinr_dB": {"type": "number", "default": 0.0},
                        "target_rate_Mbps": {"type": "number", "default": 5.0},
                    },
                    ["sim_id"],
                ),
                _fn(
                    "rf_estimate_tx_power_shift",
                    "Local analytical first-order RSRP/SINR sensitivity estimator using current-run RSRP_ue_to_cell_dBm measurements (no Giulia-specific fitting). Helps prioritize which Tx-power experiment to run next.",
                    {
                        "sim_id": {"type": "string"},
                        "cell": {"type": "string"},
                        "delta_dB": {"type": "number"},
                    },
                    ["sim_id", "cell", "delta_dB"],
                ),
                _fn(
                    "rf_estimate_downtilt_effect",
                    "Local 3GPP TR 38.901 antenna vertical pattern attenuation delta for a proposed downtilt change on a cell.",
                    {
                        "distance_m": {"type": "number"},
                        "bs_height_m": {"type": "number", "default": 25.0},
                        "ue_height_m": {"type": "number", "default": 1.5},
                        "current_downtilt_deg": {"type": "number"},
                        "new_downtilt_deg": {"type": "number"},
                        "theta_3dB_deg": {"type": "number", "default": 10.0},
                        "sla_v_dB": {"type": "number", "default": 30.0},
                    },
                    ["distance_m", "current_downtilt_deg", "new_downtilt_deg"],
                ),
                _fn(
                    "rf_path_loss_link_budget",
                    "Local deterministic ITU-R M.2135 UMa/UMi path-loss and link-budget calculator.",
                    {
                        "scenario_model": {"type": "string", "enum": ["ITU_R_M2135_UMa", "ITU_R_M2135_UMi"]},
                        "distance_2d_m": {"type": "number"},
                        "carrier_freq_GHz": {"type": "number", "default": 2.0},
                        "tx_power_dBm": {"type": "number", "default": 43.0},
                        "tx_gain_dBi": {"type": "number", "default": 17.0},
                        "bandwidth_MHz": {"type": "number", "default": 20.0},
                        "noise_figure_dB": {"type": "number", "default": 9.0},
                        "bs_height_m": {"type": "number", "default": 25.0},
                        "ue_height_m": {"type": "number", "default": 1.5},
                        "los": {"type": "boolean", "default": True},
                    },
                    ["scenario_model", "distance_2d_m"],
                ),
                _fn(
                    "rf_calc_units",
                    "Exact local dB/mW/W conversions and linear-vs-dB mean calculator so arithmetic never suffers rounding or hallucination.",
                    {
                        "operation": {
                            "type": "string",
                            "enum": ["dbm_to_mw", "mw_to_dbm", "dbm_to_w", "w_to_dbm", "sinr_stats", "sum_power_dbm"],
                        },
                        "values": {"type": "array", "items": {"type": "number"}},
                    },
                    ["operation", "values"],
                ),
                _fn(
                    "rf_validate_action",
                    "Validate a proposed engineering or carrier-management parameter change against safe RF bounds before calling GiuliaAPI.",
                    {
                        "parameter": {"type": "string"},
                        "value": {"type": ["number", "string", "boolean"]},
                        "mode": {"type": "string", "enum": ["set", "delta"], "default": "set"},
                        "current_value": {"type": ["number", "string", "boolean"]},
                    },
                    ["parameter", "value"],
                ),
                _fn(
                    "rollback_to_best",
                    "Local harness command: mark the current best verified simulation snapshot as the active reference after a candidate degraded KPIs or violated constraints.",
                    {"reason": {"type": "string"}},
                    ["reason"],
                ),
            ]
        )
    return tools


def _fn(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }
