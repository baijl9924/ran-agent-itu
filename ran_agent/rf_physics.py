"""Deterministic 3GPP / ITU-R M.2135 RF physics and RAN diagnostic engine.

All functions perform pure analytical calculations on standard radio-engineering
formulas and observations collected during the current task run. No Giulia-specific
fitting, calibration, or precomputed problem lookup tables are used, in full
compliance with the Zindi x ITU competition FAQ (threads #37707 and #37291).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .schemas import (
    ALLOWED_BANDWIDTHS_MHZ,
    CELL_OFF_POWER_DBM,
    CELL_ROLES,
    NUMERIC_SAFE_BOUNDS,
    RADIO_UNIT_STATUSES,
    TRAFFIC_MODELS,
    WRITABLE_ENGINEERING_PARAMS,
    WRITABLE_UE_PARAMS,
)

THERMAL_NOISE_DBM_PER_HZ = -174.0
MAX_SPECTRAL_EFF_BPS_HZ = 7.4  # 256-QAM peak-ish efficiency cap


def dbm_to_mw(dbm: float) -> float:
    """Convert power from dBm to milliwatts."""
    return float(10.0 ** (dbm / 10.0))


def mw_to_dbm(mw: float) -> float:
    """Convert power from milliwatts to dBm."""
    if mw <= 0.0:
        raise ValueError("mW value must be positive for log conversion.")
    return float(10.0 * math.log10(mw))


def dbm_to_w(dbm: float) -> float:
    """Convert power from dBm to watts."""
    return dbm_to_mw(dbm) / 1000.0


def w_to_dbm(watts: float) -> float:
    """Convert power from watts to dBm."""
    if watts <= 0.0:
        raise ValueError("Watt value must be positive for log conversion.")
    return mw_to_dbm(watts * 1000.0)


def sum_power_dbm(values_dbm: list[float]) -> float:
    """Incoherent power sum of dBm values, returning dBm."""
    if not values_dbm:
        raise ValueError("values_dbm must be non-empty.")
    total_mw = float(np.sum(np.power(10.0, np.asarray(values_dbm, dtype=float) / 10.0)))
    return mw_to_dbm(total_mw)


def sinr_stats(sinr_values_db: list[float]) -> dict[str, float]:
    """Compute both dB-domain and linear-domain SINR statistics accurately."""
    if not sinr_values_db:
        raise ValueError("sinr_values_db must be non-empty.")
    arr_db = np.asarray(sinr_values_db, dtype=float)
    arr_lin = np.power(10.0, arr_db / 10.0)
    mean_lin = float(np.mean(arr_lin))
    return {
        "count": float(arr_db.size),
        "mean_dB_arithmetic": float(np.mean(arr_db)),
        "mean_linear": mean_lin,
        "mean_linear_in_dB": float(10.0 * math.log10(max(mean_lin, 1e-18))),
        "median_dB": float(np.median(arr_db)),
        "p5_dB": float(np.percentile(arr_db, 5)),
        "p10_dB": float(np.percentile(arr_db, 10)),
        "p90_dB": float(np.percentile(arr_db, 90)),
        "min_dB": float(np.min(arr_db)),
        "max_dB": float(np.max(arr_db)),
    }


def calc_units(operation: str, values: list[float]) -> dict[str, Any]:
    """Dispatcher for deterministic RF unit and SINR arithmetic."""
    if not values:
        raise ValueError("values must be non-empty.")
    if operation == "dbm_to_mw":
        return {"operation": operation, "results": [dbm_to_mw(v) for v in values]}
    if operation == "mw_to_dbm":
        return {"operation": operation, "results": [mw_to_dbm(v) for v in values]}
    if operation == "dbm_to_w":
        return {"operation": operation, "results": [dbm_to_w(v) for v in values]}
    if operation == "w_to_dbm":
        return {"operation": operation, "results": [w_to_dbm(v) for v in values]}
    if operation == "sum_power_dbm":
        return {"operation": operation, "result_dBm": sum_power_dbm(values)}
    if operation == "sinr_stats":
        return {"operation": operation, **sinr_stats(values)}
    raise ValueError(f"Unsupported unit operation: {operation}")


def shannon_capacity_mbps(
    bandwidth_mhz: float,
    sinr_db: float,
    efficiency_factor: float = 0.75,
    overhead: float = 0.14,
) -> float:
    """Estimate downlink capacity using bandwidth-adjusted Shannon bound."""
    if bandwidth_mhz <= 0.0:
        return 0.0
    sinr_lin = 10.0 ** (sinr_db / 10.0)
    se = min(efficiency_factor * math.log2(1.0 + max(sinr_lin, 0.0)), MAX_SPECTRAL_EFF_BPS_HZ)
    effective_bw = bandwidth_mhz * (1.0 - max(0.0, min(overhead, 0.5)))
    return float(effective_bw * se)


def calculate_path_loss_db(
    scenario_model: str,
    distance_2d_m: float,
    carrier_freq_ghz: float = 2.0,
    bs_height_m: float = 25.0,
    ue_height_m: float = 1.5,
    los: bool = True,
) -> float:
    """Compute ITU-R M.2135 UMa/UMi path loss in dB."""
    d2d = max(float(distance_2d_m), 10.0)
    fc = max(float(carrier_freq_ghz), 0.4)
    c = 3.0e8
    h_bs = float(bs_height_m)
    h_ut = float(ue_height_m)
    d3d = math.hypot(d2d, h_bs - h_ut)

    if scenario_model == "ITU_R_M2135_UMi":
        h_bs_eff = max(h_bs - 1.0, 1.0)
        h_ut_eff = max(h_ut - 1.0, 0.5)
        d_bp = 4.0 * h_bs_eff * h_ut_eff * (fc * 1e9) / c
        if los:
            if d2d <= d_bp:
                return 22.0 * math.log10(d3d) + 28.0 + 20.0 * math.log10(fc)
            return (
                40.0 * math.log10(d3d)
                + 7.8
                - 18.0 * math.log10(h_bs_eff)
                - 18.0 * math.log10(h_ut_eff)
                + 2.0 * math.log10(fc)
            )
        return 36.7 * math.log10(d3d) + 22.7 + 26.0 * math.log10(fc)

    # ITU-R M.2135 UMa (also default reference for urban macro).
    h_bs_eff = max(h_bs - 1.0, 1.0)
    h_ut_eff = max(h_ut - 1.0, 0.5)
    d_bp = 4.0 * h_bs_eff * h_ut_eff * (fc * 1e9) / c
    if los:
        if d2d <= d_bp:
            return 22.0 * math.log10(d3d) + 28.0 + 20.0 * math.log10(fc)
        return (
            40.0 * math.log10(d3d)
            + 7.8
            - 18.0 * math.log10(h_bs_eff)
            - 18.0 * math.log10(h_ut_eff)
            + 2.0 * math.log10(fc)
        )
    # ITU-R M.2135 UMa NLOS with nominal street width W=20m, avg building height h=20m.
    w_m = 20.0
    h_bldg = 20.0
    pl_nlos = (
        161.04
        - 7.1 * math.log10(w_m)
        + 7.5 * math.log10(h_bldg)
        - (24.37 - 3.7 * (h_bldg / h_bs) ** 2) * math.log10(h_bs)
        + (43.42 - 3.1 * math.log10(h_bs)) * (math.log10(d3d) - 3.0)
        + 20.0 * math.log10(fc)
        - (3.2 * (math.log10(11.75 * h_ut)) ** 2 - 4.97)
    )
    pl_los = calculate_path_loss_db(scenario_model, d2d, fc, h_bs, h_ut, los=True)
    return max(pl_nlos, pl_los)


def link_budget(
    scenario_model: str,
    distance_2d_m: float,
    carrier_freq_ghz: float = 2.0,
    tx_power_dBm: float = 43.0,
    tx_gain_dBi: float = 17.0,
    bandwidth_MHz: float = 20.0,
    noise_figure_dB: float = 9.0,
    bs_height_m: float = 25.0,
    ue_height_m: float = 1.5,
    los: bool = True,
) -> dict[str, float]:
    """Compute deterministic link budget, thermal noise floor, and SNR."""
    pl_db = calculate_path_loss_db(
        scenario_model=scenario_model,
        distance_2d_m=distance_2d_m,
        carrier_freq_ghz=carrier_freq_ghz,
        bs_height_m=bs_height_m,
        ue_height_m=ue_height_m,
        los=los,
    )
    eirp_dbm = tx_power_dBm + tx_gain_dBi
    rx_power_dbm = eirp_dbm - pl_db
    noise_floor_dbm = (
        THERMAL_NOISE_DBM_PER_HZ + 10.0 * math.log10(max(bandwidth_MHz, 0.1) * 1e6) + noise_figure_dB
    )
    snr_db = rx_power_dbm - noise_floor_dbm
    return {
        "scenario_model": scenario_model,
        "distance_2d_m": float(distance_2d_m),
        "path_loss_dB": float(pl_db),
        "eirp_dBm": float(eirp_dbm),
        "expected_rx_power_dBm": float(rx_power_dbm),
        "noise_floor_dBm": float(noise_floor_dbm),
        "snr_dB": float(snr_db),
        "est_shannon_capacity_Mbps": shannon_capacity_mbps(bandwidth_MHz, snr_db),
    }


def antenna_vertical_attenuation_db(
    elevation_deg: float,
    downtilt_deg: float,
    theta_3dB_deg: float = 10.0,
    sla_v_dB: float = 30.0,
) -> float:
    """3GPP TR 38.901 vertical antenna element attenuation in dB (<= 0)."""
    diff = elevation_deg - downtilt_deg
    return -min(12.0 * (diff / max(theta_3dB_deg, 1.0)) ** 2, sla_v_dB)


def antenna_horizontal_attenuation_db(
    azimuth_deg: float,
    bearing_deg: float,
    phi_3dB_deg: float = 65.0,
    a_m_dB: float = 30.0,
) -> float:
    """3GPP TR 38.901 horizontal antenna element attenuation in dB (<= 0)."""
    diff = (azimuth_deg - bearing_deg + 180.0) % 360.0 - 180.0
    return -min(12.0 * (diff / max(phi_3dB_deg, 1.0)) ** 2, a_m_dB)


def estimate_downtilt_effect(
    distance_m: float,
    current_downtilt_deg: float,
    new_downtilt_deg: float,
    bs_height_m: float = 25.0,
    ue_height_m: float = 1.5,
    theta_3dB_deg: float = 10.0,
    sla_v_dB: float = 30.0,
) -> dict[str, float]:
    """Estimate vertical antenna gain change (dB) for a downtilt change at distance_m."""
    d2d = max(float(distance_m), 1.0)
    elevation_deg = math.degrees(math.atan2(bs_height_m - ue_height_m, d2d))
    gain_cur = antenna_vertical_attenuation_db(elevation_deg, current_downtilt_deg, theta_3dB_deg, sla_v_dB)
    gain_new = antenna_vertical_attenuation_db(elevation_deg, new_downtilt_deg, theta_3dB_deg, sla_v_dB)
    # Also compute boresight landing distance for the proposed downtilt.
    boresight_dist = (
        (bs_height_m - ue_height_m) / math.tan(math.radians(new_downtilt_deg))
        if new_downtilt_deg > 0.2
        else float("inf")
    )
    return {
        "ue_elevation_angle_deg": float(elevation_deg),
        "current_attenuation_dB": float(gain_cur),
        "new_attenuation_dB": float(gain_new),
        "delta_gain_dB": float(gain_new - gain_cur),
        "new_boresight_distance_m": float(boresight_dist) if math.isfinite(boresight_dist) else -1.0,
        "recommended_boresight_downtilt_deg": float(elevation_deg),
    }


def validate_action(
    parameter: str,
    value: Any,
    mode: str = "set",
    current_value: Any = None,
) -> dict[str, Any]:
    """Validate an engineering, UE, or carrier-management action against safe bounds."""
    errors: list[str] = []
    warnings: list[str] = []

    if mode not in ("set", "delta"):
        return {"valid": False, "errors": [f"Invalid mode '{mode}', expected 'set' or 'delta'."], "warnings": []}

    known = (
        parameter in WRITABLE_ENGINEERING_PARAMS
        or parameter in WRITABLE_UE_PARAMS
        or parameter
        in {
            "cell_role",
            "paired_cell",
            "radio_enable_carrier_shutdown",
            "carrier_shutdown_currentCell_usage_threshold",
            "carrier_wakeUp_pairedCell__currentCell_usage_threshold",
        }
    )
    if not known:
        errors.append(f"Parameter '{parameter}' is not writable or unknown in GiuliaAPI.")
        return {"valid": False, "errors": errors, "warnings": warnings}

    if parameter == "radio_unit_initial_status":
        if mode != "set" or value not in RADIO_UNIT_STATUSES:
            errors.append(f"{parameter} must be set to one of {RADIO_UNIT_STATUSES}.")
    elif parameter == "traffic_generation_model":
        if mode != "set" or value not in TRAFFIC_MODELS:
            errors.append(f"{parameter} must be set to one of {TRAFFIC_MODELS}.")
    elif parameter == "cell_role":
        if mode != "set" or value not in CELL_ROLES:
            errors.append(f"{parameter} must be set to one of {CELL_ROLES}.")
    elif parameter == "radio_enable_carrier_shutdown":
        if mode != "set" or not isinstance(value, bool):
            errors.append(f"{parameter} must be a JSON boolean.")
    elif parameter == "paired_cell":
        if mode != "set" or not isinstance(value, list) or not all(isinstance(x, int) and x >= 0 for x in value):
            errors.append(f"{parameter} must be a list of non-negative integer cell IDs.")
    elif parameter in NUMERIC_SAFE_BOUNDS:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            errors.append(f"{parameter} value must be a finite number.")
        else:
            effective = float(value)
            if mode == "delta":
                if current_value is None or not isinstance(current_value, (int, float)):
                    warnings.append("delta mode validated without current_value; final value unchecked.")
                else:
                    effective = float(current_value) + float(value)
            if parameter == "BS_tx_power_max_dBm" and mode == "set" and effective == CELL_OFF_POWER_DBM:
                warnings.append("Tx power set to -999 dBm disables the cell completely.")
            else:
                lo, hi = NUMERIC_SAFE_BOUNDS[parameter]
                if effective < lo or effective > hi:
                    errors.append(f"{parameter} effective value {effective} outside safe bounds [{lo}, {hi}].")
                if parameter == "dl_bandwidth_MHz" and effective not in ALLOWED_BANDWIDTHS_MHZ:
                    warnings.append(f"dl_bandwidth_MHz={effective} is not a standard 3GPP carrier bandwidth.")

    return {
        "valid": len(errors) == 0,
        "parameter": parameter,
        "mode": mode,
        "value": value,
        "errors": errors,
        "warnings": warnings,
    }


def _extract_episode_map(kpi_data: dict[str, Any], kpi_name: str, episode: str = "episode_0") -> dict[str, Any]:
    block = kpi_data.get(kpi_name, {})
    if isinstance(block, dict):
        if episode in block and isinstance(block[episode], dict):
            return block[episode]
        # Fallback to first episode key if episode_0 absent.
        for v in block.values():
            if isinstance(v, dict):
                return v
    return {}


def _extract_cells_table(eng_params: dict[str, Any]) -> list[dict[str, Any]]:
    data = eng_params.get("data", eng_params)
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if isinstance(data, dict):
        # Could be {cell_name: {param: val}} or columnar dict.
        rows = []
        for k, v in data.items():
            if isinstance(v, dict):
                row = dict(v)
                row.setdefault("name", k)
                rows.append(row)
        return rows
    return []


def detect_pci_conflicts(cells: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Detect exact PCI collisions and mod-3 / mod-30 interference conflicts."""
    exact: list[dict[str, Any]] = []
    mod3: list[dict[str, Any]] = []
    mod30: list[dict[str, Any]] = []

    active = [
        c
        for c in cells
        if c.get("PCI") is not None
        and c.get("radio_unit_initial_status", "active") != "carrier_shutdown"
        and float(c.get("BS_tx_power_max_dBm", 43.0)) > -100.0
    ]

    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            a, b = active[i], active[j]
            pci_a = int(a["PCI"])
            pci_b = int(b["PCI"])
            name_a = str(a.get("name", f"cell_{i}"))
            name_b = str(b.get("name", f"cell_{j}"))
            dist_m = _site_distance_m(a, b)
            # Only flag mod-3 / mod-30 conflicts for co-located or near-neighbor cells (<= 800m).
            if pci_a == pci_b:
                exact.append({"cells": [name_a, name_b], "pci": pci_a, "distance_m": round(dist_m, 1)})
            elif dist_m <= 800.0:
                if pci_a % 3 == pci_b % 3:
                    mod3.append(
                        {"cells": [name_a, name_b], "pcis": [pci_a, pci_b], "mod3": pci_a % 3, "distance_m": round(dist_m, 1)}
                    )
                if pci_a % 30 == pci_b % 30:
                    mod30.append(
                        {"cells": [name_a, name_b], "pcis": [pci_a, pci_b], "mod30": pci_a % 30, "distance_m": round(dist_m, 1)}
                    )
    return {"exact_collisions": exact, "mod3_conflicts": mod3, "mod30_conflicts": mod30}


def _site_distance_m(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax, ay = float(a.get("position_x_m", 0.0)), float(a.get("position_y_m", 0.0))
    bx, by = float(b.get("position_x_m", 0.0)), float(b.get("position_y_m", 0.0))
    return float(math.hypot(ax - bx, ay - by))


def estimate_tx_power_shift(
    raw_results: dict[str, Any],
    eng_params: dict[str, Any],
    target_cell: str,
    delta_dB: float,
    noise_floor_dBm: float = -101.0,
) -> dict[str, Any]:
    """First-order analytical RSRP/SINR sensitivity for changing one cell's Tx power.

    Strictly uses current-run RSRP_ue_to_cell_dBm measurements (explicitly allowed
    per organizer reply in thread #37291) to prioritize which Giulia experiment to run.
    """
    kpi_data = raw_results.get("data", raw_results)
    rsrp_matrix = _extract_episode_map(kpi_data, "RSRP_ue_to_cell_dBm")
    if not rsrp_matrix:
        return {
            "error": "RSRP_ue_to_cell_dBm not found in current simulation results; fetch it via get_results first."
        }

    cells = _extract_cells_table(eng_params)
    cell_row = next((c for c in cells if c.get("name") == target_cell), None)
    cur_pwr = float(cell_row.get("BS_tx_power_max_dBm", 43.0)) if cell_row else 43.0
    if cur_pwr <= -100.0:
        return {"error": f"{target_cell} is currently off ({cur_pwr} dBm); delta shift is undefined."}
    new_pwr = cur_pwr + float(delta_dB)
    power_delta_w = dbm_to_w(new_pwr) - dbm_to_w(cur_pwr)

    old_best_rsrp: list[float] = []
    new_best_rsrp: list[float] = []
    old_sinr: list[float] = []
    new_sinr: list[float] = []
    handovers = 0
    noise_mw = dbm_to_mw(noise_floor_dBm)

    for _ue, per_cell in rsrp_matrix.items():
        if not isinstance(per_cell, dict) or target_cell not in per_cell:
            continue
        cur_vals = {c: float(v) for c, v in per_cell.items()}
        new_vals = dict(cur_vals)
        new_vals[target_cell] = cur_vals[target_cell] + float(delta_dB)

        old_srv = max(cur_vals, key=cur_vals.get)
        new_srv = max(new_vals, key=new_vals.get)
        if old_srv != new_srv:
            handovers += 1

        old_sig = dbm_to_mw(cur_vals[old_srv])
        old_int = sum(dbm_to_mw(v) for c, v in cur_vals.items() if c != old_srv)
        old_best_rsrp.append(cur_vals[old_srv])
        old_sinr.append(10.0 * math.log10(max(old_sig, 1e-18) / (old_int + noise_mw)))

        new_sig = dbm_to_mw(new_vals[new_srv])
        new_int = sum(dbm_to_mw(v) for c, v in new_vals.items() if c != new_srv)
        new_best_rsrp.append(new_vals[new_srv])
        new_sinr.append(10.0 * math.log10(max(new_sig, 1e-18) / (new_int + noise_mw)))

    if not old_sinr:
        return {"error": f"No UE measurements contained cell '{target_cell}'."}

    return {
        "cell": target_cell,
        "current_power_dBm": round(cur_pwr, 2),
        "proposed_power_dBm": round(new_pwr, 2),
        "delta_dB": float(delta_dB),
        "tx_power_delta_W": round(power_delta_w, 3),
        "ue_count": len(old_sinr),
        "estimated_handovers": handovers,
        "est_delta_mean_rsrp_dB": round(float(np.mean(new_best_rsrp) - np.mean(old_best_rsrp)), 3),
        "est_delta_mean_sinr_dB": round(float(np.mean(new_sinr) - np.mean(old_sinr)), 3),
        "est_delta_p10_sinr_dB": round(float(np.percentile(new_sinr, 10) - np.percentile(old_sinr, 10)), 3),
        "est_new_p10_sinr_dB": round(float(np.percentile(new_sinr, 10)), 3),
        "est_new_mean_sinr_dB": round(float(np.mean(new_sinr)), 3),
        "note": "Analytical first-order estimate from current-run RSRP; verify final choice via Giulia run_simulation.",
    }


def diagnose_network_snapshot(
    eng_params: dict[str, Any],
    raw_results: dict[str, Any],
    min_rsrp_dBm: float = -110.0,
    min_sinr_dB: float = 0.0,
    target_rate_Mbps: float = 5.0,
) -> dict[str, Any]:
    """Run comprehensive local diagnostics on current-run Giulia parameters and KPIs."""
    cells = _extract_cells_table(eng_params)
    kpi_data = raw_results.get("data", raw_results)

    rsrp_ue = _extract_episode_map(kpi_data, "best_serving_rsrp_per_ue_dBm")
    sinr_ue = _extract_episode_map(kpi_data, "RS_sinr_ue_to_cell_dB")
    srv_id = _extract_episode_map(kpi_data, "best_serving_cell_ID")
    dist_ue = _extract_episode_map(kpi_data, "best_serving_cell_distance_3d_m")
    ue_tput = _extract_episode_map(kpi_data, "ue_throughput_Mbps")
    cell_tput = _extract_episode_map(kpi_data, "cell_throughput_Mbps")
    ues_per_cell = _extract_episode_map(kpi_data, "ues_per_cell")
    rsrp_mat = _extract_episode_map(kpi_data, "RSRP_ue_to_cell_dBm")
    radio_pwr = _extract_episode_map(kpi_data, "power_consumption_per_radio_unit_incl_bbu_kW")
    net_pwr_block = kpi_data.get("total_network_power_consumption_kW", {})

    cell_by_id: dict[int, dict[str, Any]] = {}
    cell_by_name: dict[str, dict[str, Any]] = {}
    for idx, c in enumerate(cells):
        cid = int(c.get("ID", idx))
        cname = str(c.get("name", f"cell_{cid}"))
        cell_by_id[cid] = c
        cell_by_name[cname] = c

    # Summary KPIs.
    total_power_kw = _extract_scalar_network_power_kw(net_pwr_block, radio_pwr)
    rsrp_vals = [float(v) for v in rsrp_ue.values()] if rsrp_ue else []
    sinr_vals = [float(v) for v in sinr_ue.values()] if sinr_ue else []
    ue_tput_vals = [float(v) for v in ue_tput.values()] if ue_tput else []
    cell_tput_vals = [float(v) for v in cell_tput.values()] if cell_tput else []

    summary: dict[str, Any] = {
        "cell_count": len(cells),
        "ue_count": len(srv_id) or len(rsrp_ue) or len(ue_tput),
        "mean_rsrp_dBm": round(float(np.mean(rsrp_vals)), 3) if rsrp_vals else None,
        "p10_rsrp_dBm": round(float(np.percentile(rsrp_vals, 10)), 3) if rsrp_vals else None,
        "mean_sinr_dB_arithmetic": round(float(np.mean(sinr_vals)), 3) if sinr_vals else None,
        "p10_sinr_dB": round(float(np.percentile(sinr_vals, 10)), 3) if sinr_vals else None,
        "mean_ue_throughput_Mbps": round(float(np.mean(ue_tput_vals)), 3) if ue_tput_vals else None,
        "p10_ue_throughput_Mbps": round(float(np.percentile(ue_tput_vals, 10)), 3) if ue_tput_vals else None,
        "mean_cell_throughput_Mbps": round(float(np.mean(cell_tput_vals)), 3) if cell_tput_vals else None,
        "total_network_power_kW": round(total_power_kw, 4) if total_power_kw is not None else None,
    }
    if sinr_vals:
        lin_mean = float(np.mean(np.power(10.0, np.asarray(sinr_vals) / 10.0)))
        summary["mean_sinr_linear_in_dB"] = round(10.0 * math.log10(max(lin_mean, 1e-18)), 3)

    findings: list[dict[str, Any]] = []

    # 1. Coverage hole detection.
    weak_ues = [u for u, v in rsrp_ue.items() if float(v) < min_rsrp_dBm]
    low_sinr_ues = [u for u, v in sinr_ue.items() if float(v) < min_sinr_dB]
    if weak_ues or low_sinr_ues:
        findings.append(
            {
                "type": "coverage_hole",
                "severity": "high" if len(weak_ues) >= max(2, 0.05 * max(len(rsrp_ue), 1)) else "medium",
                "weak_rsrp_ue_count": len(weak_ues),
                "weak_rsrp_ues": weak_ues[:10],
                "low_sinr_ue_count": len(low_sinr_ues),
                "low_sinr_ues": low_sinr_ues[:10],
                "threshold_rsrp_dBm": min_rsrp_dBm,
                "threshold_sinr_dB": min_sinr_dB,
            }
        )

    # 2. Sleeping-cell outage & shutdown detection.
    active_load = [int(v) for v in ues_per_cell.values() if int(v) > 0]
    median_load = float(np.median(active_load)) if active_load else 0.0
    sleeping_cells: list[str] = []
    shutdown_cells: list[str] = []
    for cid, c in cell_by_id.items():
        cname = str(c.get("name", f"cell_{cid}"))
        status = c.get("radio_unit_initial_status", "active")
        pwr = float(c.get("BS_tx_power_max_dBm", 43.0))
        load = int(ues_per_cell.get(cname, sum(1 for s in srv_id.values() if int(s) == cid)))
        tput = float(cell_tput.get(cname, 0.0))
        if status == "carrier_shutdown" or pwr <= -100.0:
            shutdown_cells.append(cname)
        elif (pwr < 25.0 and load == 0 and median_load >= 1.0) or (load == 0 and tput < 0.1 and median_load >= 2.0):
            sleeping_cells.append(cname)
        elif pwr <= 31.0 and tput < 0.35 * float(np.median(cell_tput_vals) if cell_tput_vals else 1.0):
            sleeping_cells.append(cname)
    if sleeping_cells:
        findings.append(
            {
                "type": "sleeping_cell_outage",
                "severity": "high",
                "cells": sleeping_cells,
                "shutdown_cells": shutdown_cells,
                "note": "Check BS_tx_power_max_dBm and radio_unit_initial_status on flagged cells.",
            }
        )

    # 3. Overshooting cell detection (large serving distance / excessive low downtilt).
    dists_by_cell: dict[str, list[float]] = {}
    for u, cid_raw in srv_id.items():
        if u in dist_ue:
            cname = str(cell_by_id.get(int(cid_raw), {}).get("name", f"cell_{cid_raw}"))
            dists_by_cell.setdefault(cname, []).append(float(dist_ue[u]))
    all_dists = [float(v) for v in dist_ue.values()]
    p75_dist = float(np.percentile(all_dists, 75)) if all_dists else 300.0
    overshooters: list[dict[str, Any]] = []
    for cname, ds in dists_by_cell.items():
        c = cell_by_name.get(cname, {})
        total_tilt = float(c.get("antenna_config_ver_beta_mec_downtilt_deg", 6.0)) + float(
            c.get("antenna_config_ver_beta_elec_downtilt_deg", 0.0)
        )
        pwr = float(c.get("BS_tx_power_max_dBm", 43.0))
        if (float(np.max(ds)) > max(1.45 * p75_dist, 420.0) and total_tilt <= 4.0) or (
            pwr >= 46.0 and float(np.mean(ds)) > 1.2 * (float(np.mean(all_dists)) if all_dists else 200.0)
        ):
            overshooters.append(
                {
                    "cell": cname,
                    "max_serving_dist_m": round(float(np.max(ds)), 1),
                    "mean_serving_dist_m": round(float(np.mean(ds)), 1),
                    "total_downtilt_deg": round(total_tilt, 2),
                    "tx_power_dBm": round(pwr, 2),
                }
            )
    if overshooters:
        findings.append(
            {
                "type": "overshooting_cell",
                "severity": "high",
                "cells": overshooters,
                "hint": "Increase electrical downtilt or reduce BS_tx_power_max_dBm slightly to curb neighbor interference.",
            }
        )

    # 4. Pilot pollution and handover ping-pong risk.
    pilot_polluted_ues: list[str] = []
    ping_pong_ues: list[str] = []
    for u, per_cell in rsrp_mat.items():
        if not isinstance(per_cell, dict) or len(per_cell) < 2:
            continue
        vals = sorted((float(v) for v in per_cell.values()), reverse=True)
        if len(vals) >= 3 and vals[0] - vals[2] <= 5.0:
            pilot_polluted_ues.append(u)
        if vals[0] - vals[1] <= 2.0:
            ping_pong_ues.append(u)
    if pilot_polluted_ues:
        findings.append(
            {
                "type": "pilot_pollution",
                "severity": "medium",
                "ue_count": len(pilot_polluted_ues),
                "ues": pilot_polluted_ues[:10],
            }
        )
    if ping_pong_ues:
        findings.append(
            {
                "type": "handover_ping_pong_risk",
                "severity": "medium",
                "ue_count": len(ping_pong_ues),
                "ues": ping_pong_ues[:10],
            }
        )

    # 5. PCI collisions / mod-3 / mod-30 conflicts.
    pci_conflicts = detect_pci_conflicts(cells)
    if pci_conflicts["exact_collisions"] or pci_conflicts["mod3_conflicts"] or pci_conflicts["mod30_conflicts"]:
        findings.append(
            {
                "type": "pci_collision",
                "severity": "high" if pci_conflicts["exact_collisions"] else "medium",
                **pci_conflicts,
            }
        )

    # 6. PRB congestion estimator using current UE distribution & configured bandwidth.
    congested_cells: list[dict[str, Any]] = []
    energy_candidates: list[dict[str, Any]] = []
    for cid, c in cell_by_id.items():
        cname = str(c.get("name", f"cell_{cid}"))
        if c.get("radio_unit_initial_status", "active") == "carrier_shutdown" or float(
            c.get("BS_tx_power_max_dBm", 43.0)
        ) <= -100.0:
            continue
        load = int(ues_per_cell.get(cname, sum(1 for s in srv_id.values() if int(s) == cid)))
        bw = float(c.get("dl_bandwidth_MHz", 20.0))
        served_sinrs = [float(sinr_ue[u]) for u, s in srv_id.items() if int(s) == cid and u in sinr_ue]
        avg_sinr = float(np.mean(served_sinrs)) if served_sinrs else 5.0
        est_cap = shannon_capacity_mbps(bw, avg_sinr)
        demand = load * target_rate_Mbps
        util_est = demand / max(est_cap, 1e-6)
        if util_est >= 0.85 or (
            load >= max(6, int(2.0 * max(median_load, 1.0))) and bw <= 20.0
        ):
            congested_cells.append(
                {
                    "cell": cname,
                    "ue_count": load,
                    "dl_bandwidth_MHz": bw,
                    "est_capacity_Mbps": round(est_cap, 2),
                    "est_demand_Mbps": round(demand, 2),
                    "est_prb_utilization": round(min(util_est, 2.0), 3),
                }
            )
        elif load <= 2 and (total_power_kw is not None):
            energy_candidates.append(
                {
                    "cell": cname,
                    "ue_count": load,
                    "dl_bandwidth_MHz": bw,
                    "tx_power_dBm": round(float(c.get("BS_tx_power_max_dBm", 43.0)), 2),
                }
            )
    if congested_cells:
        findings.append(
            {
                "type": "prb_congestion",
                "severity": "high",
                "cells": congested_cells,
            }
        )
    if energy_candidates:
        findings.append(
            {
                "type": "energy_saving_candidate",
                "severity": "low",
                "cells": energy_candidates,
                "hint": "Evaluate carrier_shutdown or pairing with coverage cell while guarding p10 throughput/RSRP.",
            }
        )

    return {
        "summary": summary,
        "findings": findings,
        "finding_types": [f["type"] for f in findings],
        "shutdown_cells": shutdown_cells,
    }


def _extract_scalar_network_power_kw(
    net_pwr_block: Any,
    radio_pwr_ep: dict[str, Any],
) -> float | None:
    if isinstance(net_pwr_block, (int, float)):
        return float(net_pwr_block)
    if isinstance(net_pwr_block, dict) and net_pwr_block:
        vals = []
        for v in net_pwr_block.values():
            if isinstance(v, (int, float)):
                vals.append(float(v))
            elif isinstance(v, dict):
                vals.extend(float(x) for x in v.values() if isinstance(x, (int, float)))
        if vals:
            return float(np.mean(vals))
    if radio_pwr_ep:
        return float(sum(float(v) for v in radio_pwr_ep.values()))
    return None
