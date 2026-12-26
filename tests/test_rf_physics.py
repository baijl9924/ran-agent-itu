"""Unit tests for deterministic RF physics and diagnostics."""

import math
import pytest

from ran_agent.rf_physics import (
    antenna_vertical_attenuation_db,
    calc_units,
    calculate_path_loss_db,
    dbm_to_mw,
    dbm_to_w,
    detect_pci_conflicts,
    diagnose_network_snapshot,
    estimate_downtilt_effect,
    estimate_tx_power_shift,
    link_budget,
    mw_to_dbm,
    sinr_stats,
    sum_power_dbm,
    validate_action,
    w_to_dbm,
)


def test_unit_conversions_exact():
    assert math.isclose(dbm_to_mw(30.0), 1000.0, rel_tol=1e-9)
    assert math.isclose(dbm_to_w(43.0), 19.952623, rel_tol=1e-5)
    assert math.isclose(mw_to_dbm(dbm_to_mw(37.5)), 37.5, rel_tol=1e-9)
    assert math.isclose(w_to_dbm(dbm_to_w(46.0)), 46.0, rel_tol=1e-9)
    # Two equal incoherent powers add +3.0103 dB.
    assert math.isclose(sum_power_dbm([40.0, 40.0]), 43.0103, abs_tol=1e-3)
    with pytest.raises(ValueError):
        mw_to_dbm(0.0)


def test_sinr_stats_distinguishes_db_and_linear_mean():
    st = sinr_stats([0.0, 10.0])
    assert math.isclose(st["mean_dB_arithmetic"], 5.0, abs_tol=1e-6)
    # Linear mean of (1 + 10) / 2 = 5.5 -> 7.4036 dB.
    assert math.isclose(st["mean_linear_in_dB"], 7.4036, abs_tol=1e-3)
    assert calc_units("sum_power_dbm", [30.0, 30.0])["result_dBm"] > 33.0


def test_path_loss_and_link_budget():
    pl_near = calculate_path_loss_db("ITU_R_M2135_UMa", 100.0, 2.0, 25.0, 1.5, los=True)
    pl_far = calculate_path_loss_db("ITU_R_M2135_UMa", 600.0, 2.0, 25.0, 1.5, los=True)
    pl_nlos = calculate_path_loss_db("ITU_R_M2135_UMa", 300.0, 2.0, 25.0, 1.5, los=False)
    pl_los = calculate_path_loss_db("ITU_R_M2135_UMa", 300.0, 2.0, 25.0, 1.5, los=True)
    assert pl_far > pl_near
    assert pl_nlos >= pl_los
    lb = link_budget("ITU_R_M2135_UMi", 150.0, carrier_freq_ghz=2.0, tx_power_dBm=41.0, bandwidth_MHz=20.0)
    assert lb["noise_floor_dBm"] < -90.0
    assert lb["est_shannon_capacity_Mbps"] > 0.0


def test_downtilt_attenuation_and_delta():
    # At boresight attenuation is 0 dB.
    assert math.isclose(antenna_vertical_attenuation_db(6.0, 6.0), 0.0, abs_tol=1e-9)
    # Increasing downtilt from -3 deg to +8 deg at 250 m (~5.36 deg elev) improves gain at 250 m.
    eff = estimate_downtilt_effect(distance_m=250.0, current_downtilt_deg=-3.0, new_downtilt_deg=8.0)
    assert eff["delta_gain_dB"] > 0.0
    assert eff["new_boresight_distance_m"] > 0.0


def test_validate_action_safe_bounds():
    assert validate_action("BS_tx_power_max_dBm", 43.0)["valid"] is True
    assert validate_action("BS_tx_power_max_dBm", -999.0)["valid"] is True
    assert validate_action("BS_tx_power_max_dBm", 60.0)["valid"] is False
    assert validate_action("dl_bandwidth_MHz", 40.0)["valid"] is True
    assert validate_action("unknown_param", 1.0)["valid"] is False
    assert validate_action("radio_enable_carrier_shutdown", "yes")["valid"] is False
    assert validate_action("radio_enable_carrier_shutdown", True)["valid"] is True
    assert validate_action("BS_tx_power_max_dBm", 5.0, mode="delta", current_value=47.0)["valid"] is False


def test_pci_conflicts_and_tx_power_shift_and_diagnose():
    cells = [
        {"ID": 0, "name": "cell_0", "position_x_m": 0.0, "position_y_m": 0.0, "PCI": 10, "BS_tx_power_max_dBm": 43.0, "dl_bandwidth_MHz": 20.0},
        {"ID": 1, "name": "cell_1", "position_x_m": 100.0, "position_y_m": 0.0, "PCI": 10, "BS_tx_power_max_dBm": 15.0, "dl_bandwidth_MHz": 20.0},
        {"ID": 2, "name": "cell_2", "position_x_m": 100.0, "position_y_m": 0.0, "PCI": 13, "BS_tx_power_max_dBm": 43.0, "dl_bandwidth_MHz": 5.0},
    ]
    conflicts = detect_pci_conflicts(cells)
    assert len(conflicts["exact_collisions"]) == 1
    assert len(conflicts["mod3_conflicts"]) >= 1

    raw = {
        "data": {
            "RSRP_ue_to_cell_dBm": {
                "episode_0": {
                    "UE_0": {"cell_0": -90.0, "cell_1": -91.0, "cell_2": -92.0},
                    "UE_1": {"cell_0": -115.0, "cell_1": -116.0, "cell_2": -117.0},
                }
            },
            "best_serving_rsrp_per_ue_dBm": {"episode_0": {"UE_0": -90.0, "UE_1": -115.0}},
            "RS_sinr_ue_to_cell_dB": {"episode_0": {"UE_0": -1.5, "UE_1": -4.0}},
            "best_serving_cell_ID": {"episode_0": {"UE_0": 0, "UE_1": 0}},
            "best_serving_cell_distance_3d_m": {"episode_0": {"UE_0": 200.0, "UE_1": 500.0}},
            "ue_throughput_Mbps": {"episode_0": {"UE_0": 3.0, "UE_1": 1.0}},
            "cell_throughput_Mbps": {"episode_0": {"cell_0": 4.0, "cell_1": 0.0, "cell_2": 0.0}},
            "ues_per_cell": {"episode_0": {"cell_0": 2, "cell_1": 0, "cell_2": 0}},
            "total_network_power_consumption_kW": {"episode_0": 1.5},
        }
    }
    diag = diagnose_network_snapshot({"data": cells}, raw, min_rsrp_dBm=-110.0)
    assert "coverage_hole" in diag["finding_types"]
    assert "pilot_pollution" in diag["finding_types"]
    assert "handover_ping_pong_risk" in diag["finding_types"]
    assert "pci_collision" in diag["finding_types"]
    assert "sleeping_cell_outage" in diag["finding_types"]

    shift = estimate_tx_power_shift(raw, {"data": cells}, "cell_1", delta_dB=6.0)
    assert shift["estimated_handovers"] == 2
    assert shift["est_delta_mean_rsrp_dB"] > 0.0
