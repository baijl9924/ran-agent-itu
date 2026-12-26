"""Unit tests for the offline MockGiuliaServer contract."""

import pytest

from ran_agent.schemas import GIULIA_KPI_NAMES
from ran_agent.sim_mock import MockGiuliaServer


def test_mock_giulia_full_lifecycle_and_immutability():
    server = MockGiuliaServer(seed=11, num_sites=7, isd_m=400.0, ues_per_ep=30)
    sid = server.transport(
        "POST",
        "/api/create_simulation",
        {
            "scenario_model": "ITU_R_M2135_UMa",
            "ue_distribution": "uniform",
            "link_direction": "downlink",
            "number_of_episodes": 2,
        },
    )["sim_id"]
    res = server.transport("POST", "/api/run_simulation", {"sim_id": sid})
    assert res["episodes_run"] == 2

    # Completed simulations cannot be mutated directly.
    with pytest.raises(ValueError, match="immutable"):
        server.transport(
            "POST",
            "/api/set_engineering_parameter",
            {"sim_id": sid, "parameter": "BS_tx_power_max_dBm", "value": 40.0, "cells": ["cell_0"]},
        )

    # All 11 documented KPIs are returned.
    raw = server.transport("POST", "/api/get_results", {"sim_id": sid})
    assert set(GIULIA_KPI_NAMES).issubset(set(raw["data"].keys()))

    # Clone allows modifying and re-running.
    cid = server.transport("POST", "/api/clone_simulation", {"source_sim_id": sid})["sim_id"]
    server.transport(
        "POST",
        "/api/set_engineering_parameter",
        {"sim_id": cid, "parameter": "BS_tx_power_max_dBm", "value": 40.0, "cells": ["cell_0"]},
    )
    server.transport("POST", "/api/run_simulation", {"sim_id": cid})

    agg = server.transport(
        "POST",
        "/api/get_aggregated_results",
        {"sim_id": cid, "kpis": ["ue_throughput_Mbps"], "group_by": "all", "metrics": ["mean", "p10"]},
    )
    assert "mean" in agg["data"]["ue_throughput_Mbps"]
    assert "p10" in agg["data"]["ue_throughput_Mbps"]
