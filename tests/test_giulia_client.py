"""Unit tests for GiuliaClient caching, invalidation, and call accounting."""

from ran_agent.giulia_client import GiuliaClient
from ran_agent.sim_mock import MockGiuliaServer


def test_read_only_cache_saves_server_calls_and_invalidates_on_mutate():
    server = MockGiuliaServer(seed=7, num_sites=7, isd_m=400.0, ues_per_ep=20)
    client = GiuliaClient(api_key="mock", transport=server.transport)

    sid = client.call_tool(
        "create_simulation",
        {"scenario_model": "ITU_R_M2135_UMa", "ue_distribution": "uniform", "link_direction": "downlink"},
    )["sim_id"]
    assert client.server_calls == 1

    # Two identical read calls -> only 1 server call, 1 cache hit.
    p1 = client.call_tool("get_engineering_parameters", {"sim_id": sid})
    p2 = client.call_tool("get_engineering_parameters", {"sim_id": sid})
    assert p1 == p2
    assert client.server_calls == 2
    assert client.cache_hits == 1

    # Mutation invalidates cache for that sim_id.
    client.call_tool(
        "set_engineering_parameter",
        {"sim_id": sid, "parameter": "BS_tx_power_max_dBm", "value": 40.0, "cells": ["cell_0"]},
    )
    client.call_tool("get_engineering_parameters", {"sim_id": sid})
    assert client.server_calls == 4

    # run_simulation updates completed flag and step count.
    client.call_tool("run_simulation", {"sim_id": sid})
    assert client.is_completed(sid) is True
    assert client.simulations_run == 1
    assert client.simulation_steps_run == 1

    # Repeated get_results hits cache.
    client.call_tool("get_results", {"sim_id": sid})
    client.call_tool("get_results", {"sim_id": sid})
    assert client.cache_hits == 2
