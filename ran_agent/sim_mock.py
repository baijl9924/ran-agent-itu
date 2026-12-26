"""Offline synthetic 5G NR network simulator implementing the GiuliaAPI contract.

IMPORTANT: This module is strictly for offline unit tests, CI checks, and local
ablation benchmarks prior to receiving a GiuliaAPI key. It is NEVER imported or
used by the live GiuliaAPI agent during competition runs, in strict compliance
with FAQ #37707 point 5.
"""

from __future__ import annotations

import copy
import math
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .rf_physics import (
    antenna_horizontal_attenuation_db,
    antenna_vertical_attenuation_db,
    calculate_path_loss_db,
    dbm_to_mw,
    dbm_to_w,
    shannon_capacity_mbps,
)
from .schemas import (
    CELL_OFF_POWER_DBM,
    GIULIA_LINK_DIRECTIONS,
    GIULIA_SCENARIO_MODELS,
    GIULIA_UE_DISTRIBUTIONS,
)


@dataclass
class SimState:
    sim_id: str
    scenario_model: str
    ue_distribution: str
    link_direction: str
    number_of_episodes: int
    number_of_steps: int
    cells: list[dict[str, Any]]
    ue_config: dict[str, Any]
    ue_positions: dict[int, list[dict[str, Any]]]
    completed: bool = False
    results: dict[str, Any] | None = None
    carrier_cfg: list[dict[str, Any]] = field(default_factory=list)


class MockGiuliaServer:
    """In-memory deterministic 5G NR simulator matching GiuliaAPI REST endpoints."""

    def __init__(self, seed: int = 42, num_sites: int = 7, isd_m: float = 400.0, ues_per_ep: int = 42) -> None:
        self.seed = seed
        self.num_sites = num_sites
        self.isd_m = isd_m
        self.ues_per_ep = ues_per_ep
        self._sims: dict[str, SimState] = {}
        self._latest_sim_id: str | None = None
        self._scenarios: dict[str, dict[str, Any]] = {}
        self._rng = np.random.default_rng(seed)

    def register_scenario(
        self,
        scenario_id: str,
        scenario_model: str = "ITU_R_M2135_UMa",
        ue_distribution: str = "uniform",
        link_direction: str = "downlink",
        faults: list[dict[str, Any]] | None = None,
        seed: int | None = None,
        ues_per_ep: int | None = None,
    ) -> None:
        self._scenarios[scenario_id] = {
            "scenario_model": scenario_model,
            "ue_distribution": ue_distribution,
            "link_direction": link_direction,
            "faults": copy.deepcopy(faults or []),
            "seed": self.seed if seed is None else seed,
            "ues_per_ep": self.ues_per_ep if ues_per_ep is None else ues_per_ep,
        }

    def transport(self, method: str, path: str, payload: dict[str, Any] | None) -> dict[str, Any]:
        if method == "GET" and path == "/me":
            return {
                "authenticated": True,
                "simulation_quota": {
                    "unit": "simulation_steps",
                    "limit": None,
                    "used": 0,
                    "remaining": None,
                    "day": "2026-12-26",
                },
            }
        if method != "POST" or not path.startswith("/api/"):
            raise ValueError(f"Unsupported mock request: {method} {path}")
        tool = path[len("/api/") :]
        args = payload or {}
        handler = getattr(self, f"_tool_{tool}", None)
        if handler is None:
            raise ValueError(f"Unknown mock GiuliaAPI tool: {tool}")
        return handler(args)

    def _build_default_cells(self, scenario_model: str) -> list[dict[str, Any]]:
        # Site 0 at origin + hexagonal ring(s).
        site_coords: list[tuple[float, float]] = [(0.0, 0.0)]
        for k in range(min(self.num_sites - 1, 6)):
            ang = math.radians(60.0 * k)
            site_coords.append((self.isd_m * math.cos(ang), self.isd_m * math.sin(ang)))
        if self.num_sites > 7:
            for k in range(self.num_sites - 7):
                ang = math.radians(30.0 + 30.0 * k)
                site_coords.append((1.75 * self.isd_m * math.cos(ang), 1.75 * self.isd_m * math.sin(ang)))

        h_bs = 10.0 if scenario_model == "ITU_R_M2135_UMi" else 25.0
        tx_pwr = 41.0 if scenario_model == "ITU_R_M2135_UMi" else 43.0
        cells: list[dict[str, Any]] = []
        cid = 0
        for sid, (sx, sy) in enumerate(site_coords):
            for sec_idx, bearing in enumerate((30.0, 150.0, -90.0)):
                cells.append(
                    {
                        "ID": cid,
                        "name": f"cell_{cid}",
                        "site_ID": sid,
                        "site_name": f"site_{sid}",
                        "position_x_m": round(sx, 2),
                        "position_y_m": round(sy, 2),
                        "position_z_m": h_bs,
                        "radio_unit_ID": cid,
                        "radio_unit_type": "micro" if scenario_model == "ITU_R_M2135_UMi" else "macro",
                        "radio_unit_initial_status": "active",
                        "bbu_ID": sid,
                        "bbu_type": "centralized",
                        "PCI": (sid * 3 + sec_idx) % 504,
                        "BS_tx_power_max_dBm": tx_pwr,
                        "dl_carrier_frequency_GHz": 3.5 if "38_901" in scenario_model else 2.0,
                        "dl_bandwidth_MHz": 20.0,
                        "antenna_config_max_gain_dBi": 17.0,
                        "antenna_config_hor_phi_3dB_deg": 65.0,
                        "antenna_config_hor_alpha_mec_bearing_deg": bearing,
                        "antenna_config_hor_alpha_elec_bearing_deg": 0.0,
                        "antenna_config_ver_theta_3dB_deg": 10.0,
                        "antenna_config_ver_beta_mec_downtilt_deg": 6.0,
                        "antenna_config_ver_beta_elec_downtilt_deg": 2.0,
                        "antenna_config_hor_A_m_dB": 30.0,
                        "antenna_config_ver_SLA_dB": 30.0,
                    }
                )
                cid += 1
        return cells

    def _build_default_carrier_cfg(self, cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "ID": c["ID"],
                "name": c["name"],
                "site_ID": c["site_ID"],
                "site_name": c["site_name"],
                "cell_role": "coverage",
                "paired_cell": [],
                "radio_enable_carrier_shutdown": False,
                "carrier_shutdown_currentCell_usage_threshold": 0.1,
                "carrier_wakeUp_pairedCell__currentCell_usage_threshold": 0.4,
            }
            for c in cells
        ]

    def _build_ues(
        self,
        ue_distribution: str,
        episodes: int,
        seed: int,
        ues_per_ep: int,
        hotspot_cell_xy: tuple[float, float] | None = None,
    ) -> dict[int, list[dict[str, Any]]]:
        rng = np.random.default_rng(seed)
        radius = self.isd_m * (1.35 if self.num_sites <= 7 else 2.0)
        ep_map: dict[int, list[dict[str, Any]]] = {}
        for ep in range(episodes):
            ues = []
            for i in range(ues_per_ep):
                if ue_distribution == "uniform_with_hotspots" and i < ues_per_ep // 3:
                    hx, hy = hotspot_cell_xy or (120.0, 60.0)
                    x = float(rng.normal(hx, 60.0))
                    y = float(rng.normal(hy, 60.0))
                elif ue_distribution == "grid":
                    side = max(int(math.ceil(math.sqrt(ues_per_ep))), 2)
                    gx = (i % side) / (side - 1) * 2.0 - 1.0
                    gy = (i // side) / (side - 1) * 2.0 - 1.0
                    x = gx * radius * 0.85
                    y = gy * radius * 0.85
                else:
                    r = radius * math.sqrt(float(rng.random()))
                    th = 2.0 * math.pi * float(rng.random())
                    x = r * math.cos(th)
                    y = r * math.sin(th)
                ues.append(
                    {
                        "name": f"UE_{i}",
                        "position_x_m": round(x, 2),
                        "position_y_m": round(y, 2),
                        "position_z_m": 1.5,
                        "category": "default",
                        "noise_figure_dB": 9.0,
                        "UE_tx_power_max_dBm": 23.0,
                        "ue_target_rate_Mbps": 5.0,
                    }
                )
            ep_map[ep] = ues
        return ep_map

    def _apply_faults(self, cells: list[dict[str, Any]], faults: list[dict[str, Any]]) -> tuple[float, float] | None:
        hotspot_xy: tuple[float, float] | None = None
        by_name = {c["name"]: c for c in cells}
        for f in faults:
            target = f.get("cell")
            if target not in by_name:
                continue
            c = by_name[target]
            ftype = f["type"]
            if ftype == "sleeping_cell_outage":
                c["BS_tx_power_max_dBm"] = float(f.get("power_dBm", 16.0))
            elif ftype == "carrier_shutdown_fault":
                c["radio_unit_initial_status"] = "carrier_shutdown"
            elif ftype == "coverage_hole":
                c["BS_tx_power_max_dBm"] = float(f.get("power_dBm", 29.0))
            elif ftype == "overshooting_cell":
                c["BS_tx_power_max_dBm"] = float(f.get("power_dBm", 49.0))
                c["antenna_config_ver_beta_elec_downtilt_deg"] = float(f.get("elec_tilt_deg", -4.0))
                c["antenna_config_ver_beta_mec_downtilt_deg"] = float(f.get("mec_tilt_deg", 1.0))
            elif ftype == "pci_collision":
                c["PCI"] = int(f.get("pci", by_name.get(f.get("collide_with", "cell_0"), c)["PCI"]))
            elif ftype == "prb_congestion":
                c["dl_bandwidth_MHz"] = float(f.get("bandwidth_MHz", 5.0))
                ang = math.radians(float(c["antenna_config_hor_alpha_mec_bearing_deg"]))
                hotspot_xy = (
                    c["position_x_m"] + 130.0 * math.cos(ang),
                    c["position_y_m"] + 130.0 * math.sin(ang),
                )
            elif ftype == "energy_overprovision":
                c["BS_tx_power_max_dBm"] = float(f.get("power_dBm", 48.0))
        return hotspot_xy

    def _get_state(self, sim_id: str | None) -> SimState:
        sid = sim_id or self._latest_sim_id
        if not sid or sid not in self._sims:
            raise ValueError(f"Simulation '{sid}' not found.")
        return self._sims[sid]

    def _tool_create_simulation(self, args: dict[str, Any]) -> dict[str, Any]:
        sm = args["scenario_model"]
        ud = args["ue_distribution"]
        ld = args["link_direction"]
        if sm not in GIULIA_SCENARIO_MODELS:
            raise ValueError(f"Invalid scenario_model: {sm}")
        if ud not in GIULIA_UE_DISTRIBUTIONS:
            raise ValueError(f"Invalid ue_distribution: {ud}")
        if ld not in GIULIA_LINK_DIRECTIONS:
            raise ValueError(f"Invalid link_direction: {ld}")
        ep = int(args.get("number_of_episodes", 1))
        st = int(args.get("number_of_steps", 1))
        sid = f"{sm}_{ud}_{uuid.uuid4().hex[:8]}"
        cells = self._build_default_cells(sm)
        self._sims[sid] = SimState(
            sim_id=sid,
            scenario_model=sm,
            ue_distribution=ud,
            link_direction=ld,
            number_of_episodes=ep,
            number_of_steps=st,
            cells=cells,
            ue_config={
                "noise_figure_dB": 9.0,
                "UE_tx_power_max_dBm": 23.0,
                "ue_target_rate_Mbps": 5.0,
                "traffic_generation_model": "strict_prb_fair_per_cell_beam",
            },
            ue_positions=self._build_ues(ud, ep, self.seed, self.ues_per_ep),
            carrier_cfg=self._build_default_carrier_cfg(cells),
        )
        self._latest_sim_id = sid
        return {"sim_id": sid, "evicted_sim_ids": []}

    def _tool_load_scenario(self, args: dict[str, Any]) -> dict[str, Any]:
        sc_id = args["scenario_id"]
        if sc_id not in self._scenarios:
            raise ValueError(f"Scenario '{sc_id}' not registered.")
        spec = self._scenarios[sc_id]
        cells = self._build_default_cells(spec["scenario_model"])
        hotspot_xy = self._apply_faults(cells, spec["faults"])
        sid = f"{sc_id}_{uuid.uuid4().hex[:8]}"
        self._sims[sid] = SimState(
            sim_id=sid,
            scenario_model=spec["scenario_model"],
            ue_distribution=spec["ue_distribution"],
            link_direction=spec["link_direction"],
            number_of_episodes=1,
            number_of_steps=1,
            cells=cells,
            ue_config={
                "noise_figure_dB": 9.0,
                "UE_tx_power_max_dBm": 23.0,
                "ue_target_rate_Mbps": 5.0,
                "traffic_generation_model": "strict_prb_fair_per_cell_beam",
            },
            ue_positions=self._build_ues(
                spec["ue_distribution"], 1, spec["seed"], spec["ues_per_ep"], hotspot_cell_xy=hotspot_xy
            ),
            carrier_cfg=self._build_default_carrier_cfg(cells),
        )
        self._latest_sim_id = sid
        return {"sim_id": sid, "number_of_episodes": 1, "number_of_steps": 1}

    def _tool_list_simulations(self, _args: dict[str, Any]) -> dict[str, Any]:
        return {
            "simulations": [
                {"sim_id": s.sim_id, "completed": s.completed, "scenario_model": s.scenario_model}
                for s in self._sims.values()
            ],
            "latest_sim_id": self._latest_sim_id,
        }

    def _tool_clone_simulation(self, args: dict[str, Any]) -> dict[str, Any]:
        src = self._get_state(args.get("source_sim_id"))
        new_ep = int(args.get("number_of_episodes") or src.number_of_episodes)
        sid = f"{src.scenario_model}_{uuid.uuid4().hex[:8]}"
        self._sims[sid] = SimState(
            sim_id=sid,
            scenario_model=src.scenario_model,
            ue_distribution=src.ue_distribution,
            link_direction=src.link_direction,
            number_of_episodes=new_ep,
            number_of_steps=src.number_of_steps,
            cells=copy.deepcopy(src.cells),
            ue_config=copy.deepcopy(src.ue_config),
            ue_positions=copy.deepcopy(src.ue_positions),
            completed=False,
            results=None,
            carrier_cfg=copy.deepcopy(src.carrier_cfg),
        )
        self._latest_sim_id = sid
        return {"sim_id": sid, "cloned_from": src.sim_id, "evicted_sim_ids": []}

    def _tool_delete_simulation(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        del self._sims[st.sim_id]
        if self._latest_sim_id == st.sim_id:
            self._latest_sim_id = next(iter(self._sims), None)
        return {"sim_id": st.sim_id}

    def _tool_get_engineering_parameters(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        cell_filter = set(args.get("cells") or [])
        param_filter = list(args.get("parameters") or [])
        rows = []
        for c in st.cells:
            if cell_filter and c["name"] not in cell_filter and "all" not in cell_filter:
                continue
            if param_filter:
                row = {"name": c["name"], "ID": c["ID"]}
                for p in param_filter:
                    if p in c:
                        row[p] = c[p]
                rows.append(row)
            else:
                rows.append(copy.deepcopy(c))
        return {"sim_id": st.sim_id, "data": rows}

    def _tool_set_engineering_parameter(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if st.completed:
            raise ValueError(f"Simulation '{st.sim_id}' is completed and immutable.")
        param = args["parameter"]
        val = args["value"]
        mode = args.get("mode", "set")
        targets = args.get("cells") or ["all"]
        target_set = set(targets)
        updated = []
        for c in st.cells:
            if "all" in target_set or c["name"] in target_set:
                if mode == "delta":
                    c[param] = float(c.get(param, 0.0)) + float(val)
                else:
                    c[param] = val
                updated.append(c["name"])
        return {"sim_id": st.sim_id, "applied": f"{len(updated)} cells: {param} ({mode}) = {val}"}

    def _tool_get_carrier_management_config(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        cell_filter = set(args.get("cells") or [])
        data = [
            copy.deepcopy(row)
            for row in st.carrier_cfg
            if not cell_filter or row["name"] in cell_filter
        ]
        return {"sim_id": st.sim_id, "data": data}

    def _tool_set_carrier_management_config(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if st.completed:
            raise ValueError(f"Simulation '{st.sim_id}' is completed and immutable.")
        by_name = {row["name"]: row for row in st.carrier_cfg}
        cell_by_name = {c["name"]: c for c in st.cells}
        updated_cells = []
        for upd in args["updates"]:
            cname = upd["cell"]
            if cname not in by_name:
                continue
            for k, v in upd.items():
                if k != "cell":
                    by_name[cname][k] = v
            if upd.get("radio_enable_carrier_shutdown") is True and by_name[cname].get("cell_role") == "capacity":
                cell_by_name[cname]["radio_unit_initial_status"] = "carrier_shutdown"
            elif upd.get("radio_enable_carrier_shutdown") is False:
                cell_by_name[cname]["radio_unit_initial_status"] = "active"
            updated_cells.append(cname)
        return {"sim_id": st.sim_id, "updated_cells": updated_cells}

    def _tool_set_ue_parameter(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if st.completed:
            raise ValueError(f"Simulation '{st.sim_id}' is completed and immutable.")
        param = args["parameter"]
        val = args["value"]
        mode = args.get("mode", "set")
        if mode == "delta":
            st.ue_config[param] = float(st.ue_config.get(param, 0.0)) + float(val)
        else:
            st.ue_config[param] = val
        return {"sim_id": st.sim_id, "applied": f"{param} ({mode}) = {st.ue_config[param]}"}

    def _tool_get_ue_parameters(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if not st.completed:
            raise ValueError("Simulation must be run before calling get_ue_parameters.")
        eps = args.get("episodes") or sorted(st.ue_positions.keys())
        data = {f"episode_{ep}": copy.deepcopy(st.ue_positions[ep]) for ep in eps if ep in st.ue_positions}
        return {"sim_id": st.sim_id, "data": data}

    def _tool_get_available_results(self, _args: dict[str, Any]) -> dict[str, Any]:
        from .schemas import GIULIA_KPI_NAMES

        return {"kpis": list(GIULIA_KPI_NAMES)}

    def _tool_run_simulation(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if st.completed:
            raise ValueError(f"Simulation '{st.sim_id}' already completed; clone it first.")
        results: dict[str, dict[str, Any]] = {
            "RSRP_ue_to_cell_dBm": {},
            "RS_sinr_ue_to_cell_dB": {},
            "best_serving_cell_coupling_gain_dB": {},
            "best_serving_cell_distance_3d_m": {},
            "best_serving_rsrp_per_ue_dBm": {},
            "best_serving_cell_ID": {},
            "cell_throughput_Mbps": {},
            "power_consumption_per_radio_unit_incl_bbu_kW": {},
            "total_network_power_consumption_kW": {},
            "ue_throughput_Mbps": {},
            "ues_per_cell": {},
        }

        # Precompute PCI collision penalties per cell.
        pci_penalty: dict[int, float] = {c["ID"]: 0.0 for c in st.cells}
        active_cells = [
            c
            for c in st.cells
            if c.get("radio_unit_initial_status", "active") != "carrier_shutdown"
            and float(c["BS_tx_power_max_dBm"]) > CELL_OFF_POWER_DBM + 100.0
        ]
        for i in range(len(active_cells)):
            for j in range(i + 1, len(active_cells)):
                a, b = active_cells[i], active_cells[j]
                if a["PCI"] == b["PCI"]:
                    pci_penalty[a["ID"]] += 3.0
                    pci_penalty[b["ID"]] += 3.0
                elif a["PCI"] % 3 == b["PCI"] % 3:
                    d = math.hypot(a["position_x_m"] - b["position_x_m"], a["position_y_m"] - b["position_y_m"])
                    if d <= 550.0:
                        pci_penalty[a["ID"]] += 0.6
                        pci_penalty[b["ID"]] += 0.6

        nf_db = float(st.ue_config.get("noise_figure_dB", 9.0))
        target_rate = float(st.ue_config.get("ue_target_rate_Mbps", 5.0))
        traffic_mode = str(st.ue_config.get("traffic_generation_model", "strict_prb_fair_per_cell_beam"))

        for ep in range(st.number_of_episodes):
            ep_key = f"episode_{ep}"
            ues = st.ue_positions.get(ep, st.ue_positions[0])
            rsrp_mat: dict[str, dict[str, float]] = {}
            best_cell_map: dict[str, int] = {}
            best_rsrp_map: dict[str, float] = {}
            best_dist_map: dict[str, float] = {}
            best_cg_map: dict[str, float] = {}
            sinr_map: dict[str, float] = {}
            served_by: dict[int, list[str]] = {c["ID"]: [] for c in st.cells}

            for u in ues:
                uname = u["name"]
                ux, uy, uz = float(u["position_x_m"]), float(u["position_y_m"]), float(u["position_z_m"])
                per_cell_rsrp: dict[str, float] = {}
                per_cell_cg: dict[str, float] = {}
                per_cell_d3d: dict[str, float] = {}

                for c in active_cells:
                    dx = ux - float(c["position_x_m"])
                    dy = uy - float(c["position_y_m"])
                    d2d = max(math.hypot(dx, dy), 10.0)
                    h_bs = float(c["position_z_m"])
                    d3d = math.hypot(d2d, h_bs - uz)
                    az = math.degrees(math.atan2(dy, dx))
                    el = math.degrees(math.atan2(h_bs - uz, d2d))
                    total_tilt = float(c["antenna_config_ver_beta_mec_downtilt_deg"]) + float(
                        c["antenna_config_ver_beta_elec_downtilt_deg"]
                    )
                    g_hor = antenna_horizontal_attenuation_db(
                        az,
                        float(c["antenna_config_hor_alpha_mec_bearing_deg"])
                        + float(c["antenna_config_hor_alpha_elec_bearing_deg"]),
                        float(c["antenna_config_hor_phi_3dB_deg"]),
                        float(c["antenna_config_hor_A_m_dB"]),
                    )
                    g_ver = antenna_vertical_attenuation_db(
                        el,
                        total_tilt,
                        float(c["antenna_config_ver_theta_3dB_deg"]),
                        float(c["antenna_config_ver_SLA_dB"]),
                    )
                    pl_db = calculate_path_loss_db(
                        st.scenario_model,
                        d2d,
                        float(c["dl_carrier_frequency_GHz"]),
                        h_bs,
                        uz,
                        los=(d2d < 180.0),
                    )
                    cg_db = float(c["antenna_config_max_gain_dBi"]) + g_hor + g_ver - pl_db
                    rsrp = float(c["BS_tx_power_max_dBm"]) + cg_db
                    per_cell_rsrp[c["name"]] = round(rsrp, 3)
                    per_cell_cg[c["name"]] = round(cg_db, 3)
                    per_cell_d3d[c["name"]] = round(d3d, 2)

                rsrp_mat[uname] = per_cell_rsrp
                if not per_cell_rsrp:
                    best_cell_map[uname] = -1
                    best_rsrp_map[uname] = -140.0
                    best_dist_map[uname] = 9999.0
                    best_cg_map[uname] = -160.0
                    sinr_map[uname] = -30.0
                    continue

                srv_name = max(per_cell_rsrp, key=per_cell_rsrp.get)
                srv_obj = next(c for c in active_cells if c["name"] == srv_name)
                srv_id = int(srv_obj["ID"])
                bw_mhz = float(srv_obj["dl_bandwidth_MHz"])
                noise_dbm = -174.0 + 10.0 * math.log10(max(bw_mhz, 0.1) * 1e6) + nf_db
                sig_mw = dbm_to_mw(per_cell_rsrp[srv_name])
                intf_mw = sum(dbm_to_mw(v) for cname, v in per_cell_rsrp.items() if cname != srv_name)
                sinr_db = 10.0 * math.log10(max(sig_mw, 1e-18) / (intf_mw + dbm_to_mw(noise_dbm)))
                sinr_db -= pci_penalty.get(srv_id, 0.0)

                best_cell_map[uname] = srv_id
                best_rsrp_map[uname] = per_cell_rsrp[srv_name]
                best_dist_map[uname] = per_cell_d3d[srv_name]
                best_cg_map[uname] = per_cell_cg[srv_name]
                sinr_map[uname] = round(sinr_db, 3)
                served_by[srv_id].append(uname)

            # Throughput and power calculations.
            ue_tput_map: dict[str, float] = {u["name"]: 0.0 for u in ues}
            cell_tput_map: dict[str, float] = {}
            ues_per_cell_map: dict[str, int] = {}
            radio_pwr_map: dict[str, float] = {}

            for c in st.cells:
                cid = int(c["ID"])
                cname = c["name"]
                connected = served_by[cid]
                ues_per_cell_map[cname] = len(connected)
                is_off = (
                    c.get("radio_unit_initial_status", "active") == "carrier_shutdown"
                    or float(c["BS_tx_power_max_dBm"]) <= CELL_OFF_POWER_DBM + 100.0
                )
                if is_off:
                    cell_tput_map[cname] = 0.0
                    radio_pwr_map[f"radio_{cid}"] = 0.08  # Deep sleep standby kW
                    continue

                bw_mhz = float(c["dl_bandwidth_MHz"])
                tx_w = dbm_to_w(float(c["BS_tx_power_max_dBm"]))
                if connected:
                    share_bw = bw_mhz / len(connected)
                    total_c = 0.0
                    for uname in connected:
                        cap = shannon_capacity_mbps(share_bw, sinr_map[uname])
                        if traffic_mode == "rate_requirement":
                            thr = min(cap, target_rate)
                        else:
                            thr = cap
                        ue_tput_map[uname] = round(thr, 3)
                        total_c += thr
                    cell_tput_map[cname] = round(total_c, 3)
                    load_frac = min(len(connected) / 6.0, 1.0)
                else:
                    cell_tput_map[cname] = 0.0
                    load_frac = 0.05

                # Linear PA + static radio/BBU power model (kW).
                pwr_kw = 0.28 + 0.012 * tx_w * (0.35 + 0.65 * load_frac) * (bw_mhz / 20.0) ** 0.3
                radio_pwr_map[f"radio_{cid}"] = round(pwr_kw, 4)

            results["RSRP_ue_to_cell_dBm"][ep_key] = rsrp_mat
            results["RS_sinr_ue_to_cell_dB"][ep_key] = sinr_map
            results["best_serving_cell_coupling_gain_dB"][ep_key] = best_cg_map
            results["best_serving_cell_distance_3d_m"][ep_key] = best_dist_map
            results["best_serving_rsrp_per_ue_dBm"][ep_key] = best_rsrp_map
            results["best_serving_cell_ID"][ep_key] = best_cell_map
            results["cell_throughput_Mbps"][ep_key] = cell_tput_map
            results["ue_throughput_Mbps"][ep_key] = ue_tput_map
            results["ues_per_cell"][ep_key] = ues_per_cell_map
            results["power_consumption_per_radio_unit_incl_bbu_kW"][ep_key] = radio_pwr_map
            results["total_network_power_consumption_kW"][ep_key] = round(sum(radio_pwr_map.values()), 4)

        st.completed = True
        st.results = results
        return {"sim_id": st.sim_id, "episodes_run": st.number_of_episodes}

    def _tool_get_results(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if not st.completed or st.results is None:
            raise ValueError("Simulation must be run before calling get_results.")
        kpis = args.get("kpis") or list(st.results.keys())
        out: dict[str, Any] = {}
        for k in kpis:
            if k in st.results:
                out[k] = copy.deepcopy(st.results[k])
        return {"sim_id": st.sim_id, "data": out}

    def _tool_get_aggregated_results(self, args: dict[str, Any]) -> dict[str, Any]:
        st = self._get_state(args.get("sim_id"))
        if not st.completed or st.results is None:
            raise ValueError("Simulation must be run before calling get_aggregated_results.")
        kpis = args.get("kpis") or list(st.results.keys())
        metrics = args.get("metrics") or ["mean"]
        group_by = args.get("group_by", "all")
        round_digits = args.get("round_digits")
        out: dict[str, Any] = {}

        for k in kpis:
            block = st.results.get(k)
            if block is None or k == "RSRP_ue_to_cell_dBm":
                continue
            if group_by == "all":
                vals = _flatten_numeric(block)
                if vals:
                    out[k] = _compute_metrics(vals, metrics, round_digits)
            elif group_by in ("cells", "ues", "radios"):
                grouped: dict[str, list[float]] = {}
                for ep_data in block.values():
                    if isinstance(ep_data, dict):
                        for entity, val in ep_data.items():
                            if isinstance(val, (int, float)):
                                grouped.setdefault(entity, []).append(float(val))
                out[k] = {ent: _compute_metrics(vs, metrics, round_digits) for ent, vs in grouped.items()}
            elif group_by == "episodes":
                out[k] = {
                    ep_k: _compute_metrics(_flatten_numeric({ep_k: ep_v}), metrics, round_digits)
                    for ep_k, ep_v in block.items()
                }
        return {"sim_id": st.sim_id, "data": out}


def _flatten_numeric(obj: Any) -> list[float]:
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [float(obj)]
    if isinstance(obj, dict):
        out: list[float] = []
        for v in obj.values():
            out.extend(_flatten_numeric(v))
        return out
    return []


def _compute_metrics(values: list[float], metrics: list[str], round_digits: int | None) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    res: dict[str, float] = {}
    for m in metrics:
        if m == "mean":
            v = float(np.mean(arr))
        elif m == "median":
            v = float(np.median(arr))
        elif m == "min":
            v = float(np.min(arr))
        elif m == "max":
            v = float(np.max(arr))
        elif m == "std":
            v = float(np.std(arr))
        elif m.startswith("p"):
            v = float(np.percentile(arr, float(m[1:])))
        else:
            continue
        res[m] = round(v, int(round_digits)) if round_digits is not None else v
    return res
