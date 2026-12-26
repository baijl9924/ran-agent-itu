"""Pluggable GiuliaAPI REST client with read-only caching and call/quota accounting.

Matches the verified GiuliaAPI specification:
- Origin: https://platform.giuliaapi.com
- REST endpoints: POST /api/<tool_name>
- Quota endpoint: GET /me
- Auth header: X-API-Key (optional X-Workspace-ID)
- Server tiebreak efficiency: read-only results are cached per sim_id so
  identical queries never burn duplicate GiuliaAPI server calls.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from .schemas import (
    GIULIA_ORIGIN,
    GIULIA_READ_ONLY_TOOLS,
    GIULIA_TOOL_NAMES,
)

TransportFn = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]


class GiuliaAPIError(RuntimeError):
    """Raised when a GiuliaAPI request fails or returns a structured error."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GiuliaClient:
    """Thin, deterministic REST wrapper around GiuliaAPI or an injected mock transport."""

    def __init__(
        self,
        api_key: str | None = None,
        origin: str = GIULIA_ORIGIN,
        workspace_id: str | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        retry_backoff_s: float = 1.0,
        transport: TransportFn | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GIULIA_API_KEY", "")
        self.origin = origin.rstrip("/")
        self.workspace_id = workspace_id or os.environ.get("GIULIA_WORKSPACE_ID") or None
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self._transport = transport

        # Per-session efficiency counters and immutable read cache.
        self.server_calls: int = 0
        self.cache_hits: int = 0
        self.simulations_run: int = 0
        self.simulation_steps_run: int = 0
        self._latest_sim_id: str | None = None
        self._sim_episodes_steps: dict[str, tuple[int, int]] = {}
        self._completed_sims: set[str] = set()
        self._cache: dict[str, dict[str, Any]] = {}

    def reset_counters(self) -> None:
        self.server_calls = 0
        self.cache_hits = 0
        self.simulations_run = 0
        self.simulation_steps_run = 0
        self._cache.clear()
        self._completed_sims.clear()
        self._sim_episodes_steps.clear()
        self._latest_sim_id = None

    def is_completed(self, sim_id: str) -> bool:
        return sim_id in self._completed_sims

    def mark_completed(self, sim_id: str) -> None:
        self._completed_sims.add(sim_id)

    def get_quota(self) -> dict[str, Any]:
        """Call GET /me without X-Workspace-ID to inspect daily account simulation quota."""
        return self._http_request("GET", "/me", None, include_workspace=False)

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke one GiuliaAPI tool by exact documented name."""
        if tool_name not in GIULIA_TOOL_NAMES:
            raise ValueError(f"Unknown GiuliaAPI tool: {tool_name}")
        args = dict(arguments or {})

        # Resolve omitted sim_id for cache keying consistency.
        if "sim_id" in args and args["sim_id"] is None:
            del args["sim_id"]
        cache_sim_id = args.get("sim_id") or self._latest_sim_id

        if tool_name in GIULIA_READ_ONLY_TOOLS and tool_name != "list_simulations":
            cache_key = self._make_cache_key(tool_name, cache_sim_id, args)
            if cache_key in self._cache:
                self.cache_hits += 1
                return self._cache[cache_key]

        response = self._http_request("POST", f"/api/{tool_name}", args, include_workspace=True)
        self.server_calls += 1

        # Update lifecycle bookkeeping.
        sim_id = response.get("sim_id") or args.get("sim_id") or self._latest_sim_id
        if tool_name == "create_simulation" and sim_id:
            ep = int(args.get("number_of_episodes", 1))
            st = int(args.get("number_of_steps", 1))
            self._sim_episodes_steps[sim_id] = (ep, st)
            self._latest_sim_id = sim_id
        elif tool_name == "load_scenario" and sim_id:
            ep = int(response.get("number_of_episodes", 1))
            st = int(response.get("number_of_steps", 1))
            self._sim_episodes_steps[sim_id] = (ep, st)
            self._latest_sim_id = sim_id
        elif tool_name == "clone_simulation" and sim_id:
            src = args.get("source_sim_id") or self._latest_sim_id
            src_ep, src_st = self._sim_episodes_steps.get(src or "", (1, 1))
            ep = int(args.get("number_of_episodes") or src_ep)
            self._sim_episodes_steps[sim_id] = (ep, src_st)
            self._latest_sim_id = sim_id
        elif tool_name == "delete_simulation" and sim_id:
            self._invalidate_sim_cache(sim_id)
            self._completed_sims.discard(sim_id)
        elif tool_name in ("set_engineering_parameter", "set_carrier_management_config", "set_ue_parameter"):
            if sim_id:
                self._invalidate_sim_cache(sim_id)
        elif tool_name == "run_simulation" and sim_id:
            self._invalidate_sim_cache(sim_id)
            self._completed_sims.add(sim_id)
            ep, st = self._sim_episodes_steps.get(sim_id, (int(response.get("episodes_run", 1)), 1))
            ep_run = int(response.get("episodes_run", ep))
            self.simulations_run += 1
            self.simulation_steps_run += ep_run * st

        # Populate read cache only after run_simulation for result endpoints, or anytime for params.
        if tool_name in GIULIA_READ_ONLY_TOOLS and tool_name != "list_simulations":
            effective_key = self._make_cache_key(tool_name, sim_id, args)
            self._cache[effective_key] = response

        return response

    def _make_cache_key(self, tool_name: str, sim_id: str | None, args: dict[str, Any]) -> str:
        norm = dict(args)
        if sim_id is not None:
            norm["sim_id"] = sim_id
        return f"{sim_id or '*'}::{tool_name}::{json.dumps(norm, sort_keys=True)}"

    def _invalidate_sim_cache(self, sim_id: str) -> None:
        prefix = f"{sim_id}::"
        stale = [k for k in self._cache if k.startswith(prefix)]
        for k in stale:
            del self._cache[k]

    def _http_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        include_workspace: bool,
    ) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(method, path, payload)

        if not self.api_key:
            raise GiuliaAPIError(
                "GIULIA_API_KEY is not set. Request a key from megan@zindi.africa "
                "with subject 'Giulia API key request' or pass --mock for offline runs."
            )

        url = f"{self.origin}{path}"
        headers = {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
        }
        if include_workspace and self.workspace_id:
            headers["X-Workspace-ID"] = self.workspace_id

        body: bytes | None = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    last_err = GiuliaAPIError(f"HTTP {exc.code} on {path}: {detail}", exc.code)
                    continue
                raise GiuliaAPIError(f"HTTP {exc.code} on {path}: {detail}", exc.code) from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * (2 ** attempt))
                    last_err = GiuliaAPIError(f"Network error on {path}: {exc}")
                    continue
                raise GiuliaAPIError(f"Network error on {path}: {exc}") from exc
        raise last_err or GiuliaAPIError(f"Failed request to {path}")
