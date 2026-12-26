"""OpenAI-compatible Chat Completions client for Qwen/Qwen3.6-35B-A3B.

Supports native tool/function calling (`tools` -> structured `tool_calls`),
deterministic seeds, configurable endpoint URL and model ID (required for
Stage 3 Agent Final evaluation where organizers supply their vLLM endpoint).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .schemas import DEFAULT_BASE_MODEL, DEFAULT_SEED


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict[str, Any]]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_message: dict[str, Any] | None = None


class LLMClientError(RuntimeError):
    """Raised when the LLM endpoint fails or returns an invalid payload."""


class OpenAICompatLLM:
    """Zero-dependency client for vLLM / SGLang / OpenRouter / OpenAI-compatible APIs."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
        seed: int = DEFAULT_SEED,
        timeout_s: float = 180.0,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://localhost:8000/v1"
        ).rstrip("/")
        self.api_key = (
            api_key
            if api_key is not None
            else os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        )
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_BASE_MODEL
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.seed = seed
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.extra_body = dict(extra_body or {})

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        payload.update(self.extra_body)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                return _parse_chat_completion(data)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(1.5 * (2 ** attempt))
                    last_err = LLMClientError(f"LLM HTTP {exc.code}: {detail}")
                    continue
                raise LLMClientError(f"LLM HTTP {exc.code}: {detail}") from exc
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(1.5 * (2 ** attempt))
                    last_err = LLMClientError(f"LLM network error: {exc}")
                    continue
                raise LLMClientError(f"LLM network error: {exc}") from exc
        raise last_err or LLMClientError("LLM request failed.")


def _parse_chat_completion(data: dict[str, Any]) -> LLMResponse:
    choices = data.get("choices") or []
    if not choices:
        raise LLMClientError(f"LLM response contained no choices: {data}")
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    tool_calls = msg.get("tool_calls") or []
    usage = data.get("usage") or {}
    raw_msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        raw_msg["tool_calls"] = tool_calls
    return LLMResponse(
        content=str(content),
        tool_calls=list(tool_calls),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        raw_message=raw_msg,
    )
