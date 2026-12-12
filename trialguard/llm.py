"""Structured-output LLM client over any OpenAI-compatible endpoint (FR-4)."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx

from .models import Usage

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_USD_PER_MTOK_IN = 0.30
DEFAULT_USD_PER_MTOK_OUT = 2.50


class LLMError(RuntimeError):
    """The endpoint failed or returned an unusable response."""


class LLMClient(Protocol):
    def complete_json(self, prompt: str, schema: dict) -> tuple[dict, Usage]: ...


class OpenAICompatibleClient:
    """Uses /chat/completions with a strict json_schema response format."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        usd_per_mtok_in: float | None = None,
        usd_per_mtok_out: float | None = None,
        reasoning_effort: str | None = None,
    ) -> None:
        self._client = client if client is not None else httpx.Client(timeout=120.0)
        self.base_url = (
            base_url or os.getenv("TRIALGUARD_LLM_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("TRIALGUARD_LLM_API_KEY")
        self.model = model or os.getenv("TRIALGUARD_LLM_MODEL") or DEFAULT_MODEL
        self.usd_per_mtok_in = _env_float(
            "TRIALGUARD_LLM_USD_PER_MTOK_IN", DEFAULT_USD_PER_MTOK_IN, usd_per_mtok_in
        )
        self.usd_per_mtok_out = _env_float(
            "TRIALGUARD_LLM_USD_PER_MTOK_OUT", DEFAULT_USD_PER_MTOK_OUT, usd_per_mtok_out
        )
        if reasoning_effort is None:
            reasoning_effort = os.getenv("TRIALGUARD_LLM_REASONING_EFFORT", "none")
        self.reasoning_effort = reasoning_effort

    def complete_json(self, prompt: str, schema: dict) -> tuple[dict, Usage]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "outcomes", "schema": schema, "strict": True},
            },
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc

        if response.status_code >= 400:
            raise LLMError(f"LLM request failed with HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("LLM response was not valid JSON") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response had no choices[0].message.content") from exc

        parsed = _parse_content(content)
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        usd = (
            input_tokens / 1_000_000 * self.usd_per_mtok_in
            + output_tokens / 1_000_000 * self.usd_per_mtok_out
        )
        return parsed, Usage(input_tokens=input_tokens, output_tokens=output_tokens, usd=usd)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers


def _parse_content(content: Any) -> dict:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    if not isinstance(content, str):
        raise ValueError("LLM message content was not text")
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("LLM message content was not a JSON object")
    return parsed


def _env_float(name: str, default: float, explicit: float | None) -> float:
    if explicit is not None:
        return explicit
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default
