"""Structured-output LLM client over any OpenAI-compatible endpoint (FR-4)."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any, Protocol

import httpx

from .models import Usage

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_USD_PER_MTOK_IN = 0.05
DEFAULT_USD_PER_MTOK_OUT = 0.48

_ERROR_BODY_LIMIT = 1000


DEFAULT_PROVIDERS = "deepinfra/fp8,inference-net/fp8,parasail/fp8"


class LLMError(RuntimeError):
    """The endpoint failed or returned an unusable response."""


class LLMResponseError(ValueError):
    """HTTP 200 but the message content was unusable; carries billed usage."""

    def __init__(self, message: str, usage: Usage | None = None) -> None:
        super().__init__(message)
        self.usage = usage or Usage()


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
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=120.0)
        self.base_url = (
            base_url or os.getenv("TRIALGUARD_LLM_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        key = api_key if api_key is not None else os.getenv("TRIALGUARD_LLM_API_KEY")
        self._api_key = key.strip() if key else None
        self.model = model or os.getenv("TRIALGUARD_LLM_MODEL") or DEFAULT_MODEL
        self.usd_per_mtok_in = _env_float(
            "TRIALGUARD_LLM_USD_PER_MTOK_IN", DEFAULT_USD_PER_MTOK_IN, usd_per_mtok_in
        )
        self.usd_per_mtok_out = _env_float(
            "TRIALGUARD_LLM_USD_PER_MTOK_OUT", DEFAULT_USD_PER_MTOK_OUT, usd_per_mtok_out
        )
        if reasoning_effort is None:
            reasoning_effort = os.getenv("TRIALGUARD_LLM_REASONING_EFFORT", "none")
        self.reasoning_effort = reasoning_effort.strip()
        providers = os.getenv("TRIALGUARD_LLM_PROVIDERS", DEFAULT_PROVIDERS)
        self.providers = [p.strip() for p in providers.split(",") if p.strip()]

    def __enter__(self) -> "OpenAICompatibleClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleClient(base_url={self.base_url!r}, "
            f"model={self.model!r}, "
            f"api_key={'set' if self._api_key else 'unset'})"
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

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
        if "openrouter.ai" in self.base_url:
            # OpenRouter spreads one model over many hosts and quantizations, so
            # temperature 0 alone gave different extractions run to run. Pinning
            # one host with a fixed seed makes reruns comparable; the fallbacks
            # only take over when the first host errors.
            payload["seed"] = 0
            if self.providers:
                payload["provider"] = {
                    "order": self.providers,
                    "allow_fallbacks": True,
                    "require_parameters": True,
                }

        try:
            response = self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        except httpx.HTTPError as exc:
            message = str(exc).replace(self._api_key, "***") if self._api_key else str(exc)
            raise LLMError(f"LLM request failed: {message}") from None

        if response.status_code >= 400:
            body = response.text
            if self._api_key:
                body = body.replace(self._api_key, "***")
            body = body[:_ERROR_BODY_LIMIT]
            raise LLMError(
                f"LLM request failed with HTTP {response.status_code}: {body}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("LLM response was not valid JSON") from exc
        if not isinstance(data, dict):
            raise LLMError("LLM response JSON was not an object")

        usage_raw = data.get("usage")
        if not isinstance(usage_raw, dict):
            usage_raw = {}
        input_tokens = _token_count(usage_raw.get("prompt_tokens"))
        output_tokens = _token_count(usage_raw.get("completion_tokens"))
        usd = _reported_cost(usage_raw.get("cost"))
        if usd is None:
            usd = (
                input_tokens / 1_000_000 * self.usd_per_mtok_in
                + output_tokens / 1_000_000 * self.usd_per_mtok_out
            )
        usage = Usage(input_tokens=input_tokens, output_tokens=output_tokens, usd=usd)

        try:
            choice = data["choices"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("LLM response had no choices[0]", usage) from exc
        if not isinstance(choice, dict):
            raise LLMResponseError("LLM response choice was not an object", usage)
        if choice.get("finish_reason") == "length":
            raise LLMResponseError(
                "LLM response was truncated (finish_reason=length)", usage
            )
        try:
            content = choice["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMResponseError(
                "LLM response had no choices[0].message.content", usage
            ) from exc

        try:
            parsed = _parse_content(content)
        except ValueError as exc:
            raise LLMResponseError(
                f"LLM message content was not valid JSON: {exc}", usage
            ) from exc
        return parsed, usage

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers


_FENCE = re.compile(r"^```[^\n]*\n?(?P<body>.*?)```\s*$", re.DOTALL)


def _parse_content(content: Any) -> dict:
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        content = "".join(
            part["text"] for part in content if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    if not isinstance(content, str):
        raise ValueError("LLM message content was not text")
    text = content.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group("body").strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM message content was not a JSON object")
    return parsed


def _reported_cost(raw: Any) -> float | None:
    """OpenRouter bills the real price in usage.cost; prefer it over list prices."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    cost = float(raw)
    return cost if math.isfinite(cost) and cost >= 0 else None


def _token_count(raw: Any) -> int:
    if isinstance(raw, bool):
        return 0
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def _env_float(name: str, default: float, explicit: float | None) -> float:
    if explicit is not None:
        return explicit if math.isfinite(explicit) and explicit >= 0 else default
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) and value >= 0 else default
