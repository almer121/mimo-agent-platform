"""Gateway client for OpenAI-compatible endpoints.

The :class:`GatewayClient` is a thin wrapper around the official ``openai`` SDK
that adds three things on top of the standard chat-completions API:

1. **Combo routing** — a "combo" is a named configuration ``(model, system_prompt,
   temperature, max_tokens, ...)``.  Callers pass a combo name and the gateway
   resolves it.  This lets the rest of the platform reference a stable identifier
   (e.g. ``"researcher-fast"``) instead of hard-coding model strings.
2. **Usage tracking** — every successful call is appended to a JSONL usage log
   (``~/.mimo/usage.jsonl`` by default).  The :mod:`metrics` module reads this file.
3. **Pluggable endpoint** — by default the client points at ``http://localhost:20128/v1``,
   but any OpenAI-compatible base URL works (vLLM, llama.cpp server, LiteLLM,
   OpenAI itself, OpenRouter, ...).

Example
-------
>>> gw = GatewayClient()
>>> gw.register_combo("default", model="gpt-4o-mini", system="You are concise.")
>>> reply = gw.chat("default", "Say hi in one word.")
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    from openai import OpenAI  # type: ignore
except ImportError:  # pragma: no cover - openai is a hard runtime dep
    OpenAI = None  # type: ignore


DEFAULT_BASE_URL = "http://localhost:20128/v1"
DEFAULT_USAGE_LOG = Path.home() / ".mimo" / "usage.jsonl"


@dataclass
class Combo:
    """A named routing configuration for the gateway.

    Attributes:
        name: Stable identifier used by callers (e.g. ``"researcher-fast"``).
        model: Model name to send to the upstream endpoint.
        system: Optional system prompt prepended to every chat.
        temperature: Sampling temperature.
        max_tokens: Optional cap on completion length.
        extra: Free-form provider-specific kwargs forwarded to ``chat.completions.create``.
    """

    name: str
    model: str
    system: Optional[str] = None
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageRecord:
    """One row in the usage log."""

    id: str
    ts: float
    combo: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    ok: bool
    error: Optional[str] = None


class GatewayClient:
    """Client that routes chat requests through named combos and logs usage."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: Optional[str] = None,
        usage_log: Path | str = DEFAULT_USAGE_LOG,
    ) -> None:
        if OpenAI is None:
            raise RuntimeError(
                "openai SDK is required. Install with `pip install openai`."
            )
        self.base_url = base_url
        self.api_key = api_key or os.environ.get("MIMO_API_KEY", "EMPTY")
        self.client = OpenAI(base_url=base_url, api_key=self.api_key)
        self.usage_log = Path(usage_log)
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        self._combos: Dict[str, Combo] = {}

    # ------------------------------------------------------------------ combos
    def register_combo(
        self,
        name: str,
        *,
        model: str,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **extra: Any,
    ) -> Combo:
        """Register or overwrite a combo by name."""
        combo = Combo(
            name=name,
            model=model,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            extra=dict(extra),
        )
        self._combos[name] = combo
        return combo

    def get_combo(self, name: str) -> Combo:
        if name not in self._combos:
            raise KeyError(f"Unknown combo {name!r}. Registered: {list(self._combos)}")
        return self._combos[name]

    def list_combos(self) -> List[Combo]:
        return list(self._combos.values())

    # -------------------------------------------------------------------- chat
    def chat(
        self,
        combo: str,
        user_message: str,
        *,
        messages: Optional[List[Dict[str, str]]] = None,
        **overrides: Any,
    ) -> str:
        """Send a chat completion via ``combo`` and return the assistant text.

        Args:
            combo: Name of a registered combo.
            user_message: Convenience parameter; appended as a ``user`` message if
                ``messages`` is not provided.
            messages: Full message list. Overrides ``user_message`` when set.
            **overrides: Per-call overrides (``temperature``, ``max_tokens``, ...).
        """
        cfg = self.get_combo(combo)
        msgs: List[Dict[str, str]] = []
        if cfg.system:
            msgs.append({"role": "system", "content": cfg.system})
        if messages:
            msgs.extend(messages)
        else:
            msgs.append({"role": "user", "content": user_message})

        params: Dict[str, Any] = {
            "model": overrides.pop("model", cfg.model),
            "messages": msgs,
            "temperature": overrides.pop("temperature", cfg.temperature),
        }
        max_tokens = overrides.pop("max_tokens", cfg.max_tokens)
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        params.update(cfg.extra)
        params.update(overrides)

        start = time.perf_counter()
        record_id = uuid.uuid4().hex
        try:
            resp = self.client.chat.completions.create(**params)
            latency_ms = (time.perf_counter() - start) * 1000.0
            text = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            self._log_usage(
                UsageRecord(
                    id=record_id,
                    ts=time.time(),
                    combo=combo,
                    model=params["model"],
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    total_tokens=getattr(usage, "total_tokens", 0) or 0,
                    latency_ms=latency_ms,
                    ok=True,
                )
            )
            return text
        except Exception as exc:  # noqa: BLE001 - we re-raise after logging
            latency_ms = (time.perf_counter() - start) * 1000.0
            self._log_usage(
                UsageRecord(
                    id=record_id,
                    ts=time.time(),
                    combo=combo,
                    model=params["model"],
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                    latency_ms=latency_ms,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

    # ----------------------------------------------------------------- logging
    def _log_usage(self, record: UsageRecord) -> None:
        with self.usage_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record)) + "\n")

    def iter_usage(self) -> Iterable[UsageRecord]:
        """Yield :class:`UsageRecord` rows from the usage log (oldest first)."""
        if not self.usage_log.exists():
            return
        with self.usage_log.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield UsageRecord(**json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    continue

    # ------------------------------------------------------------------- probe
    def ping(self, combo: str) -> Dict[str, Any]:
        """Send a 1-token probe through ``combo`` and return a small status dict."""
        start = time.perf_counter()
        try:
            text = self.chat(combo, "ping", max_tokens=1)
            return {
                "ok": True,
                "combo": combo,
                "latency_ms": (time.perf_counter() - start) * 1000.0,
                "reply": text,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "combo": combo,
                "latency_ms": (time.perf_counter() - start) * 1000.0,
                "error": f"{type(exc).__name__}: {exc}",
            }
