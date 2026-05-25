"""Production metrics derived from the gateway usage log.

The :class:`MetricsStore` reads the JSONL log written by
:class:`mimo_platform.gateway.GatewayClient` and produces aggregate stats:
request counts, error rates, token totals, latency percentiles, and per-model
breakdowns.

It is intentionally pure-Python (no pandas) so it runs anywhere.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional

from .gateway import DEFAULT_USAGE_LOG, GatewayClient, UsageRecord


@dataclass
class ModelStats:
    """Aggregate stats for a single model."""

    model: str
    requests: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latencies_ms: List[float] = field(default_factory=list)

    @property
    def error_rate(self) -> float:
        return (self.errors / self.requests) if self.requests else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return mean(self.latencies_ms) if self.latencies_ms else 0.0

    @property
    def p95_latency_ms(self) -> float:
        return _percentile(self.latencies_ms, 0.95)

    def to_dict(self) -> Dict[str, float]:
        return {
            "model": self.model,
            "requests": self.requests,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
        }


@dataclass
class MetricsSummary:
    """Top-level summary across all models in a time window."""

    window_hours: float
    total_requests: int
    total_errors: int
    total_tokens: int
    per_model: List[ModelStats]

    @property
    def error_rate(self) -> float:
        return (self.total_errors / self.total_requests) if self.total_requests else 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "window_hours": self.window_hours,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
            "error_rate": round(self.error_rate, 4),
            "total_tokens": self.total_tokens,
            "per_model": [s.to_dict() for s in self.per_model],
        }

    def render_text(self) -> str:
        """Render a human-readable summary (no markdown tables)."""
        lines = [
            f"Usage over last {self.window_hours:g}h:",
            f"  requests: {self.total_requests}",
            f"  errors:   {self.total_errors} ({self.error_rate * 100:.2f}%)",
            f"  tokens:   {self.total_tokens}",
            "",
            "Per model:",
        ]
        if not self.per_model:
            lines.append("  (no traffic)")
            return "\n".join(lines)
        for s in self.per_model:
            lines.append(
                f"  - {s.model}: {s.requests} req, {s.errors} err "
                f"({s.error_rate * 100:.2f}%), {s.total_tokens} tok, "
                f"avg {s.avg_latency_ms:.0f}ms / p95 {s.p95_latency_ms:.0f}ms"
            )
        return "\n".join(lines)


def _percentile(values: List[float], p: float) -> float:
    """Linear-interpolation percentile (0 < p < 1)."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] + (s[hi] - s[lo]) * frac


class MetricsStore:
    """Read-only view over a gateway usage log."""

    def __init__(self, usage_log: Path | str = DEFAULT_USAGE_LOG) -> None:
        self.usage_log = Path(usage_log)

    @classmethod
    def from_gateway(cls, gateway: GatewayClient) -> "MetricsStore":
        """Construct a store pointed at the same log a gateway is writing to."""
        return cls(gateway.usage_log)

    def _iter_records(self) -> Iterable[UsageRecord]:
        # Reuse GatewayClient's parser but without instantiating an OpenAI client.
        if not self.usage_log.exists():
            return
        import json

        with self.usage_log.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield UsageRecord(**json.loads(line))
                except (json.JSONDecodeError, TypeError):
                    continue

    def summarize(
        self,
        hours: float = 24.0,
        *,
        now: Optional[float] = None,
    ) -> MetricsSummary:
        """Aggregate the last ``hours`` of traffic into a :class:`MetricsSummary`."""
        cutoff = (now if now is not None else time.time()) - hours * 3600.0
        per_model: Dict[str, ModelStats] = {}
        total_requests = 0
        total_errors = 0
        total_tokens = 0
        for rec in self._iter_records():
            if rec.ts < cutoff:
                continue
            stats = per_model.setdefault(rec.model, ModelStats(model=rec.model))
            stats.requests += 1
            total_requests += 1
            if not rec.ok:
                stats.errors += 1
                total_errors += 1
            stats.prompt_tokens += rec.prompt_tokens
            stats.completion_tokens += rec.completion_tokens
            stats.total_tokens += rec.total_tokens
            total_tokens += rec.total_tokens
            stats.latencies_ms.append(rec.latency_ms)
        ordered = sorted(per_model.values(), key=lambda s: s.requests, reverse=True)
        return MetricsSummary(
            window_hours=hours,
            total_requests=total_requests,
            total_errors=total_errors,
            total_tokens=total_tokens,
            per_model=ordered,
        )
