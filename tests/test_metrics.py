"""Tests for the metrics module — fully offline."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from mimo_platform.gateway import UsageRecord
from mimo_platform.metrics import (
    MetricsStore,
    MetricsSummary,
    ModelStats,
    _percentile,
)


# ── helpers ──────────────────────────────────────────────────────────────────


def _write_usage_log(path: Path, records: list[dict]) -> None:
    """Write a JSONL usage log from dicts."""
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def _sample_records(now: float) -> list[dict]:
    """Return sample UsageRecord-shaped dicts."""
    return [
        {
            "id": "a1", "ts": now - 100, "combo": "c1", "model": "mimo-pro",
            "prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500,
            "latency_ms": 120.0, "ok": True,
        },
        {
            "id": "a2", "ts": now - 50, "combo": "c1", "model": "mimo-pro",
            "prompt_tokens": 2000, "completion_tokens": 800, "total_tokens": 2800,
            "latency_ms": 200.0, "ok": True,
        },
        {
            "id": "a3", "ts": now - 30, "combo": "c2", "model": "claude",
            "prompt_tokens": 500, "completion_tokens": 200, "total_tokens": 700,
            "latency_ms": 80.0, "ok": True,
        },
        {
            "id": "a4", "ts": now - 10, "combo": "c1", "model": "mimo-pro",
            "prompt_tokens": 3000, "completion_tokens": 600, "total_tokens": 3600,
            "latency_ms": 300.0, "ok": False, "error": "timeout",
        },
        {
            "id": "a5", "ts": now - 5, "combo": "c2", "model": "claude",
            "prompt_tokens": 400, "completion_tokens": 100, "total_tokens": 500,
            "latency_ms": 60.0, "ok": True,
        },
    ]


# ── _percentile ──────────────────────────────────────────────────────────────


class TestPercentile:
    def test_empty(self):
        assert _percentile([], 0.95) == 0.0

    def test_single_value(self):
        assert _percentile([100.0], 0.95) == 100.0

    def test_two_values(self):
        assert _percentile([10.0, 20.0], 0.5) == 15.0

    def test_p0_returns_min(self):
        values = [1.0, 5.0, 10.0]
        assert _percentile(values, 0.0) == 1.0

    def test_p1_returns_max(self):
        values = [1.0, 5.0, 10.0]
        assert _percentile(values, 1.0) == 10.0


# ── ModelStats ───────────────────────────────────────────────────────────────


class TestModelStats:
    def test_defaults(self):
        ms = ModelStats(model="m")
        assert ms.requests == 0
        assert ms.errors == 0
        assert ms.error_rate == 0.0
        assert ms.avg_latency_ms == 0.0
        assert ms.p95_latency_ms == 0.0

    def test_error_rate(self):
        ms = ModelStats(model="m", requests=10, errors=3)
        assert ms.error_rate == pytest.approx(0.3)

    def test_latency_stats(self):
        ms = ModelStats(model="m", latencies_ms=[100.0, 200.0, 300.0])
        assert ms.avg_latency_ms == pytest.approx(200.0)
        assert ms.p95_latency_ms > 0

    def test_to_dict(self):
        ms = ModelStats(model="m", requests=5, errors=1, prompt_tokens=100)
        d = ms.to_dict()
        assert d["model"] == "m"
        assert d["requests"] == 5
        assert d["errors"] == 1
        assert "error_rate" in d
        assert "avg_latency_ms" in d
        assert "p95_latency_ms" in d


# ── MetricsSummary ───────────────────────────────────────────────────────────


class TestMetricsSummary:
    def test_properties(self):
        s = MetricsSummary(
            window_hours=24.0,
            total_requests=10,
            total_errors=2,
            total_tokens=5000,
            per_model=[],
        )
        assert s.error_rate == pytest.approx(0.2)

    def test_to_dict(self):
        ms = ModelStats(model="m", requests=5)
        s = MetricsSummary(
            window_hours=1.0,
            total_requests=5,
            total_errors=0,
            total_tokens=100,
            per_model=[ms],
        )
        d = s.to_dict()
        assert d["window_hours"] == 1.0
        assert d["total_requests"] == 5
        assert len(d["per_model"]) == 1

    def test_render_text(self):
        ms = ModelStats(
            model="m", requests=3, errors=1,
            total_tokens=500, latencies_ms=[100.0, 200.0, 300.0],
        )
        s = MetricsSummary(
            window_hours=24.0,
            total_requests=3,
            total_errors=1,
            total_tokens=500,
            per_model=[ms],
        )
        text = s.render_text()
        assert "m" in text
        assert "24" in text
        assert "3" in text  # requests

    def test_render_text_empty(self):
        s = MetricsSummary(
            window_hours=1.0,
            total_requests=0,
            total_errors=0,
            total_tokens=0,
            per_model=[],
        )
        text = s.render_text()
        assert "no traffic" in text


# ── MetricsStore ─────────────────────────────────────────────────────────────


class TestMetricsStore:
    def test_summarize_basic(self, tmp_path):
        now = time.time()
        log_path = tmp_path / "usage.jsonl"
        _write_usage_log(log_path, _sample_records(now))

        store = MetricsStore(usage_log=log_path)
        summary = store.summarize(hours=1.0, now=now)
        assert isinstance(summary, MetricsSummary)
        assert summary.total_requests == 5
        assert summary.total_errors == 1
        assert summary.total_tokens == 1500 + 2800 + 700 + 3600 + 500

    def test_summarize_filters_by_time(self, tmp_path):
        now = time.time()
        records = _sample_records(now)
        # Make first record very old
        records[0]["ts"] = now - 100000
        log_path = tmp_path / "usage.jsonl"
        _write_usage_log(log_path, records)

        store = MetricsStore(usage_log=log_path)
        summary = store.summarize(hours=1.0, now=now)
        # Only 4 of 5 records should be within the window
        assert summary.total_requests == 4

    def test_per_model_breakdown(self, tmp_path):
        now = time.time()
        log_path = tmp_path / "usage.jsonl"
        _write_usage_log(log_path, _sample_records(now))

        store = MetricsStore(usage_log=log_path)
        summary = store.summarize(hours=1.0, now=now)
        models = {s.model: s for s in summary.per_model}
        assert "mimo-pro" in models
        assert "claude" in models
        assert models["mimo-pro"].requests == 3
        assert models["claude"].requests == 2
        assert models["mimo-pro"].errors == 1
        assert models["claude"].errors == 0

    def test_empty_log(self, tmp_path):
        log_path = tmp_path / "usage.jsonl"
        log_path.write_text("")
        store = MetricsStore(usage_log=log_path)
        summary = store.summarize(hours=24.0)
        assert summary.total_requests == 0
        assert summary.total_tokens == 0

    def test_missing_log(self, tmp_path):
        log_path = tmp_path / "nonexistent.jsonl"
        store = MetricsStore(usage_log=log_path)
        summary = store.summarize(hours=24.0)
        assert summary.total_requests == 0

    def test_from_gateway(self, tmp_path):
        from unittest.mock import MagicMock

        mock_gw = MagicMock()
        mock_gw.usage_log = tmp_path / "gw_usage.jsonl"
        mock_gw.usage_log.write_text("")

        store = MetricsStore.from_gateway(mock_gw)
        assert store.usage_log == mock_gw.usage_log

    def test_malformed_lines_skipped(self, tmp_path):
        log_path = tmp_path / "usage.jsonl"
        now = time.time()
        with log_path.open("w", encoding="utf-8") as f:
            f.write("not json\n")
            f.write(json.dumps({
                "id": "ok", "ts": now, "combo": "c", "model": "m",
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                "latency_ms": 50.0, "ok": True,
            }) + "\n")
            f.write("\n")  # blank line
        store = MetricsStore(usage_log=log_path)
        summary = store.summarize(hours=1.0, now=now)
        assert summary.total_requests == 1
