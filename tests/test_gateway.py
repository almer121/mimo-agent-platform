"""Tests for the gateway client — all offline, no real API calls."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mimo_platform.gateway import (
    Combo,
    GatewayClient,
    UsageRecord,
)


# ── helpers ──────────────────────────────────────────────────────────────────


def _make_mock_openai():
    """Return a mock OpenAI class whose instances have a usable chat endpoint."""
    mock_client = MagicMock()
    # Set up a canned response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Hello from the mock! The answer is 42."
    mock_response.usage = MagicMock()
    mock_response.usage.prompt_tokens = 15
    mock_response.usage.completion_tokens = 12
    mock_response.usage.total_tokens = 27

    mock_client.chat.completions.create.return_value = mock_response
    return mock_client


def _make_client(tmp_path: Path) -> GatewayClient:
    """Create a GatewayClient with OpenAI mocked out."""
    usage_log = tmp_path / "usage.jsonl"
    with patch("mimo_platform.gateway.OpenAI") as mock_openai_cls:
        mock_client = _make_mock_openai()
        mock_openai_cls.return_value = mock_client
        client = GatewayClient(
            base_url="http://localhost:9999/v1",
            api_key="sk-test",
            usage_log=str(usage_log),
        )
        # Stash the mock so tests can configure it
        client._mock_openai_client = mock_client
    return client


# ── Combo dataclass ─────────────────────────────────────────────────────────


class TestCombo:
    def test_defaults(self):
        c = Combo(name="test", model="gpt-4o")
        assert c.name == "test"
        assert c.model == "gpt-4o"
        assert c.system is None
        assert c.temperature == 0.2
        assert c.max_tokens is None
        assert c.extra == {}

    def test_with_system(self):
        c = Combo(name="x", model="m", system="You are helpful.", temperature=0.5)
        assert c.system == "You are helpful."
        assert c.temperature == 0.5


# ── UsageRecord dataclass ───────────────────────────────────────────────────


class TestUsageRecord:
    def test_create(self):
        r = UsageRecord(
            id="abc",
            ts=1000.0,
            combo="default",
            model="gpt-4o",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            latency_ms=100.0,
            ok=True,
        )
        assert r.ok is True
        assert r.error is None

    def test_error_record(self):
        r = UsageRecord(
            id="abc",
            ts=1000.0,
            combo="default",
            model="gpt-4o",
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=50.0,
            ok=False,
            error="ConnectionError: timeout",
        )
        assert r.ok is False
        assert "timeout" in r.error


# ── GatewayClient combos ────────────────────────────────────────────────────


class TestComboRegistration:
    def test_register_and_get(self, tmp_path):
        client = _make_client(tmp_path)
        combo = client.register_combo("fast", model="gpt-4o-mini", temperature=0.1)
        assert isinstance(combo, Combo)
        assert combo.name == "fast"
        assert combo.model == "gpt-4o-mini"

        retrieved = client.get_combo("fast")
        assert retrieved is combo

    def test_list_combos(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("a", model="m1")
        client.register_combo("b", model="m2")
        combos = client.list_combos()
        assert len(combos) == 2
        names = {c.name for c in combos}
        assert names == {"a", "b"}

    def test_get_unknown_combo_raises(self, tmp_path):
        client = _make_client(tmp_path)
        with pytest.raises(KeyError, match="Unknown combo"):
            client.get_combo("nonexistent")

    def test_register_with_extra(self, tmp_path):
        client = _make_client(tmp_path)
        combo = client.register_combo("x", model="m", top_p=0.9, stream=False)
        assert combo.extra == {"top_p": 0.9, "stream": False}


# ── GatewayClient.chat ──────────────────────────────────────────────────────


class TestChat:
    def test_basic_chat(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("default", model="gpt-4o")
        reply = client.chat("default", "Say hi.")
        assert reply == "Hello from the mock! The answer is 42."
        # Verify the OpenAI client was called
        client._mock_openai_client.chat.completions.create.assert_called_once()

    def test_chat_with_system_prompt(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("s", model="m", system="You are a pirate.")
        reply = client.chat("s", "Arr?")
        assert reply == "Hello from the mock! The answer is 42."
        call_args = client._mock_openai_client.chat.completions.create.call_args
        msgs = call_args.kwargs["messages"]
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "You are a pirate."

    def test_chat_with_temperature_override(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("t", model="m", temperature=0.2)
        client.chat("t", "hi", temperature=0.9)
        call_args = client._mock_openai_client.chat.completions.create.call_args
        assert call_args.kwargs["temperature"] == 0.9

    def test_chat_with_custom_messages(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("m", model="m")
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ]
        reply = client.chat("m", "ignored", messages=msgs)
        assert reply == "Hello from the mock! The answer is 42."
        call_args = client._mock_openai_client.chat.completions.create.call_args
        assert call_args.kwargs["messages"] == msgs

    def test_chat_error_logs_and_raises(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("e", model="m")
        client._mock_openai_client.chat.completions.create.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            client.chat("e", "hi")
        # Should have logged the error
        records = list(client.iter_usage())
        assert len(records) == 1
        assert records[0].ok is False
        assert "boom" in records[0].error


# ── GatewayClient.ping ──────────────────────────────────────────────────────


class TestPing:
    def test_ping_success(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("p", model="m")
        result = client.ping("p")
        assert result["ok"] is True
        assert result["combo"] == "p"
        assert result["latency_ms"] >= 0
        assert "reply" in result

    def test_ping_failure(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("p", model="m")
        client._mock_openai_client.chat.completions.create.side_effect = ConnectionError("nope")
        result = client.ping("p")
        assert result["ok"] is False
        assert "nope" in result["error"]


# ── Usage logging ────────────────────────────────────────────────────────────


class TestUsageLogging:
    def test_iter_usage(self, tmp_path):
        client = _make_client(tmp_path)
        client.register_combo("u", model="m")
        client.chat("u", "first")
        client.chat("u", "second")
        records = list(client.iter_usage())
        assert len(records) == 2
        assert all(isinstance(r, UsageRecord) for r in records)
        assert all(r.ok for r in records)
        assert records[0].combo == "u"
