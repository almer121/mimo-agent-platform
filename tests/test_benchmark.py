"""Tests for the benchmark harness — fully offline."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from mimo_platform.benchmark import (
    BenchmarkRun,
    Task,
    TaskResult,
    extract_code,
    load_tasks,
    render_leaderboard,
    score_solution,
    run_task,
)
from mimo_platform.gateway import Combo

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"


# ── extract_code ─────────────────────────────────────────────────────────────


class TestExtractCode:
    def test_plain_code(self):
        assert extract_code("print('hi')") == "print('hi')"

    def test_fenced_python(self):
        src = "Here:\n```python\nx = 1\n```\nDone."
        assert extract_code(src).strip() == "x = 1"

    def test_fenced_no_lang(self):
        src = "```\nimport sys\n```"
        assert extract_code(src).strip() == "import sys"


# ── load_tasks ───────────────────────────────────────────────────────────────


class TestLoadTasks:
    def test_load_real_tasks(self):
        tasks = load_tasks(TASKS_DIR)
        names = {t.name for t in tasks}
        assert "t01-bugfix" in names
        assert "t02-security" in names
        # Each task has a prompt and tests_dir
        for t in tasks:
            assert t.prompt  # non-empty
            assert t.tests_dir.is_dir()

    def test_missing_dir(self):
        with pytest.raises(FileNotFoundError):
            load_tasks(Path("/nonexistent"))


# ── score_solution (real subprocess) ─────────────────────────────────────────


GOOD_BUGFIX = (
    "def calculate_average(numbers):\n"
    "    if not numbers:\n"
    "        return 0.0\n"
    "    return sum(numbers) / len(numbers)\n"
)

BAD_BUGFIX = (
    "def calculate_average(numbers):\n"
    "    return sum(numbers) / len(numbers)\n"
)

GOOD_SECURITY = (
    "import sqlite3\n"
    "\n"
    "def find_user(cursor, username):\n"
    '    cursor.execute("SELECT * FROM users WHERE username = ?", (username,))\n'
    "    return cursor.fetchall()\n"
)


class TestScoreSolution:
    def test_good_bugfix(self):
        t01_tests = TASKS_DIR / "t01-bugfix" / "tests"
        result = score_solution(GOOD_BUGFIX, t01_tests)
        assert result.ok is True
        assert result.score == 1.0
        assert result.passed == result.total
        assert result.total > 0

    def test_bad_bugfix(self):
        t01_tests = TASKS_DIR / "t01-bugfix" / "tests"
        result = score_solution(BAD_BUGFIX, t01_tests)
        assert result.ok is False
        assert result.score < 1.0

    def test_good_security(self):
        t02_tests = TASKS_DIR / "t02-security" / "tests"
        result = score_solution(GOOD_SECURITY, t02_tests)
        assert result.ok is True
        assert result.score == 1.0


# ── run_task (with mocked gateway) ──────────────────────────────────────────


class TestRunTask:
    def test_good_solution(self):
        tasks = load_tasks(TASKS_DIR)
        t01 = next(t for t in tasks if t.name == "t01-bugfix")

        mock_gw = MagicMock()
        mock_gw.get_combo.return_value = Combo(name="test-combo", model="test-model")
        mock_gw.chat.return_value = (
            "Here is the fix:\n```python\n" + GOOD_BUGFIX + "```\n"
        )

        result = run_task(mock_gw, "test-combo", t01)
        assert result.task == "t01-bugfix"
        assert result.model == "test-model"
        assert result.combo == "test-combo"
        assert result.ok is True
        assert result.score == 1.0

    def test_bad_solution(self):
        tasks = load_tasks(TASKS_DIR)
        t01 = next(t for t in tasks if t.name == "t01-bugfix")

        mock_gw = MagicMock()
        mock_gw.get_combo.return_value = Combo(name="test-combo", model="test-model")
        mock_gw.chat.return_value = "```python\n" + BAD_BUGFIX + "```\n"

        result = run_task(mock_gw, "test-combo", t01)
        assert result.ok is False
        assert result.score < 1.0

    def test_gateway_error(self):
        tasks = load_tasks(TASKS_DIR)
        t01 = next(t for t in tasks if t.name == "t01-bugfix")

        mock_gw = MagicMock()
        mock_gw.get_combo.return_value = Combo(name="c", model="m")
        mock_gw.chat.side_effect = ConnectionError("down")

        result = run_task(mock_gw, "c", t01)
        assert result.ok is False
        assert result.score == 0.0
        assert "down" in result.error


# ── TaskResult & BenchmarkRun ────────────────────────────────────────────────


class TestBenchmarkRun:
    def test_leaderboard(self):
        run = BenchmarkRun(run_id="test123", started_at=0.0)
        run.results = [
            TaskResult(
                task="a", model="m1", combo="c1", ok=True,
                score=1.0, passed=3, total=3, duration_s=1.0,
            ),
            TaskResult(
                task="b", model="m1", combo="c1", ok=False,
                score=0.5, passed=1, total=2, duration_s=2.0,
            ),
        ]
        lb = run.leaderboard()
        assert len(lb) == 1
        assert lb[0]["model"] == "m1"
        assert lb[0]["avg_score"] == pytest.approx(0.75)

    def test_empty_leaderboard(self):
        run = BenchmarkRun(run_id="empty", started_at=0.0)
        lb = run.leaderboard()
        assert lb == []


class TestRenderLeaderboard:
    def test_renders_markdown(self):
        run = BenchmarkRun(run_id="abc", started_at=0.0)
        run.results = [
            TaskResult(
                task="a", model="gpt-4o", combo="c", ok=True,
                score=1.0, passed=3, total=3, duration_s=1.0,
            ),
        ]
        md = render_leaderboard(run)
        assert "gpt-4o" in md
        assert "abc" in md


# ── run_sweep ────────────────────────────────────────────────────────────────


class TestRunSweep:
    def test_sweep(self, tmp_path):
        from mimo_platform.benchmark import run_sweep

        tasks = load_tasks(TASKS_DIR)

        mock_gw = MagicMock()
        mock_gw.get_combo.return_value = Combo(name="c", model="m")
        mock_gw.chat.return_value = "```python\n" + GOOD_BUGFIX + "```\n"

        run = run_sweep(mock_gw, ["c"], tasks, results_dir=tmp_path / "results")
        assert isinstance(run, BenchmarkRun)
        assert len(run.results) == len(tasks)
        # Results should be written to disk
        out_dir = tmp_path / "results" / run.run_id
        assert (out_dir / "results.json").exists()
        assert (out_dir / "leaderboard.md").exists()
