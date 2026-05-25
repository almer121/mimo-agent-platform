"""Benchmark harness for the mimo agent platform.

A *task* is a directory laid out like::

    tasks/
      add_two/
        prompt.txt
        tests/
          test_task.py

``prompt.txt`` is sent to the model.  The model's reply is expected to contain a
Python code block (```python ... ```) — the harness extracts the first such block,
writes it to ``solution.py`` in a temporary work directory, copies ``tests/`` next
to it, and runs ``pytest`` to score.

Results are written as JSON to ``results/<run_id>/`` and a leaderboard markdown
file is produced summarising score per model.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .gateway import GatewayClient


CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


@dataclass
class Task:
    """A loaded benchmark task."""

    name: str
    path: Path
    prompt: str
    tests_dir: Path


@dataclass
class TaskResult:
    """Outcome of running one (model, task) pair."""

    task: str
    model: str
    combo: str
    ok: bool
    score: float  # 1.0 if all tests pass, otherwise passed/total
    passed: int
    total: int
    duration_s: float
    error: Optional[str] = None
    output_tail: str = ""


@dataclass
class BenchmarkRun:
    """Aggregate of all task results for one sweep."""

    run_id: str
    started_at: float
    results: List[TaskResult] = field(default_factory=list)

    def leaderboard(self) -> List[Dict[str, float]]:
        """Return [{model, score, tasks, passed}] sorted by score desc."""
        by_model: Dict[str, Dict[str, float]] = {}
        for r in self.results:
            m = by_model.setdefault(
                r.model, {"model": r.model, "score": 0.0, "tasks": 0, "passed": 0}
            )
            m["score"] = float(m["score"]) + r.score
            m["tasks"] = int(m["tasks"]) + 1
            m["passed"] = int(m["passed"]) + (1 if r.score >= 1.0 else 0)
        rows = list(by_model.values())
        for row in rows:
            row["avg_score"] = (
                row["score"] / row["tasks"] if row["tasks"] else 0.0
            )
        rows.sort(key=lambda r: r["avg_score"], reverse=True)
        return rows


# --------------------------------------------------------------------- loading
def load_tasks(tasks_dir: Path | str) -> List[Task]:
    """Discover tasks under ``tasks_dir``.

    Each immediate subdirectory containing ``prompt.txt`` and a ``tests/`` folder
    is treated as a task.
    """
    base = Path(tasks_dir)
    if not base.exists():
        raise FileNotFoundError(f"tasks dir not found: {base}")
    tasks: List[Task] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        prompt_path = child / "prompt.txt"
        tests_dir = child / "tests"
        if not prompt_path.exists() or not tests_dir.is_dir():
            continue
        tasks.append(
            Task(
                name=child.name,
                path=child,
                prompt=prompt_path.read_text(encoding="utf-8"),
                tests_dir=tests_dir,
            )
        )
    return tasks


# --------------------------------------------------------------------- scoring
def extract_code(reply: str) -> str:
    """Pull the first python code block out of a model reply.

    Falls back to the raw reply if no fenced block is found — some models simply
    emit code directly.
    """
    m = CODE_BLOCK_RE.search(reply)
    if m:
        return m.group(1)
    return reply


def _parse_pytest_summary(output: str) -> tuple[int, int]:
    """Return ``(passed, total)`` parsed from a pytest tail line.

    Looks for patterns like ``3 passed``, ``1 failed, 2 passed``.
    """
    passed = 0
    failed = 0
    errors = 0
    for token, _ in re.findall(r"(\d+) (passed|failed|error|errors)", output):
        pass  # placeholder; real parsing below
    m_passed = re.search(r"(\d+) passed", output)
    m_failed = re.search(r"(\d+) failed", output)
    m_error = re.search(r"(\d+) error", output)
    if m_passed:
        passed = int(m_passed.group(1))
    if m_failed:
        failed = int(m_failed.group(1))
    if m_error:
        errors = int(m_error.group(1))
    total = passed + failed + errors
    return passed, total


def score_solution(code: str, tests_dir: Path, timeout: float = 60.0) -> TaskResult:
    """Run ``code`` against ``tests_dir`` with pytest. Returns a partial result.

    The task/model/combo fields are filled by :func:`run_task`.
    """
    workdir = Path(tempfile.mkdtemp(prefix="mimo-bench-"))
    try:
        (workdir / "solution.py").write_text(code, encoding="utf-8")
        dest_tests = workdir / "tests"
        shutil.copytree(tests_dir, dest_tests)
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests"],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            passed, total = _parse_pytest_summary(output)
            score = (passed / total) if total else 0.0
            return TaskResult(
                task="",
                model="",
                combo="",
                ok=proc.returncode == 0,
                score=score,
                passed=passed,
                total=total,
                duration_s=time.perf_counter() - start,
                output_tail=output[-2000:],
            )
        except subprocess.TimeoutExpired as exc:
            return TaskResult(
                task="",
                model="",
                combo="",
                ok=False,
                score=0.0,
                passed=0,
                total=0,
                duration_s=time.perf_counter() - start,
                error=f"timeout after {timeout}s",
                output_tail=(exc.stdout or b"").decode("utf-8", "replace")[-2000:],
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ---------------------------------------------------------------------- runner
def run_task(
    gateway: GatewayClient,
    combo: str,
    task: Task,
    *,
    timeout: float = 60.0,
) -> TaskResult:
    """Send ``task.prompt`` to ``combo`` and score the response."""
    cfg = gateway.get_combo(combo)
    try:
        reply = gateway.chat(combo, task.prompt)
    except Exception as exc:  # noqa: BLE001
        return TaskResult(
            task=task.name,
            model=cfg.model,
            combo=combo,
            ok=False,
            score=0.0,
            passed=0,
            total=0,
            duration_s=0.0,
            error=f"gateway error: {type(exc).__name__}: {exc}",
        )
    code = extract_code(reply)
    result = score_solution(code, task.tests_dir, timeout=timeout)
    result.task = task.name
    result.model = cfg.model
    result.combo = combo
    return result


def run_sweep(
    gateway: GatewayClient,
    combos: Iterable[str],
    tasks: Iterable[Task],
    *,
    results_dir: Path | str = "results",
    timeout: float = 60.0,
) -> BenchmarkRun:
    """Run every (combo, task) pair and persist results.

    Returns the :class:`BenchmarkRun` with a populated results list. Side effects:

    - writes ``results/<run_id>/results.json``
    - writes ``results/<run_id>/leaderboard.md``
    """
    run = BenchmarkRun(run_id=uuid.uuid4().hex[:12], started_at=time.time())
    tasks = list(tasks)
    combos = list(combos)
    for combo in combos:
        for task in tasks:
            run.results.append(run_task(gateway, combo, task, timeout=timeout))

    out_dir = Path(results_dir) / run.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "run_id": run.run_id,
                "started_at": run.started_at,
                "results": [asdict(r) for r in run.results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "leaderboard.md").write_text(
        render_leaderboard(run), encoding="utf-8"
    )
    return run


def render_leaderboard(run: BenchmarkRun) -> str:
    """Render the leaderboard as a markdown document (bullet list, no tables)."""
    rows = run.leaderboard()
    lines = [f"# Benchmark leaderboard — run `{run.run_id}`", ""]
    if not rows:
        lines.append("_No results._")
        return "\n".join(lines)
    for i, row in enumerate(rows, 1):
        lines.append(
            f"{i}. **{row['model']}** — avg score {row['avg_score']:.3f} "
            f"({int(row['passed'])}/{int(row['tasks'])} tasks fully passed)"
        )
    return "\n".join(lines) + "\n"
