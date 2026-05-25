"""``mimo-agent-platform`` command-line interface.

Subcommands:

- ``benchmark run``  — run the benchmark sweep against a model.
- ``research query`` — run the 6-stage research pipeline.
- ``metrics show``   — print rolling stats from the gateway usage log.
- ``gateway test``   — probe a registered combo.

The CLI builds a :class:`GatewayClient` from environment variables:

- ``MIMO_BASE_URL`` (default ``http://localhost:20128/v1``)
- ``MIMO_API_KEY``  (default ``"EMPTY"`` — fine for local servers)

Combos are auto-registered from ``--model`` / ``--combo`` flags so the CLI is
usable without writing any Python.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional

import click

from . import __version__
from .benchmark import load_tasks, render_leaderboard, run_sweep
from .gateway import DEFAULT_BASE_URL, GatewayClient
from .metrics import MetricsStore
from .research import OfflineCorpusSearcher, run_research, write_report


def _build_gateway() -> GatewayClient:
    base_url = os.environ.get("MIMO_BASE_URL", DEFAULT_BASE_URL)
    api_key = os.environ.get("MIMO_API_KEY")
    return GatewayClient(base_url=base_url, api_key=api_key)


def _ensure_combo(
    gw: GatewayClient,
    combo: str,
    model: Optional[str],
    *,
    system: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Register ``combo`` if not present. ``model`` is required for fresh combos."""
    try:
        gw.get_combo(combo)
        return combo
    except KeyError:
        if not model:
            raise click.ClickException(
                f"combo {combo!r} is not registered; pass --model to create it."
            )
        gw.register_combo(combo, model=model, system=system, temperature=temperature)
        return combo


# ------------------------------------------------------------------------ root
@click.group()
@click.version_option(__version__, prog_name="mimo-agent-platform")
def main() -> None:
    """mimo-agent-platform: benchmark, research, metrics, gateway."""


# ------------------------------------------------------------------- benchmark
@main.group()
def benchmark() -> None:
    """Benchmark subcommands."""


@benchmark.command("run")
@click.option("--model", required=True, help="Model name to send to the endpoint.")
@click.option("--tasks", "tasks_dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--combo", default="bench", show_default=True, help="Combo name to register.")
@click.option("--results", "results_dir", default="results", show_default=True)
@click.option("--timeout", default=60.0, show_default=True, help="Per-task pytest timeout (s).")
@click.option("--temperature", default=0.2, show_default=True)
def benchmark_run(
    model: str,
    tasks_dir: str,
    combo: str,
    results_dir: str,
    timeout: float,
    temperature: float,
) -> None:
    """Run the benchmark sweep and print a leaderboard."""
    gw = _build_gateway()
    gw.register_combo(
        combo,
        model=model,
        temperature=temperature,
        system="You are a precise coding assistant. Reply with a single python code block.",
    )
    tasks = load_tasks(tasks_dir)
    if not tasks:
        raise click.ClickException(f"no tasks found under {tasks_dir}")
    click.echo(f"loaded {len(tasks)} task(s); running combo={combo} model={model}")
    run = run_sweep(gw, [combo], tasks, results_dir=results_dir, timeout=timeout)
    click.echo("")
    click.echo(render_leaderboard(run))
    click.echo(f"results written to {Path(results_dir) / run.run_id}/")


# -------------------------------------------------------------------- research
@main.group()
def research() -> None:
    """Research subcommands."""


@research.command("query")
@click.option("--question", required=True, help="Research question to answer.")
@click.option("--output", required=True, type=click.Path(), help="Markdown report path.")
@click.option("--model", default=None, help="Model to use (creates combo if needed).")
@click.option("--combo", default="researcher", show_default=True)
@click.option(
    "--corpus",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Optional JSON file mapping {doc_id: text} for the offline searcher.",
)
@click.option("--temperature", default=0.2, show_default=True)
def research_query(
    question: str,
    output: str,
    model: Optional[str],
    combo: str,
    corpus: Optional[str],
    temperature: float,
) -> None:
    """Run the research pipeline and write a markdown report."""
    gw = _build_gateway()
    _ensure_combo(gw, combo, model, temperature=temperature)

    if corpus:
        with open(corpus, "r", encoding="utf-8") as f:
            data = json.load(f)
        searcher = OfflineCorpusSearcher(data)
    else:
        # An empty corpus still exercises the pipeline; the synthesis stage will
        # report "no evidence retrieved".
        searcher = OfflineCorpusSearcher({})

    report = run_research(gw, combo, question, searcher)
    path = write_report(report, output)
    click.echo(f"wrote report to {path}")


# ---------------------------------------------------------------------- metrics
@main.group()
def metrics() -> None:
    """Metrics subcommands."""


@metrics.command("show")
@click.option("--hours", default=24.0, show_default=True, help="Lookback window in hours.")
@click.option("--json", "as_json", is_flag=True, help="Emit JSON instead of text.")
def metrics_show(hours: float, as_json: bool) -> None:
    """Print rolling stats from the gateway usage log."""
    # MetricsStore does not need a live OpenAI client.
    store = MetricsStore()
    summary = store.summarize(hours=hours)
    if as_json:
        click.echo(json.dumps(summary.to_dict(), indent=2))
    else:
        click.echo(summary.render_text())


# ---------------------------------------------------------------------- gateway
@main.group()
def gateway() -> None:
    """Gateway subcommands."""


@gateway.command("test")
@click.option("--combo", required=True, help="Combo name to probe.")
@click.option("--model", default=None, help="Model name; required if combo is new.")
def gateway_test(combo: str, model: Optional[str]) -> None:
    """Send a tiny probe through ``combo`` and print the result."""
    gw = _build_gateway()
    _ensure_combo(gw, combo, model)
    result = gw.ping(combo)
    click.echo(json.dumps(result, indent=2))
    sys.exit(0 if result.get("ok") else 1)


if __name__ == "__main__":  # pragma: no cover
    main()
