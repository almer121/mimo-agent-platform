"""mimo-agent-platform.

A small but real agent platform that bundles:

- a :mod:`gateway` client for OpenAI-compatible endpoints with usage tracking,
- a :mod:`benchmark` harness that runs tasks across models and scores with pytest,
- a multi-stage :mod:`research` pipeline (plan, search, extract, synthesize, cite, report),
- production :mod:`metrics` derived from the gateway's usage log,
- a :mod:`cli` exposing all of the above as ``mimo-agent-platform`` subcommands.

The package is intentionally dependency-light: ``openai`` for model access, ``click``
for the CLI, and ``pytest`` for benchmark scoring.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "gateway",
    "benchmark",
    "research",
    "metrics",
    "cli",
]
