# Changelog

## 0.1.0

Initial release.

- **Gateway**: Multi-provider router with combo-based model selection, fallback
  routing, and per-request usage logging.
- **Benchmark**: Agentic coding benchmark harness — load tasks, run model sweeps,
  score with pytest, generate leaderboards. Ships with 2 starter tasks
  (bug-fix, security-fix).
- **Research**: Six-stage autonomous research pipeline (plan, search, extract,
  synthesize, cite, report) with offline corpus for deterministic testing.
- **Metrics**: Production usage analytics — per-model token counts, latency
  percentiles, error rates, time-windowed aggregation from gateway logs.
- **CLI**: `mimo-agent-platform` console entry point with `benchmark`,
  `research`, `metrics`, and `gateway` subcommands.
