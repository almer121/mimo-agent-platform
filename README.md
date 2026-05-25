# mimo-agent-platform

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](#)

A multi-provider AI gateway and agent operations platform. Route requests across MiMo, Claude, and any OpenAI-compatible model through a single endpoint; benchmark them head-to-head on real coding tasks; run autonomous research pipelines on top.

Built for people who run agents in production and want the data to back their model choices.

---

## Overview

`mimo-agent-platform` packages four things that normally live in four separate repos:

1. **Gateway** — a self-hosted OpenAI-compatible router (the `9router` pattern) that load-balances across providers, falls back on failure, and tracks usage per model.
2. **Benchmark** — a reproducible agentic-coding benchmark harness (bug-fix, security, refactor, implementation tasks) that runs the same suite against every model behind the gateway.
3. **Research** — a 6-stage autonomous deep-research pipeline (plan → search → extract → synthesize → cite → report).
4. **Platform** — the glue: CLI, config, metrics, and integrations with Hermes Agent, Claude Code, and Codex.

Everything speaks the OpenAI Chat Completions API, so existing agents and tools work without modification.

---

## Architecture

```
                         ┌────────────────────────────────────┐
                         │  Agents / Clients                  │
                         │  Hermes Agent · Claude Code · Codex│
                         │  curl · SDKs · your own code       │
                         └──────────────┬─────────────────────┘
                                        │  OpenAI-compatible
                                        │  /v1/chat/completions
                                        ▼
                         ┌────────────────────────────────────┐
                         │  9router Gateway (localhost:20128) │
                         │  ─ combo routing                   │
                         │  ─ fill-first fallback             │
                         │  ─ usage + token accounting        │
                         └──────────────┬─────────────────────┘
                                        │
              ┌─────────────────────────┼──────────────────────────┐
              ▼                         ▼                          ▼
   ┌────────────────────┐   ┌────────────────────┐    ┌────────────────────┐
   │  MiMo V2.5 Pro     │   │  Claude Opus 4.7   │    │  MiMo V2.5         │
   │  almeire/mimo-...  │   │  PIONER/kr/claude  │    │  almeire/mimo-v2.5 │
   └────────────────────┘   └────────────────────┘    └────────────────────┘

                    Combos: kiro · coding · reasoning · quick
```

A **combo** is a named pool of models with ordered fallback. A request to combo `coding` tries the first member; on rate-limit, error, or timeout it falls through to the next. The client only knows the combo name.

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/almer121/mimo-agent-platform
cd mimo-agent-platform
pip install -e .
```

Requires Python 3.10 or later.

### 2. Configure a gateway

Either connect to an existing `9router` instance or start one locally:

```bash
mimo gateway start --port 20128 --config config/gateway.yaml
```

Minimal `config/gateway.yaml`:

```yaml
gateway:
  port: 20128
combos:
  coding:
    - model: almeire/mimo-v2.5-pro
      provider: mimo
    - model: PIONER/claude-opus-4-7
      provider: pioner
  quick:
    - model: almeire/mimo-v2.5
      provider: mimo
```

Verify:

```bash
curl http://localhost:20128/v1/models
```

### 3. Run a benchmark sweep

```bash
mimo bench run --suite default --models coding,quick --tasks 5
```

Output: pass/fail per task, average latency, prompt/completion token counts, and a head-to-head comparison table.

### 4. Run a research query

```bash
mimo research "What changed in agentic coding benchmarks in 2025?" \
  --depth 3 \
  --model coding
```

The pipeline runs plan → search → extract → synthesize → cite → report and writes a Markdown report with inline citations.

### 5. View production metrics

```bash
mimo metrics --since 24h
```

Per-model call counts, token totals, average latency, and error rate.

---

## Components

### Gateway

Self-hosted OpenAI-compatible router based on the `9router` pattern.

- Routes by combo name or explicit model id
- Fill-first fallback: keep the first available provider hot, fall through on error
- Per-call logging: model, provider, prompt tokens, completion tokens, latency
- No request body modification — passes prompts through verbatim
- Configurable rate-limit handling and retry policy

### Benchmark

Reproducible agentic-coding benchmark, adapted from `mimo-agent-bench`.

Task categories:

- **Bug-fix** — given a failing test, produce a patch that makes it pass
- **Security** — identify and remediate a vulnerability in a code snippet
- **Refactor** — restructure code while preserving behavior
- **Implementation** — build a function from spec + tests

Each task is graded by executing the produced code against held-out tests. Results are deterministic given a fixed seed and model snapshot.

### Research

Six-stage deep-research pipeline, adapted from `hermes-deep-research`.

```
plan → search → extract → synthesize → cite → report
```

- **plan**: decompose the question into sub-queries
- **search**: web search per sub-query
- **extract**: pull relevant passages from each source
- **synthesize**: merge passages into a coherent answer
- **cite**: attach inline citations to every factual claim
- **report**: render a Markdown document with sources

### Platform

The CLI (`mimo`), shared config, the metrics store, and integration shims for Hermes Agent, Claude Code, and Codex.

---

## Production Stats

Real numbers from this deployment, last 24 hours:

- **886** total API calls routed
- **79K** average prompt tokens per call (heavy production workload)

| Model | Calls | Share | Prompt tokens | Completion tokens |
|---|---|---|---|---|
| MiMo V2.5 Pro | 836 | 94.3% | 66M | 418K |
| Claude Opus 4.7 | 44 | 5.0% | 3.5M | — |
| MiMo V2.5 | 4 | 0.5% | 196K | — |
| Claude Sonnet 4.6 | 2 | 0.2% | 133K | — |

MiMo V2.5 Pro carries the long-context production load; Claude Opus is reserved for harder reasoning tasks via the `reasoning` combo.

---

## Benchmark Results

First sweep, 5 tasks, single-turn:

| Model | Pass | Avg latency | Prompt tok | Completion tok |
|---|---|---|---|---|
| Claude Opus 4.7 | 5/5 | 3.34s | 16,548 | 570 |
| MiMo V2.5 Pro | 5/5 | 15.73s | 11,676 | 4,061 |
| MiMo V2.5 | 4/5 | 10.44s | 11,676 | 3,350 |

**Key finding:** MiMo V2.5 Pro matches Claude Opus 4.7 on pass rate at roughly **30% lower input-token usage**. The trade is latency — MiMo is slower per call but cheaper per token. For input-heavy agentic workloads (large diffs, full-repo context), this swings the cost-per-passed-task calculation noticeably in MiMo's favor.

The 5-task sweep is a smoke test, not a verdict. Expansion to 30+ tasks is on the roadmap.

---

## Research Pipeline

The research component is invokable standalone:

```bash
mimo research "your question here" --depth 3 --model coding --out report.md
```

`--depth` controls how many sub-queries the plan stage generates. `--model` is any gateway combo or model id. The pipeline writes intermediate state to `./runs/<timestamp>/` so you can inspect plans, raw search results, and the extracted-passages set.

---

## Configuration

All config lives in `config/`:

- `gateway.yaml` — gateway port, combos, fallback policy, provider credentials
- `bench.yaml` — task suite, model list, scoring config
- `research.yaml` — search backend, max sources, citation style

Environment variables override file config. See `config/example.env`.

### Available models (default deployment)

- `PIONER/claude-opus-4-7`
- `PIONER/claude-sonnet-4-6`
- `kr/claude-opus-4.7`
- `almeire/mimo-v2.5-pro`
- `almeire/mimo-v2.5`

### Default combos

- `kiro` — general-purpose, MiMo Pro primary
- `coding` — code tasks, MiMo Pro → Claude Opus fallback
- `reasoning` — Claude Opus primary, MiMo Pro fallback
- `quick` — MiMo V2.5 for latency-sensitive calls

---

## Roadmap

- [ ] Multi-turn tool-use agent loop for the benchmark (currently single-turn)
- [ ] 30+ task suite expansion across more languages and task types
- [ ] Cost-per-passed-task dashboard (pass rate × token cost per model)
- [ ] Per-provider latency and error-rate monitoring with alerting
- [ ] Containerized one-command deployment (Docker Compose)
- [ ] Web UI for benchmark results and gateway metrics

---

## Contributing

Contributions welcome. Useful directions:

- New benchmark tasks (especially ones that exercise long context or multi-file edits)
- Additional provider adapters
- Improvements to the research pipeline's extraction and citation stages
- Cost models for the cost-per-passed-task dashboard

Open an issue before large changes so we can discuss scope.

---

## License

MIT. See [LICENSE](LICENSE).
