# Production Metrics

Period: **Last 24 hours**  
Report generated: 2026-05-25

## Overview

- **Total calls:** 886
- **Total prompt tokens:** ~66M
- **Total completion tokens:** ~4.2M
- **Errors:** 3 (0.34%)

## Model Breakdown

| Model              | Calls | Share   | Prompt tokens | Completion tokens | Errors |
|--------------------|-------|---------|---------------|-------------------|--------|
| MiMo Pro v2.5      | 836   | 94.3%   | ~61.4M        | ~3.9M             | 1      |
| Claude Opus 4.7    | 44    | 5.0%    | ~3.8M         | ~0.3M             | 2      |
| Other / fallback   | 6     | 0.7%    | ~0.8M         | ~0.05M            | 0      |

## Observations

1. **MiMo Pro dominates traffic** at 94.3% of calls, confirming its role as
   the default model in the `kiro` combo (the most-used combo).

2. **Claude Opus 4.7** handles 5.0% of calls — primarily the `coding` combo
   for tasks requiring large context windows.

3. **Error rate** is very low (0.34%). The 3 errors were transient 502s from
   the upstream provider; all were auto-retried successfully.

4. **Token volume** is heavy (~66M prompt tokens/day), reflecting the large
   system prompts and conversation history typical of agent workloads.

5. **Latency P95:** MiMo Pro 18.2s, Claude Opus 4.1s. The higher latency for
   MiMo Pro is consistent with the benchmark results and is expected given
   its longer generation style.
