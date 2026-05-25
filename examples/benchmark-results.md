# Benchmark Results

Run date: 2026-05-15  
Task set: `tasks/` (2 tasks: bug-fix, security-fix)  
Methodology: Each model receives the task prompt and must return a fixed
Python file. The fix is evaluated by running the test suite in an isolated
temporary directory.

## Summary

| Model                    | Pass  | Avg latency | Prompt tok | Completion tok |
|--------------------------|-------|-------------|------------|----------------|
| kr/claude-opus-4.7       | 5/5   | 3.34s       | 16,548     | 570            |
| almeire/mimo-v2.5-pro    | 5/5   | 15.73s      | 11,676     | 4,061          |
| almeire/mimo-v2.5        | 4/5   | 10.44s      | 11,676     | 3,350          |

## Notes

- **kr/claude-opus-4.7** passes all 5 tasks with the lowest latency and
  minimal token usage, indicating a strong instruction-following baseline.
- **almeire/mimo-v2.5-pro** also achieves 5/5 but with ~4.7× higher latency
  and ~7× more completion tokens. The longer completions suggest it includes
  more reasoning steps in its output.
- **almeire/mimo-v2.5** fails 1 of 5 tasks (the SQL-injection task), which
  highlights a gap in security-aware code generation that is addressed in the
  Pro variant.
- All latency measurements are wall-clock from request send to full response
  receive, including network transit to the gateway.
