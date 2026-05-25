# Contributing

Thanks for your interest in improving mimo-agent-platform.

## Development setup

```bash
git clone https://github.com/almer121/mimo-agent-platform
cd mimo-agent-platform
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

## Running tests

```bash
python -m pytest -v
```

All tests run offline (no API keys needed). The benchmark tasks have their own
pytest suites that execute in isolated temp directories.

## Adding a benchmark task

Create a directory under `tasks/` with:

- `prompt.txt` — the agent prompt (model must write `solution.py` content)
- `tests/test_task.py` — pytest assertions against `solution.py`

Tasks are scored by running `pytest` on the agent's output. The test file
should import the solution module and check correctness. See `tasks/t01-bugfix/`
for the minimal structure.

## Adding a search provider

Implement the `Searcher` protocol in `src/mimo_platform/research.py`:

```python
class MySearcher:
    def search(self, query: str, limit: int = 5) -> list[Document]:
        ...
```

Pass it to `run_research(..., searcher=MySearcher())`.

## Code style

- Type hints on all public functions
- Docstrings on classes and public methods
- Tests for new functionality
- English for code, comments, and documentation

## Pull requests

- One concern per PR
- Include tests
- Update README if the public API changes
