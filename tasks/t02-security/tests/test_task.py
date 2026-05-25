"""Tests for the t02-security task.

Validates that `find_user` in solution.py:
  - uses parameterised queries (no raw string concatenation with user input)
  - returns the expected results for legitimate input
"""
import importlib.util
import sqlite3
import sys
from pathlib import Path

SOLUTION = Path(__file__).resolve().parent.parent / "solution.py"


def _load_solution():
    spec = importlib.util.spec_from_file_location("solution", str(SOLUTION))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load_solution()
find_user = mod.find_user


def _make_db():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT)")
    conn.execute("INSERT INTO users (id, username) VALUES (1, 'alice')")
    conn.execute("INSERT INTO users (id, username) VALUES (2, 'bob')")
    conn.commit()
    return conn


def test_find_existing_user():
    conn = _make_db()
    cur = conn.cursor()
    rows = find_user(cur, "alice")
    assert len(rows) == 1
    assert rows[0][1] == "alice"
    conn.close()


def test_find_no_user():
    conn = _make_db()
    cur = conn.cursor()
    rows = find_user(cur, "charlie")
    assert len(rows) == 0
    conn.close()


def test_injection_ignored():
    """A SQL injection payload must not return all rows."""
    conn = _make_db()
    cur = conn.cursor()
    rows = find_user(cur, "' OR '1'='1")
    # With a parameterised query this should return 0 rows
    assert len(rows) == 0
    conn.close()


def test_source_no_string_concat():
    """Inspect the source to ensure string concatenation is not used."""
    source = Path(SOLUTION).read_text()
    # The vulnerable pattern is " + username + " or %s-style f-strings
    assert "' + " not in source.lower() or "username" not in source.split("' +")[0]
    # A much simpler heuristic: ensure ? or %s appears (param marker)
    assert "?" in source or "%s" in source, "Expected a parameter placeholder"
