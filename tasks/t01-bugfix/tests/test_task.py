"""Tests for the t01-bugfix task.

Validates that `calculate_average` in solution.py:
  - handles an empty list without crashing
  - returns the correct average for normal input
  - handles single-element lists
  - handles negative numbers
"""
import importlib.util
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
calculate_average = mod.calculate_average


def test_empty_list():
    assert calculate_average([]) == 0.0


def test_single_element():
    assert calculate_average([42]) == 42.0


def test_normal_list():
    assert calculate_average([1, 2, 3, 4, 5]) == 3.0


def test_floats():
    result = calculate_average([1.5, 2.5, 3.0])
    assert abs(result - 2.3333333333333335) < 1e-9


def test_negative_numbers():
    assert calculate_average([-1, 1]) == 0.0
