"""Shared fixtures for the offline test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from main import DemoReport, run_demo

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODULE_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def demo_report() -> DemoReport:
    return run_demo()
