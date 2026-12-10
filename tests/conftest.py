"""Shared pytest configuration."""

import subprocess
import sys
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

GENERATED_FILES = [
    "synthetic_baseline.csv",
    "synthetic_miscalibrated.csv",
    "synthetic_drift.csv",
    "synthetic_truth.csv",
    "synthetic_event_truth.csv",
]


@pytest.fixture(scope="session")
def synthetic_data():
    """Generate the synthetic CSV files once if they are missing."""
    if not all((DATA_DIR / name).is_file() for name in GENERATED_FILES):
        subprocess.run(
            [
                sys.executable,
                "-W",
                "error",
                str(DATA_DIR / "generate_synthetic_panel.py"),
            ],
            check=True,
        )
