"""Run every complete program and its numerical assertions on real CUDA."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = sorted((ROOT / "programs").glob("*/main.py"))
pytestmark = pytest.mark.gpu

# Synchronize after the script as well as forcing synchronous launches.
RUNNER = """
import runpy
import sys
import cupy as cp
assert __debug__, "Numerical assertions must be enabled"
runpy.run_path(sys.argv[1], run_name="__main__")
cp.cuda.Stream.null.synchronize()
"""


@pytest.mark.parametrize("path", PROGRAMS, ids=lambda p: p.parent.name)
def test_complete_program(path, cuda):
    env = os.environ.copy()
    env["CUDA_LAUNCH_BLOCKING"] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    try:
        result = subprocess.run(
            [sys.executable, "-c", RUNNER, str(path)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=180,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"{path.parent.name} exceeded 180 seconds: {exc}", pytrace=False)
    assert result.returncode == 0, (
        f"{path.parent.name} failed (exit {result.returncode})\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
