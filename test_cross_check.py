"""Harness plumbing test: run the selfcheck cross-language pipeline."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / script), *args],
        capture_output=True, text=True, cwd=str(ROOT),
    )


def test_selfcheck_pipeline():
    r1 = _run("cross_check/python/run_python.py", "--mode", "selfcheck")
    assert r1.returncode == 0, r1.stderr
    r2 = _run("cross_check/compare.py", "--mode", "selfcheck")
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert ", 0 failed" in r2.stdout
