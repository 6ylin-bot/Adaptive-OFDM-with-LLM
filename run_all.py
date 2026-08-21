"""Minimal test runner (no pytest dependency).

Usage:
    python tests/run_all.py [module ...]

Runs every function whose name starts with ``test_`` in the given modules
(default: test_qam, test_ofdm_core, test_loopback) and prints a summary.
Exits non-zero if any test fails.
"""
import importlib
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_MODULES = ["test_qam", "test_ofdm_core", "test_loopback", "test_api_server", "test_cross_check", "test_gui", "test_usrp"]


def main(argv):
    modules = argv[1:] or DEFAULT_MODULES
    failures = []
    total = 0
    t0 = time.perf_counter()
    for mod_name in modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001
            failures.append((mod_name, "<import>", exc))
            continue
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            total += 1
            try:
                getattr(mod, name)()
                print(f"PASS  {mod_name}.{name}")
            except Exception as exc:  # noqa: BLE001
                failures.append((mod_name, name, exc))
                print(f"FAIL  {mod_name}.{name}: {exc}")
                traceback.print_exc()
    dt = time.perf_counter() - t0
    print(f"\n{total - len(failures)}/{total} tests passed in {dt:.2f}s")
    if failures:
        print("Failures:")
        for mod_name, name, exc in failures:
            print(f"  - {mod_name}.{name}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
