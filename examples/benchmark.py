"""Benchmark: spatial-hash broad phase vs brute-force pair finding.

Run:  python examples/benchmark.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from physeng2d.cli import cmd_benchmark


class _Args:
    pass


if __name__ == "__main__":
    raise SystemExit(cmd_benchmark(_Args()))
