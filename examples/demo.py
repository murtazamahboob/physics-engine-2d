"""Demo: physics invariants over the bundled fictional scenes.

Run:  python examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from physeng2d.cli import cmd_demo


class _Args:
    pass


if __name__ == "__main__":
    raise SystemExit(cmd_demo(_Args()))
