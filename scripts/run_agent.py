"""Entry point for running the Web AI agent from the CLI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[0]
SRC = ROOT.parent / "src"
sys.path.insert(0, str(SRC))

from web_ai.ui.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
