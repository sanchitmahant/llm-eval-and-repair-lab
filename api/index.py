"""Vercel ASGI entrypoint for llm-eval-and-repair-lab."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from eval_repair_lab.api import app  # noqa: E402, F401
