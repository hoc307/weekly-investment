#!/usr/bin/env python3
"""Convenience entrypoint: python scripts/run_weekly.py"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.run import main

if __name__ == "__main__":
    main()
