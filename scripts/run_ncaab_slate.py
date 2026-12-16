#!/usr/bin/env python3
"""Fetch current-season Barttorvik ratings and NCAAB odds, then predict.

Stops on the first failure. Does not write the value-plays cache itself;
predict_games.py writes it only after a successful run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

APP_ROOT = Path(__file__).resolve().parent.parent
LOCK_PATH = APP_ROOT / "data" / "cache" / "ncaab_picks_lock.json"
STEPS = (
    "fetch_barttorvik_2026.py",
    "fetch_ncaab_season_games.py",
    "compute_current_form.py",
    "fetch_ncaab_odds.py",
    "predict_games.py",
)


def _today_is_locked() -> bool:
    if not LOCK_PATH.exists():
        return False
    try:
        payload = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    return str(payload.get("game_date") or "") == today


def main() -> int:
    if _today_is_locked() and "--replace-locked" not in sys.argv:
        print("Today's picks are locked. Skipping ratings, odds, and predict.")
        return 0
    for script in STEPS:
        path = APP_ROOT / "scripts" / script
        print(f"\n=== {script} ===", flush=True)
        result = subprocess.run([sys.executable, str(path)], cwd=str(APP_ROOT))
        if result.returncode != 0:
            print(f"FAILED {script} (exit {result.returncode}). Cache not replaced by this step.", file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
