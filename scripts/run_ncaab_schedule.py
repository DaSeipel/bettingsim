#!/usr/bin/env python3
"""Mac mini NCAAB jobs. launchd calls this; the Streamlit scheduler does not.

  lock       11:00 ET — ratings, odds, predict. That run locks the day's picks.
  snapshot   18:30 and 21:30 ET — odds pull into the snapshot table only.
  grade      09:00 ET — grade yesterday's shadow plays.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from engine.odds_quota import append_credit_log, get_quota_status

EASTERN = ZoneInfo("America/New_York")


def _run(script: str, *args: str) -> int:
    path = APP_ROOT / "scripts" / script
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    result = subprocess.run([sys.executable, str(path), *args], cwd=str(APP_ROOT))
    if result.returncode != 0:
        print(f"FAILED {script} (exit {result.returncode}).", file=sys.stderr)
    return result.returncode


def _log_zero_credit(job: str) -> None:
    status = get_quota_status()
    remaining = status.get("requests_remaining")
    used = status.get("requests_used")
    append_credit_log(job, 0, used if used is not None else "", remaining if remaining is not None else "")
    print(f"[{job}] credits this pull=0 remaining={remaining}", flush=True)


def lock() -> int:
    for script in (
        "fetch_barttorvik_2026.py",
        "fetch_ncaab_season_games.py",
        "compute_current_form.py",
    ):
        code = _run(script)
        if code != 0:
            return code
    code = _run("fetch_ncaab_odds.py", "--job", "lock")
    if code != 0:
        return code
    return _run("predict_games.py", "--lock")


def snapshot() -> int:
    return _run("fetch_ncaab_odds.py", "--snapshots-only", "--job", "snapshot")


def grade() -> int:
    yesterday = (datetime.now(EASTERN) - timedelta(days=1)).date().isoformat()
    code = _run("grade_ncaab_shadow.py", "--date", yesterday)
    _log_zero_credit("grade")
    return code


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "lock":
        return lock()
    if command == "snapshot":
        return snapshot()
    if command == "grade":
        return grade()
    print("Usage: run_ncaab_schedule.py lock|snapshot|grade", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
