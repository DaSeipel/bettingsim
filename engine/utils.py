"""
Shared utilities for date/season parsing used across engine and scripts.
Consolidates _parse_date and _game_season_from_date to avoid duplication and drift.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Optional


def parse_date(s: Any) -> Optional[datetime]:
    """
    Parse game_date string or value to datetime. Returns None if invalid.
    Supports: YYYY-MM-DD, YYYY/MM/DD, and "Jan 15, 2024" (e.g. from nba_api).
    """
    if s is None:
        return None
    try:
        import pandas as pd
        if pd.isna(s):
            return None
    except ImportError:
        pass
    s = str(s).strip()
    if not s:
        return None
    if len(s) >= 10:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            try:
                return datetime.strptime(s[:10], "%Y/%m/%d")
            except ValueError:
                pass
    try:
        return datetime.strptime(s, "%b %d, %Y")
    except ValueError:
        pass
    return None


def ncaab_season(on_date: Optional[date] = None) -> int:
    """NCAAB season key (spring year). October or later belongs to next year's season."""
    on_date = on_date or date.today()
    return on_date.year + 1 if on_date.month >= 10 else on_date.year


# Record seasons are Nov 1 through that season's title game, not the October key.
NCAAB_RECORD_SEASONS = (
    (2026, date(2025, 11, 1), date(2026, 4, 6)),
    (2027, date(2026, 11, 1), date(2027, 4, 12)),
)


def ncaab_record_season(game_date: Any) -> Optional[int]:
    """Season key from the game date. 2026 is 2025-26 through the April 6 title game. 2027 is 2026-27."""
    parsed = parse_date(game_date)
    if parsed is None:
        return None
    day = parsed.date()
    for season, start, end in NCAAB_RECORD_SEASONS:
        if start <= day <= end:
            return season
    return None


def game_season_from_date(game_date: Any) -> Optional[int]:
    """
    Derive season (end year) from game_date. Oct+ -> next year; else current year.
    E.g. 2024-11-15 -> 2025, 2024-03-01 -> 2024.
    """
    if game_date is None:
        return None
    try:
        import pandas as pd
        if pd.isna(game_date):
            return None
    except ImportError:
        pass
    s = str(game_date).strip()
    if not s or len(s) < 4:
        return None
    try:
        year = int(s[:4])
        if len(s) >= 7:
            month = int(s[5:7])
            if month >= 10:
                return year + 1
        return year
    except (ValueError, TypeError):
        return None


def effective_kenpom_season(
    game_date: Any,
    season: Optional[int],
    cutoff_month: int = 1,
    cutoff_day: int = 1,
) -> Optional[int]:
    """
    For KenPom lag (no end-of-season leakage): games before cutoff use prior season's ratings.
    E.g. cutoff (1, 1) = Jan 1 of season year: a Nov 2024 game (season 2025) uses season 2024 KenPom.
    Returns season or season-1; if season is None or game_date invalid, returns season unchanged.
    """
    if season is None:
        return None
    d = parse_date(game_date)
    if d is None:
        return season
    try:
        cutoff = date(season, cutoff_month, cutoff_day)
    except (ValueError, TypeError):
        cutoff = date(season, 1, 1)
    return season if d.date() >= cutoff else (season - 1)
