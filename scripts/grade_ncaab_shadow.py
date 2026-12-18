#!/usr/bin/env python3
"""Grade shadow NCAAB plays against the Odds API line stored at pick time.

ATS uses Market_Spread from the slate (the number we would have bet).
Closing_Spread is the last pre-tip Odds API capture. CLV_Pts is how many
points that number moved in our favor (positive = we beat the close).
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.play_history import apply_ncaab_shadow_grade, void_ncaab_after_title

HIST = ROOT / "data" / "historical_betting_performance.csv"
GAMES = ROOT / "data" / "ncaab" / "season_games_2027.csv"
HIST_GAMES = ROOT / "data" / "ncaab" / "historical_games.csv"
NAME_MAP = ROOT / "data" / "ncaab" / "team_name_map.csv"
ODDS_DB = ROOT / "data" / "odds.db"
TITLE_GAME = "2026-04-06"


def _score_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["date", "home", "away", "margin"])
    games = pd.read_csv(path)
    if not {"date", "home_team", "away_team", "home_score", "away_score"}.issubset(games.columns):
        return pd.DataFrame(columns=["date", "home", "away", "margin"])
    games["date"] = pd.to_datetime(games["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    games["margin"] = pd.to_numeric(games["home_score"], errors="coerce") - pd.to_numeric(games["away_score"], errors="coerce")
    out = games.rename(columns={"home_team": "home", "away_team": "away"})[["date", "home", "away", "margin"]]
    return out.dropna(subset=["date", "margin"])


def _scores() -> pd.DataFrame:
    frames = [_score_file(GAMES), _score_file(HIST_GAMES)]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "home", "away", "margin"])
    return pd.concat(frames, ignore_index=True).drop_duplicates(["date", "home", "away"], keep="last")


def _closes() -> pd.DataFrame:
    if not ODDS_DB.exists():
        return pd.DataFrame(columns=["date", "home", "away", "close_spread"])
    conn = sqlite3.connect(ODDS_DB)
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='ncaab_market_closes'"
        ).fetchone()
        if not exists:
            return pd.DataFrame(columns=["date", "home", "away", "close_spread"])
        frame = pd.read_sql_query(
            "SELECT commence_time, home_team, away_team, home_spread, captured_at FROM ncaab_market_closes",
            conn,
        )
    finally:
        conn.close()
    if frame.empty:
        return pd.DataFrame(columns=["date", "home", "away", "close_spread"])
    name_map = {}
    if NAME_MAP.exists():
        mapped = pd.read_csv(NAME_MAP)
        name_map = dict(zip(mapped["odds_api_name"], mapped["barttorvik_name"]))
    frame["home"] = frame["home_team"].map(lambda n: name_map.get(n, n))
    frame["away"] = frame["away_team"].map(lambda n: name_map.get(n, n))
    frame["date"] = pd.to_datetime(frame["commence_time"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    frame = frame.rename(columns={"home_spread": "close_spread"})
    return frame[["date", "home", "away", "close_spread", "captured_at"]]


def _grade_pending_through_title(scores: pd.DataFrame) -> tuple[int, int]:
    """Grade pending 2025-26 play_history rows on or before the title game when a final exists."""
    db = ROOT / "data" / "espn.db"
    if not db.exists():
        return 0, 0
    conn = sqlite3.connect(db)
    try:
        pending = pd.read_sql_query(
            """
            SELECT play_id, date_generated, home_team, away_team, recommended_side, market_spread, spread_or_total
            FROM play_history
            WHERE sport LIKE 'NCAAB%'
              AND (result IS NULL OR TRIM(result) = '')
              AND substr(date_generated, 1, 10) <= ?
            """,
            conn,
            params=(TITLE_GAME,),
        )
    except sqlite3.OperationalError:
        return 0, 0
    finally:
        conn.close()
    if pending.empty:
        return 0, 0
    graded = 0
    for _, row in pending.iterrows():
        day = str(row["date_generated"])[:10]
        home, away = str(row["home_team"]), str(row["away_team"])
        score = scores[(scores["date"] == day) & (scores["home"] == home) & (scores["away"] == away)]
        spread = pd.to_numeric(row.get("market_spread"), errors="coerce")
        if pd.isna(spread):
            continue
        if len(score) != 1:
            continue
        margin = float(score.iloc[0]["margin"])
        cover = margin + float(spread)
        side = str(row.get("recommended_side") or "")
        if cover == 0:
            result = "P"
        elif (side == home and cover > 0) or (side == away and cover < 0):
            result = "W"
        else:
            result = "L"
        conn = sqlite3.connect(db)
        try:
            conn.execute(
                "UPDATE play_history SET result = ? WHERE play_id = ? AND (result IS NULL OR TRIM(result) = '')",
                (result, int(row["play_id"])),
            )
            conn.commit()
        finally:
            conn.close()
        graded += 1
    return len(pending), graded


def _eastern_today():
    return datetime.now(ZoneInfo("America/New_York")).date()


def _game_date(value) -> datetime | None:
    text = str(value or "")[:10]
    try:
        return datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade shadow NCAAB plays and void post-title rows.")
    parser.add_argument("--date", help="Grade this slate date only (YYYY-MM-DD).")
    parser.add_argument("--previous-day", action="store_true", help="Grade yesterday in America/New_York.")
    args = parser.parse_args()
    today = _eastern_today()
    yesterday = (today - timedelta(days=1)).isoformat()
    grade_date = args.date
    if args.previous_day:
        grade_date = yesterday

    voided = void_ncaab_after_title()
    scores = _scores()
    pending_n, pending_graded = _grade_pending_through_title(scores)

    if not HIST.exists():
        print(f"No {HIST}")
        print(f"Voided after {TITLE_GAME}: {voided}. Pending through title game: {pending_n}, graded {pending_graded}.")
        return 1
    hist = pd.read_csv(HIST)
    if "build_status" not in hist.columns:
        print("No shadow rows.")
        print(f"Voided after {TITLE_GAME}: {voided}. Pending through title game: {pending_n}, graded {pending_graded}.")
        return 0
    dates = hist["Date"].astype(str).str[:10]
    shadow = hist["build_status"].astype(str).eq("shadow")
    if grade_date:
        shadow = shadow & dates.eq(grade_date)
        scope = grade_date
    else:
        # Catch up every earlier slate. Today's card is still in progress at 09:00 and 11:00.
        shadow = shadow & dates.le(yesterday) & dates.ne("") & dates.ne("nan")
        scope = f"all ungraded shadow plays through {yesterday}"
    if not shadow.any():
        print("No shadow rows.")
        print(f"Voided after {TITLE_GAME}: {voided}. Pending through title game: {pending_n}, graded {pending_graded}.")
        print("Missing finals 2+ days late: 0.")
        return 0
    for col in ("Actual_Margin", "ATS_Result", "Closing_Spread", "CLV_Pts", "Line_Source"):
        if col not in hist.columns:
            hist[col] = None
    closes = _closes()
    graded = clv_n = synced = 0
    for idx, row in hist.loc[shadow].iterrows():
        day = str(row.get("Date") or "")[:10]
        home, away = str(row.get("Home") or ""), str(row.get("Away") or "")
        hist.at[idx, "Line_Source"] = "odds_api_pick"
        score = scores[(scores["date"] == day) & (scores["home"] == home) & (scores["away"] == away)]
        spread = pd.to_numeric(row.get("Market_Spread"), errors="coerce")
        result_letter = None
        if len(score) == 1 and pd.notna(spread) and pd.isna(row.get("ATS_Result")):
            margin = float(score.iloc[0]["margin"])
            cover = margin + float(spread)
            hist.at[idx, "Actual_Margin"] = margin
            if cover == 0:
                hist.at[idx, "ATS_Result"] = "Push"
                result_letter = "P"
            else:
                pick = str(row.get("Pick_Spread") or "")
                won = (pick == "Home" and cover > 0) or (pick == "Away" and cover < 0)
                hist.at[idx, "ATS_Result"] = "Win" if won else "Loss"
                result_letter = "W" if won else "L"
            graded += 1
        elif str(row.get("ATS_Result") or "") in ("Win", "Loss", "Push"):
            result_letter = {"Win": "W", "Loss": "L", "Push": "P"}[str(row.get("ATS_Result"))]
        close_line = None
        clv = None
        close = closes[(closes["date"] == day) & (closes["home"] == home) & (closes["away"] == away)]
        if len(close) >= 1 and pd.notna(spread):
            close_line = float(close.sort_values("captured_at").iloc[-1]["close_spread"])
            hist.at[idx, "Closing_Spread"] = close_line
            pick = str(row.get("Pick_Spread") or "")
            if pick == "Home":
                clv = float(spread) - close_line
            elif pick == "Away":
                clv = close_line - float(spread)
            if clv is not None:
                hist.at[idx, "CLV_Pts"] = clv
                clv_n += 1
        synced += apply_ncaab_shadow_grade(day, home, away, result_letter, close_line, clv)
    hist.to_csv(HIST, index=False)
    late_cutoff = today - timedelta(days=2)
    late = 0
    for idx, row in hist.loc[shadow].iterrows():
        result = hist.at[idx, "ATS_Result"]
        if pd.notna(result) and str(result).strip() not in ("", "nan"):
            continue
        game_day = _game_date(row.get("Date"))
        if game_day is None or game_day.date() > late_cutoff:
            continue
        late += 1
        home, away = str(row.get("Home") or ""), str(row.get("Away") or "")
        print(
            f"MISSING FINAL: {game_day.date().isoformat()} {away} @ {home} "
            "still has no final 2 days after the game."
        )
    print(
        f"Shadow rows {int(shadow.sum())} ({scope}). "
        f"Graded against the pick-time Odds API line: {graded}. Close/CLV filled: {clv_n}. "
        f"play_history rows updated: {synced}."
    )
    print(
        f"Voided after the {TITLE_GAME} title game: {voided}. "
        f"Pending on or before that date: {pending_n}, graded from finals: {pending_graded}."
    )
    print(f"Missing finals 2+ days late: {late}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
