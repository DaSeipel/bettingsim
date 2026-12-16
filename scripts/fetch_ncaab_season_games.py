#!/usr/bin/env python3
"""Fetch this season's completed games for form and rest.

Writes data/ncaab/season_games_{season}.csv only. Does not touch historical_games.csv.
Team names are aligned to Barttorvik when the canon match is unique.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import pandas as pd

import importlib.util

from engine.utils import ncaab_season

_spec = importlib.util.spec_from_file_location(
    "fetch_historical_games",
    Path(__file__).resolve().parent / "fetch_historical_games.py",
)
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)
_fetch_barttorvik_2026_games = _hist._fetch_barttorvik_2026_games
_to_historical_games = _hist._to_historical_games

NCAAB_DIR = APP_ROOT / "data" / "ncaab"


def _canon_team(name: str) -> str:
    text = (name or "").lower().replace("&", " and ")
    text = re.sub(r"[()]", " ", text)
    text = re.sub(r"[.'’]", "", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\bstate\b", "st", text)
    text = re.sub(r"\bsaint\b", "st", text)
    return re.sub(r"\s+", " ", text).strip()


def _align_names(games: pd.DataFrame, season: int) -> pd.DataFrame:
    stats_path = NCAAB_DIR / f"team_stats_{season}.csv"
    if not stats_path.exists() or games.empty:
        return games
    stats = pd.read_csv(stats_path)
    if "TEAM" not in stats.columns:
        return games
    bart = [str(name).strip() for name in stats["TEAM"].dropna().unique()]
    by_canon: dict[str, list[str]] = {}
    for name in bart:
        by_canon.setdefault(_canon_team(name), []).append(name)
    exact = set(bart)
    unmatched: list[str] = []

    def _one(name: str) -> str:
        if name in exact:
            return name
        hits = list(dict.fromkeys(by_canon.get(_canon_team(name), [])))
        if len(hits) == 1:
            if hits[0] != name:
                print(f"Season-game name alias: {name} -> {hits[0]}")
            return hits[0]
        unmatched.append(name)
        return name

    out = games.copy()
    out["home_team"] = out["home_team"].map(lambda n: _one(str(n)))
    out["away_team"] = out["away_team"].map(lambda n: _one(str(n)))
    unique_unmatched = sorted(set(unmatched))
    glued = []
    canons = list(by_canon)
    for name in unique_unmatched:
        canon = _canon_team(name)
        if any(other and other != canon and (canon.startswith(other) or canon.endswith(other)) and len(canon) > len(other) + 2 for other in canons):
            glued.append(name)
    print(f"Season-game names not in Barttorvik: {len(unique_unmatched)} (left as parsed; mostly non-D1 opponents)")
    if glued:
        print(f"Possible unsplit team names ({len(glued)}):", file=sys.stderr)
        for name in glued[:25]:
            print(f"  UNSPLIT SEASON GAME TEAM: {name}", file=sys.stderr)
    return out


def main() -> int:
    season = ncaab_season()
    print(f"NCAAB season key: {season}")
    raw = _fetch_barttorvik_2026_games()
    if raw.empty:
        print("No season results downloaded.", file=sys.stderr)
        return 1
    games = _to_historical_games(raw, season_year=season)
    if games.empty:
        print(f"No parsable {season} games.", file=sys.stderr)
        return 1
    games = _align_names(games, season)
    output = NCAAB_DIR / f"season_games_{season}.csv"
    games.to_csv(output, index=False)
    print(f"Wrote {len(games)} games ({games['date'].min()} to {games['date'].max()}) -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
