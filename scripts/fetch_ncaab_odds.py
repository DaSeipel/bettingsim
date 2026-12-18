#!/usr/bin/env python3
"""
Fetch today's NCAAB slate from The Odds API (basketball_ncaab).

Markets: spreads only (1 credit per region). Region: US. Consensus: median of implied
probabilities, converted back to American odds. Spread and total lines are
the median, snapped to the nearest half point.

Writes data/odds/live_ncaab_odds.json with odds_captured_at.
Games whose commence_time is at or before the fetch time are dropped.

Neutral site comes from the ESPN scoreboard neutralSite field when the
team names match. Otherwise is_neutral is null — never defaulted to false.

Also refreshes data/ncaab/team_name_map.csv with exact and unique normalized
Odds API → Barttorvik matches. Ambiguous names are left unmapped.

Usage:
  python3 scripts/fetch_ncaab_odds.py [--job lock]
  python3 scripts/fetch_ncaab_odds.py --snapshots-only [--job snapshot]

--snapshots-only stores the pull and does not rewrite live_ncaab_odds.json,
so a later predict cannot move the locked pick lines.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import statistics
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*urllib3 v2 only supports OpenSSL.*")

import requests

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from engine.odds_quota import append_credit_log, update_quota_from_response
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))
os.chdir(APP_ROOT)

from engine.ncaab_names import bart_index, bart_match, barttorvik_names, resolve_neutral
from engine.utils import ncaab_season

OUTPUT_PATH = APP_ROOT / "data" / "odds" / "live_ncaab_odds.json"
NAME_MAP_PATH = APP_ROOT / "data" / "ncaab" / "team_name_map.csv"
SECRETS_PATH = APP_ROOT / ".streamlit" / "secrets.toml"
SPORT_KEY = "basketball_ncaab"
ODDS_API_URL = "https://api.the-odds-api.com/v4/sports/basketball_ncaab/odds"
ESPN_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/scoreboard"
)


class OddsApiError(RuntimeError):
    """Missing key, HTTP error, or unusable Odds API response."""


def _read_odds_api_key() -> str:
    if SECRETS_PATH.exists():
        text = SECRETS_PATH.read_text()
        match = re.search(
            r"\[the_odds_api\][^\[]*?api_key\s*=\s*['\"]([^'\"]+)['\"]",
            text,
            re.S,
        )
        if match:
            return match.group(1).strip()
    return os.environ.get("ODDS_API_KEY", "").strip()


def _american_to_prob(odds):
    if odds is None:
        return None
    try:
        price = float(odds)
    except (TypeError, ValueError):
        return None
    if price == 0:
        return None
    if price > 0:
        return 100.0 / (price + 100.0)
    return abs(price) / (abs(price) + 100.0)


def _prob_to_american(prob):
    if prob is None or prob <= 0 or prob >= 1:
        return None
    if prob >= 0.5:
        return int(round(-(prob / (1 - prob)) * 100))
    return int(round((1 - prob) / prob * 100))


def _median_american(prices):
    probs = [p for p in (_american_to_prob(price) for price in prices) if p is not None]
    if not probs:
        return None
    return _prob_to_american(statistics.median(probs))


def _parse_iso_utc(value) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


# Trailing nickname words only. Never drop a leftover token to force a match.
_MASCOT_2 = {
    "big green", "blue demons", "blue devils", "crimson tide", "demon deacons",
    "fighting illini", "fighting irish", "golden eagles", "golden flashes",
    "golden gophers", "golden griffins", "golden grizzlies", "golden hurricanes",
    "golden panthers", "great danes", "horned frogs", "mean green", "nittany lions",
    "ragin cajuns", "red raiders", "red storm", "red wolves", "running rebels",
    "scarlet knights", "screaming eagles", "sun devils", "tar heels", "thundering herd",
    "yellow jackets",
}
_MASCOT_1 = {
    "aggies", "argonauts", "aztecs", "badgers", "bearcats", "bearkats", "bears", "beavers",
    "bisons", "bison", "bluejays", "bobcats", "braves", "boilermakers", "bonnies", "broncos", "bruins",
    "buccaneers", "buckeyes", "bulldogs", "bulls", "cardinals", "cavaliers", "chanticleers",
    "colonels", "commodores", "cornhuskers", "cougars", "cowboys", "dolphins", "dons",
    "ducks", "dukes", "eagles", "falcons", "flames", "friars", "gators", "governors",
    "hatters", "hawkeyes", "hawks", "hilltoppers", "hokies", "hoosiers", "hornets", "hoyas",
    "hurricanes", "huskies", "jaguars", "jayhawks", "knights", "lakers", "lancers", "lions",
    "longhorns", "lumberjacks", "miners", "mocs", "monarchs", "mountaineers", "musketeers",
    "mustangs", "orange", "ospreys", "owls", "panthers", "peacocks", "phoenix", "pilots",
    "pioneers", "pirates", "raiders", "rams", "razorbacks", "rebels", "redhawks", "redbirds",
    "retrievers", "rockets", "royals", "seawolves", "seminoles", "sharks", "skyhawks",
    "spartans", "terrapins", "tigers", "trojans", "utes", "volunteers", "warhawks",
    "wildcats", "wolfpack", "wolverines", "wolves", "zips",
}
# Odds API school name -> Barttorvik name, after the mascot is removed.
# Used only when the remainder is not itself a Barttorvik name.
_SCHOOL_ALIASES = {
    "miami": "Miami FL",
    "miami oh": "Miami OH",
    "florida intl": "FIU",
    "florida international": "FIU",
    "south carolina upstate": "USC Upstate",
    "tenn martin": "Tennessee Martin",
    "ut martin": "Tennessee Martin",
    "ul monroe": "Louisiana Monroe",
    "queens university": "Queens",
}


def _canon_team(name: str) -> str:
    text = (name or "").lower().replace("&", " and ")
    text = re.sub(r"[()]", " ", text)
    text = re.sub(r"[.'’]", "", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\bstate\b", "st", text)
    text = re.sub(r"\bsaint\b", "st", text)
    return re.sub(r"\s+", " ", text).strip()


def _school_canon(name: str) -> str:
    """Odds API canon with a trailing mascot removed. School tokens stay."""
    words = _canon_team(name).split()
    if len(words) >= 3 and " ".join(words[-2:]) in _MASCOT_2:
        words = words[:-2]
    elif len(words) >= 2 and words[-1] in _MASCOT_1:
        words = words[:-1]
    return " ".join(words)


def _barttorvik_names(season: int) -> list[str]:
    path = APP_ROOT / "data" / "ncaab" / f"team_stats_{season}.csv"
    if not path.exists():
        return []
    import pandas as pd

    frame = pd.read_csv(path)
    if "TEAM" not in frame.columns:
        return []
    return [str(name).strip() for name in frame["TEAM"].dropna().unique() if str(name).strip()]


def _load_name_map() -> dict[str, str]:
    if not NAME_MAP_PATH.exists():
        return {}
    import pandas as pd

    frame = pd.read_csv(NAME_MAP_PATH)
    if "odds_api_name" not in frame.columns or "barttorvik_name" not in frame.columns:
        return {}
    out = {}
    for _, row in frame.iterrows():
        odds_name = str(row["odds_api_name"]).strip()
        bart_name = str(row["barttorvik_name"]).strip()
        if odds_name and bart_name and bart_name.lower() != "nan":
            out[odds_name] = bart_name
    return out


def _unique_barttorvik_name(odds_name: str, bart_names: list[str], by_canon: dict[str, list[str]]) -> str | None:
    """Map only an exact school name or an explicit alias. Never drop extra tokens."""
    exact = [name for name in bart_names if name == odds_name]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return None
    school = _school_canon(odds_name)
    hits = by_canon.get(school, [])
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        return None
    alias = _SCHOOL_ALIASES.get(school)
    if alias and alias in bart_names:
        print(f"Team map alias: {odds_name} -> {alias}")
        return alias
    return None


def update_team_name_map(odds_names: list[str], season: int) -> list[str]:
    """Add a confident match. An existing row is left in place when this name does not match."""
    index = bart_index(barttorvik_names(season))
    existing = _load_name_map()
    added = 0
    unmatched = []
    for odds_name in sorted(set(odds_names)):
        mapped = bart_match(odds_name, index)
        if mapped:
            if existing.get(odds_name) != mapped:
                added += 1
            existing[odds_name] = mapped
        else:
            unmatched.append(odds_name)
    NAME_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    rows = [
        {"odds_api_name": odds_name, "barttorvik_name": bart_name}
        for odds_name, bart_name in sorted(existing.items())
    ]
    pd.DataFrame(rows, columns=["odds_api_name", "barttorvik_name"]).to_csv(NAME_MAP_PATH, index=False)
    print(f"Team name map: {len(rows)} rows ({added} new) -> {NAME_MAP_PATH}")
    if unmatched:
        print("UNMATCHED ODDS API TEAMS (not written; predict will skip them):", file=sys.stderr)
        for name in unmatched:
            print(f"  UNMATCHED TEAM: {name}", file=sys.stderr)
    return unmatched


def _names_align(odds_name: str, espn_name: str) -> bool:
    """True when the Odds API name and ESPN display name are the same club.

    ESPN uses 'Duke Blue Devils'; the Odds API uses 'Duke'. A match is the
    equal canon, or one canon starting the other as a whole word. Callers
    still require exactly one ESPN game to match.
    """
    left, right = _canon_team(odds_name), _canon_team(espn_name)
    if not left or not right:
        return False
    return left == right or right.startswith(left + " ") or left.startswith(right + " ")


def _espn_neutral_events(on_date) -> list[dict]:
    """ESPN scoreboard rows: home, away, neutral (bool or None)."""
    dates = on_date.strftime("%Y%m%d")
    try:
        response = requests.get(
            ESPN_SCOREBOARD,
            params={"groups": 50, "limit": 300, "dates": dates},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        print(f"ESPN scoreboard unavailable ({exc}); is_neutral left null.", file=sys.stderr)
        return []
    out = []
    for event in payload.get("events") or []:
        competitions = event.get("competitions") or []
        if not competitions or not isinstance(competitions[0], dict):
            continue
        comp = competitions[0]
        home = away = ""
        for competitor in comp.get("competitors") or []:
            if not isinstance(competitor, dict):
                continue
            side = str(competitor.get("homeAway") or "").lower()
            team = competitor.get("team") if isinstance(competitor.get("team"), dict) else {}
            name = str(team.get("displayName") or team.get("name") or "").strip()
            if side == "home":
                home = name
            elif side == "away":
                away = name
        if not home or not away:
            continue
        flag = comp.get("neutralSite")
        out.append({"home": home, "away": away, "neutral": bool(flag) if isinstance(flag, bool) else None})
    return out


def _consensus_side(points: list[float], prices: list[float]) -> tuple[float | None, int | None]:
    if not points:
        return None, None
    median_point = statistics.median(points)
    snapped = round(median_point * 2) / 2
    near_prices = [price for point, price in zip(points, prices) if abs(point - median_point) <= 0.5]
    return snapped, _median_american(near_prices or prices)


def _job_name() -> str:
    if "--job" in sys.argv:
        idx = sys.argv.index("--job")
        if idx + 1 < len(sys.argv):
            return sys.argv[idx + 1]
    return "snapshot" if "--snapshots-only" in sys.argv else "odds"


def fetch_odds_events(
    api_key: str,
    fetched_at: datetime,
    *,
    allow_empty: bool = False,
) -> tuple[list[dict], str, str, str]:
    if not api_key:
        raise OddsApiError("No API key in secrets.toml [the_odds_api] or ODDS_API_KEY.")
    params = {
        "regions": "us",
        "markets": "spreads",
        "oddsFormat": "american",
        "apiKey": api_key,
    }
    try:
        response = requests.get(ODDS_API_URL, params=params, timeout=25)
    except requests.RequestException as exc:
        raise OddsApiError(f"HTTP error: {exc}") from exc
    remaining = response.headers.get("x-requests-remaining", "?")
    used = response.headers.get("x-requests-used", "?")
    last = response.headers.get("x-requests-last", "?")
    update_quota_from_response(response)
    append_credit_log(_job_name(), last, used, remaining)
    if response.status_code != 200:
        raise OddsApiError(
            f"HTTP {response.status_code}: {response.text[:300]} "
            f"(credits used={used} remaining={remaining})"
        )
    try:
        events = response.json()
    except json.JSONDecodeError as exc:
        raise OddsApiError("Failed to parse JSON.") from exc
    if not isinstance(events, list) or not events:
        raise OddsApiError(f"Empty events list (credits used={used} remaining={remaining}).")

    games = []
    dropped_started = 0
    for event in events:
        away = str(event.get("away_team") or "").strip()
        home = str(event.get("home_team") or "").strip()
        commence = _parse_iso_utc(event.get("commence_time"))
        if not away or not home or commence is None:
            continue
        if commence <= fetched_at:
            dropped_started += 1
            continue

        home_spread_pts: list[float] = []
        home_spread_px: list[float] = []
        away_spread_pts: list[float] = []
        away_spread_px: list[float] = []
        ml_home: list[float] = []
        ml_away: list[float] = []
        totals_rows: list[tuple[float, int, int]] = []

        for book in event.get("bookmakers") or []:
            for market in book.get("markets") or []:
                key = market.get("key")
                outcomes = market.get("outcomes") or []
                if key == "spreads":
                    for outcome in outcomes:
                        name = str(outcome.get("name") or "")
                        point = outcome.get("point")
                        price = outcome.get("price")
                        if point is None or price is None:
                            continue
                        if name == home:
                            home_spread_pts.append(float(point))
                            home_spread_px.append(float(price))
                        elif name == away:
                            away_spread_pts.append(float(point))
                            away_spread_px.append(float(price))
                elif key == "h2h":
                    for outcome in outcomes:
                        name = str(outcome.get("name") or "")
                        price = outcome.get("price")
                        if price is None:
                            continue
                        if name == home:
                            ml_home.append(float(price))
                        elif name == away:
                            ml_away.append(float(price))
                elif key == "totals":
                    line = over_px = under_px = None
                    for outcome in outcomes:
                        label = str(outcome.get("name") or "").lower()
                        if label == "over":
                            over_px = outcome.get("price")
                            if outcome.get("point") is not None:
                                line = float(outcome["point"])
                        elif label == "under":
                            under_px = outcome.get("price")
                            if line is None and outcome.get("point") is not None:
                                line = float(outcome["point"])
                    if line is not None and over_px is not None and under_px is not None:
                        totals_rows.append((line, int(over_px), int(under_px)))

        home_line, home_price = _consensus_side(home_spread_pts, home_spread_px)
        away_line, away_price = _consensus_side(away_spread_pts, away_spread_px)
        total = {"line": None, "over_odds": None, "under_odds": None}
        if totals_rows:
            median_line = statistics.median([row[0] for row in totals_rows])
            near = [row for row in totals_rows if abs(row[0] - median_line) <= 0.5] or totals_rows
            total = {
                "line": round(median_line * 2) / 2,
                "over_odds": _median_american([row[1] for row in near]),
                "under_odds": _median_american([row[2] for row in near]),
            }
        games.append(
            {
                "event_id": str(event.get("id") or ""),
                "commence_time": commence.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "home_team": home,
                "away_team": away,
                "is_neutral": None,
                "spread": {
                    "home_point": home_line,
                    "home_price": home_price,
                    "away_point": away_line,
                    "away_price": away_price,
                },
                "moneyline": {
                    "home_odds": _median_american(ml_home),
                    "away_odds": _median_american(ml_away),
                },
                "total": total,
            }
        )

    print(
        f"Odds API events={len(events)} future_games={len(games)} "
        f"dropped_already_started={dropped_started} credits this pull={last} "
        f"used={used} remaining={remaining}",
        flush=True,
    )
    if not games and not allow_empty:
        raise OddsApiError("No games with commence_time after the fetch time.")
    return games, last, used, remaining


def store_market_snapshots(games: list[dict], captured_at: str) -> int:
    """Store this pull. The close for a game is the last row with captured_at before tip."""
    db_path = APP_ROOT / "data" / "odds.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ncaab_market_snapshots (
                event_id TEXT NOT NULL,
                captured_at TEXT NOT NULL,
                commence_time TEXT NOT NULL,
                home_team TEXT NOT NULL,
                away_team TEXT NOT NULL,
                home_spread REAL,
                home_price INTEGER,
                away_spread REAL,
                away_price INTEGER,
                PRIMARY KEY (event_id, captured_at)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ncaab_market_closes (
                event_id TEXT PRIMARY KEY,
                commence_time TEXT,
                home_team TEXT,
                away_team TEXT,
                captured_at TEXT,
                home_spread REAL,
                home_price INTEGER,
                away_spread REAL,
                away_price INTEGER
            )
            """
        )
        rows = []
        for game in games:
            spread = game.get("spread") or {}
            if not game.get("event_id") or spread.get("home_point") is None:
                continue
            # These games were already dropped if tip had passed, so this capture is pre-tip.
            if str(game.get("commence_time") or "") <= captured_at:
                continue
            rows.append(
                (
                    game["event_id"],
                    captured_at,
                    game["commence_time"],
                    game["home_team"],
                    game["away_team"],
                    spread.get("home_point"),
                    spread.get("home_price"),
                    spread.get("away_point"),
                    spread.get("away_price"),
                )
            )
        conn.executemany(
            """
            INSERT OR REPLACE INTO ncaab_market_snapshots (
                event_id, captured_at, commence_time, home_team, away_team,
                home_spread, home_price, away_spread, away_price
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("DELETE FROM ncaab_market_closes")
        conn.execute(
            """
            INSERT INTO ncaab_market_closes (
                event_id, commence_time, home_team, away_team, captured_at,
                home_spread, home_price, away_spread, away_price
            )
            SELECT event_id, commence_time, home_team, away_team, captured_at,
                   home_spread, home_price, away_spread, away_price
            FROM ncaab_market_snapshots AS s
            WHERE captured_at < commence_time
              AND captured_at = (
                  SELECT MAX(captured_at) FROM ncaab_market_snapshots
                  WHERE event_id = s.event_id AND captured_at < commence_time
              )
            """
        )
        conn.commit()
    finally:
        conn.close()
    print(f"Stored {len(rows)} pre-tip spread snapshots. Close = last capture before tip.")
    return len(rows)


def _attach_neutral(games: list[dict], on_date) -> None:
    """Fill is_neutral from ESPN, then the home arena. Unknown stays null."""
    known = unknown = 0
    for game in games:
        commence = _parse_iso_utc(game.get("commence_time"))
        tip_date = commence.astimezone(ZoneInfo("America/New_York")).date() if commence else on_date
        flag, source = resolve_neutral(game["home_team"], game["away_team"], tip_date)
        game["is_neutral"] = flag
        game["neutral_source"] = source
        if flag is None:
            unknown += 1
        else:
            known += 1
        print(
            f"NEUTRAL {source}: {game['away_team']} @ {game['home_team']} -> {flag}",
            flush=True,
        )
    print(f"Neutral: known={known} unknown={unknown} (unknown stays null, not false)")


def rebuild_name_map(season: int) -> int:
    """Pull the Odds API participant whitelist (1 credit) and write confident rows only."""
    saved = APP_ROOT / "data" / "ncaab" / "odds_api_participants.json"
    if "--from-saved" in sys.argv and saved.exists():
        payload = json.loads(saved.read_text(encoding="utf-8"))
        print(f"Participants: using saved {saved.name} (no Odds API call).")
    else:
        api_key = _read_odds_api_key()
        if not api_key:
            print("No API key in secrets.toml [the_odds_api] or ODDS_API_KEY.", file=sys.stderr)
            return 1
        response = requests.get(
            "https://api.the-odds-api.com/v4/sports/basketball_ncaab/participants",
            params={"apiKey": api_key},
            timeout=30,
        )
        update_quota_from_response(response)
        last = response.headers.get("x-requests-last", "?")
        used = response.headers.get("x-requests-used", "?")
        remaining = response.headers.get("x-requests-remaining", "?")
        append_credit_log("participants", last, used, remaining)
        print(
            f"[participants] credits this pull={last} used={used} remaining={remaining}",
            flush=True,
        )
        if response.status_code != 200:
            print(f"participants HTTP {response.status_code}: {response.text[:200]}", file=sys.stderr)
            return 1
        payload = response.json()
        if not isinstance(payload, list):
            print("participants response was not a list.", file=sys.stderr)
            return 1
        saved.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    odds_names = sorted({str(row.get("full_name") or "").strip() for row in payload if str(row.get("full_name") or "").strip()})
    live = OUTPUT_PATH
    if live.exists():
        try:
            document = json.loads(live.read_text(encoding="utf-8"))
            for game in document.get("games") or []:
                for side in ("home_team", "away_team"):
                    name = str(game.get(side) or "").strip()
                    if name and name not in odds_names:
                        odds_names.append(name)
        except (OSError, json.JSONDecodeError):
            pass
    index = bart_index(barttorvik_names(season))
    rows = []
    unmatched = []
    for odds_name in odds_names:
        mapped = bart_match(odds_name, index)
        if mapped:
            rows.append({"odds_api_name": odds_name, "barttorvik_name": mapped})
        else:
            unmatched.append(odds_name)
    rows.sort(key=lambda row: row["odds_api_name"])
    import pandas as pd

    pd.DataFrame(rows, columns=["odds_api_name", "barttorvik_name"]).to_csv(NAME_MAP_PATH, index=False)
    mapped_bart = {row["barttorvik_name"] for row in rows}
    bare = sorted(name for name in barttorvik_names(season) if name not in mapped_bart)
    print(f"Team name map: {len(rows)} confident rows, {len(unmatched)} unmapped Odds API names.")
    if unmatched:
        print("UNMAPPED (not written):")
        for name in unmatched:
            print(f"  {name}")
    print(f"Barttorvik teams with no Odds API name: {len(bare)}")
    for name in bare:
        print(f"  {name}")
    return 0


def main() -> int:
    snapshots_only = "--snapshots-only" in sys.argv
    fetched_at = datetime.now(timezone.utc)
    today_et = fetched_at.astimezone(ZoneInfo("America/New_York")).date()
    season = ncaab_season(today_et)
    print(f"NCAAB season key: {season}  slate date ET: {today_et.isoformat()}")
    if "--map-only" in sys.argv:
        return rebuild_name_map(season)
    try:
        games, last, used, remaining = fetch_odds_events(
            _read_odds_api_key(),
            fetched_at,
            allow_empty=snapshots_only,
        )
    except OddsApiError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    captured = fetched_at.isoformat().replace("+00:00", "Z")
    print(
        f"credits this pull={last} used={used} remaining={remaining}",
        flush=True,
    )
    if snapshots_only:
        store_market_snapshots(games, captured)
        print(
            f"Snapshots only: stored {len(games)} pre-tip game(s). "
            "live_ncaab_odds.json was not changed and picks were not re-run."
        )
        return 0
    _attach_neutral(games, today_et)
    odds_names = [game["home_team"] for game in games] + [game["away_team"] for game in games]
    update_team_name_map(odds_names, season)
    payload = {
        "fetched_at_utc": captured,
        "odds_captured_at": captured,
        "sport_key": SPORT_KEY,
        "source": "the_odds_api",
        "bookmaker_title": "TheOddsAPI consensus (median, US books)",
        "games_date_et": today_et.isoformat(),
        "season": season,
        "games": games,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    store_market_snapshots(games, captured)
    print(f"Wrote {len(games)} game(s) to {OUTPUT_PATH}")
    print(f"[odds_api] credits used: {used} | remaining: {remaining}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
