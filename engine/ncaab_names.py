"""Odds API names to Barttorvik, and neutral-site resolution.

A name maps only when one Barttorvik team is the longest whole-word prefix
and whatever is left is a known mascot, or an explicit alias says so.
Nothing is matched by a similarity score.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import requests

APP_ROOT = Path(__file__).resolve().parent.parent
STATS_DIR = APP_ROOT / "data" / "ncaab"
VENUE_CACHE = APP_ROOT / "data" / "cache" / "espn_home_venues.json"
ESPN_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/scoreboard"
)
ESPN_TEAMS = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/teams"
)
ESPN_CORE_TEAM = (
    "https://sports.core.api.espn.com/v2/sports/basketball/"
    "leagues/mens-college-basketball/teams/{team_id}"
)

# Trailing nickname words only. A leftover token that is not in here is not a match.
_MASCOT_2 = {
    "big green", "blue demons", "blue devils", "crimson tide", "delta devils", "demon deacons",
    "big red", "black bears", "blue hens", "blue hose", "blue raiders",
    "fighting camels", "fighting hawks", "fighting illini", "fighting irish",
    "golden bears", "golden hurricane",
    "golden eagles", "golden flashes", "golden gophers", "golden griffins",
    "golden grizzlies", "golden hurricanes", "golden lions", "golden panthers",
    "great danes", "green wave", "horned frogs", "mean green", "mountain hawks",
    "nittany lions", "purple aces", "purple eagles", "ragin cajuns",
    "rainbow warriors", "river hawks",
    "red foxes", "red raiders", "red storm", "red wolves", "running rebels",
    "scarlet knights", "screaming eagles", "sun devils", "tar heels", "thundering herd",
    "wolf pack", "yellow jackets",
}
_MASCOT_1 = {
    "aggies", "anteaters", "antelopes", "argonauts", "aztecs", "badgers", "bearcats", "bearkats",
    "bears", "beacons", "beavers", "bengals", "billikens", "bisons", "bison", "blazers",
    "bluejays", "bobcats", "broncs", "buffaloes",
    "boilers", "boilermakers", "bonnies", "braves", "broncos", "bruins", "buccaneers",
    "buckeyes", "bulldogs", "bulls", "camels",     "cardinal", "cardinals", "catamounts",
    "cavaliers", "chargers", "chanticleers", "chippewas", "colonels", "colonials",
    "commodores", "cornhuskers", "coyotes", "crimson",
    "cougars", "cowboys", "crusaders", "cyclones", "dolphins", "dons", "dragons",
    "demons", "ducks", "dukes", "eagles", "explorers", "falcons", "flames", "flyers", "friars", "gaels",
    "gamecocks", "gators", "gauchos", "governors", "greyhounds", "grizzlies",
    "hatters", "hawkeyes",
    "hawks", "highlanders", "hilltoppers", "hokies", "hoosiers", "hornets", "hoyas",
    "hurricanes", "huskies", "islanders", "jackrabbits", "jaguars", "jaspers", "jayhawks",
    "kangaroos", "keydets", "knights",
    "lakers", "lancers", "leathernecks", "leopards", "lions", "lobos", "longhorns", "lumberjacks",
    "midshipmen", "miners", "minutemen", "mocs", "monarchs", "mountaineers", "musketeers",
    "mastodons", "matadors", "mavericks", "mustangs", "norse", "orange", "ospreys", "owls", "paladins",
    "panthers", "patriots", "peacocks",
    "penguins", "phoenix", "pilots", "pioneers", "pirates", "pride", "privateers",
    "purple", "quakers", "racers", "raiders", "ramblers", "rams", "rattlers", "razorbacks",
    "rebels", "redhawks", "redbirds", "retrievers", "revolutionaries", "roadrunners",
    "rockets", "royals", "saints", "salukis", "seahawks", "seawolves", "seminoles",
    "sharks", "shockers", "skyhawks", "sooners", "spartans", "spiders", "stags",
    "sycamores", "terrapins", "tommies", "tritons", "vaqueros",
    "terriers", "texans", "thunderbirds", "tigers", "titans", "toreros", "trailblazers", "tribe",
    "trojans", "utes", "vandals", "vikings", "volunteers", "warhawks", "warriors", "waves",
    "wildcats", "wolfpack", "wolverines", "wolves", "zips", "49ers",
}
# School canon -> Barttorvik name. Only pairs that the prefix rule cannot see.
_SCHOOL_ALIASES = {
    "miami": "Miami FL",
    "miami oh": "Miami OH",
    "florida intl": "FIU",
    "florida international": "FIU",
    "south carolina upstate": "USC Upstate",
    "tenn martin": "Tennessee Martin",
    "ut martin": "Tennessee Martin",
    "ul monroe": "Louisiana Monroe",
    "boston univ": "Boston University",
    "csu bakersfield": "Cal St. Bakersfield",
    "csu fullerton": "Cal St. Fullerton",
    "csu northridge": "Cal St. Northridge",
    "central connecticut st": "Central Connecticut",
    "fort wayne": "Purdue Fort Wayne",
    "gw": "George Washington",
    "iupui": "IU Indy",
    "loyola chi": "Loyola Chicago",
    "miss valley st": "Mississippi Valley St.",
    "mt st marys": "Mount St. Mary's",
    "omaha": "Nebraska Omaha",
    "pennsylvania": "Penn",
    "prairie view": "Prairie View A&M",
    "se louisiana": "Southeastern Louisiana",
    "st thomas mn": "St. Thomas",
    "texas a and m cc": "Texas A&M Corpus Chris",
    "uic": "Illinois Chicago",
    "dixie st": "Utah Tech",
    "queens university": "Queens",
    "arkansas little rock": "Little Rock",
    "n colorado": "Northern Colorado",
    "se missouri st": "Southeast Missouri St.",
    "se missouri": "Southeast Missouri St.",
    "siu edwardsville": "SIU Edwardsville",
    "liu": "LIU",
    "umass lowell": "UMass Lowell",
    "umass": "Massachusetts",
    "ole miss": "Mississippi",
    "uconn": "Connecticut",
    "usc": "USC",
    "unlv": "UNLV",
    "utep": "UTEP",
    "utsa": "UTSA",
    "vcu": "VCU",
    "lsu": "LSU",
    "byu": "BYU",
    "smu": "SMU",
    "tcu": "TCU",
    "uab": "UAB",
    "ucf": "UCF",
    "umbc": "UMBC",
    "unc greensboro": "UNC Greensboro",
    "unc asheville": "UNC Asheville",
    "unc wilmington": "UNC Wilmington",
}

_SCOREBOARD_CACHE: dict[str, list[dict]] = {}
_VENUE_CACHE: dict[str, dict] | None = None
_BART_INDEX: dict[str, list[str]] | None = None
_BART_NAMES: list[str] | None = None


def canon_team(name: str) -> str:
    text = unicodedata.normalize("NFKD", name or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[()]", " ", text)
    text = re.sub(r"[.'’]", "", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\bstate\b", "st", text)
    text = re.sub(r"\bsaint\b", "st", text)
    return re.sub(r"\s+", " ", text).strip()


def school_canon(name: str) -> str:
    words = canon_team(name).split()
    if len(words) >= 3 and " ".join(words[-2:]) in _MASCOT_2:
        words = words[:-2]
    elif len(words) >= 2 and words[-1] in _MASCOT_1:
        words = words[:-1]
    return " ".join(words)


def _mascot_remainder(remainder: str) -> bool:
    text = remainder.strip()
    return text in _MASCOT_1 or text in _MASCOT_2


def barttorvik_names(season: int | None = None) -> list[str]:
    global _BART_NAMES
    if _BART_NAMES is not None and season is None:
        return _BART_NAMES
    path = STATS_DIR / f"team_stats_{season}.csv" if season else None
    if path is None or not path.exists():
        files = sorted(STATS_DIR.glob("team_stats_*.csv"))
        path = files[-1] if files else None
    if path is None or not path.exists():
        return []
    import pandas as pd

    frame = pd.read_csv(path)
    if "TEAM" not in frame.columns:
        return []
    names = [str(name).strip() for name in frame["TEAM"].dropna().unique() if str(name).strip()]
    if season is None:
        _BART_NAMES = names
    return names


def bart_index(names: list[str] | None = None) -> dict[str, list[str]]:
    global _BART_INDEX
    if names is None and _BART_INDEX is not None:
        return _BART_INDEX
    source = barttorvik_names() if names is None else names
    index: dict[str, list[str]] = {}
    for name in source:
        index.setdefault(canon_team(name), []).append(name)
    if names is None:
        _BART_INDEX = index
    return index


def bart_match(odds_name: str, index: dict[str, list[str]] | None = None) -> str | None:
    """One Barttorvik name, or None when the name is ambiguous or unknown."""
    index = bart_index() if index is None else index
    canon = canon_team(odds_name)
    if not canon:
        return None
    hits: list[tuple[int, str]] = []
    for key, names in index.items():
        if not key:
            continue
        if canon == key:
            remainder = ""
        elif canon.startswith(key + " "):
            remainder = canon[len(key) + 1 :]
        else:
            continue
        if remainder and not _mascot_remainder(remainder):
            continue
        for name in names:
            hits.append((len(key), name))
    if hits:
        best = max(length for length, _name in hits)
        chosen = list(dict.fromkeys(name for length, name in hits if length == best))
        if len(chosen) == 1:
            return chosen[0]
        return None
    school = school_canon(odds_name)
    alias = _SCHOOL_ALIASES.get(school)
    if alias:
        owners = index.get(canon_team(alias), [])
        if alias in owners or (len(owners) == 1 and owners[0] == alias):
            return alias
        if alias in barttorvik_names():
            return alias
    # ESPN sometimes drops the trailing St. Use it only when that St. team is unique.
    if school and not school.endswith(" st") and school not in index:
        owners = index.get(school + " st", [])
        if len(owners) == 1:
            return owners[0]
    return None


def same_club(left: str, right: str, index: dict[str, list[str]] | None = None) -> bool:
    index = bart_index() if index is None else index
    first = bart_match(left, index)
    second = bart_match(right, index)
    return bool(first and second and first == second)


def _norm_place(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _load_venue_cache() -> dict[str, dict]:
    global _VENUE_CACHE
    if _VENUE_CACHE is not None:
        return _VENUE_CACHE
    if VENUE_CACHE.exists():
        try:
            _VENUE_CACHE = json.loads(VENUE_CACHE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _VENUE_CACHE = {}
    else:
        _VENUE_CACHE = {}
    return _VENUE_CACHE


def _save_venue_cache() -> None:
    if _VENUE_CACHE is None:
        return
    VENUE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    VENUE_CACHE.write_text(json.dumps(_VENUE_CACHE, indent=2), encoding="utf-8")


def _espn_scoreboard(on_date: date) -> list[dict]:
    key = on_date.strftime("%Y%m%d")
    if key in _SCOREBOARD_CACHE:
        return _SCOREBOARD_CACHE[key]
    try:
        response = requests.get(
            ESPN_SCOREBOARD,
            params={"groups": 50, "limit": 400, "dates": key},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        _SCOREBOARD_CACHE[key] = []
        return []
    rows = []
    for event in payload.get("events") or []:
        competitions = event.get("competitions") or []
        if not competitions or not isinstance(competitions[0], dict):
            continue
        comp = competitions[0]
        home = away = home_id = ""
        for competitor in comp.get("competitors") or []:
            if not isinstance(competitor, dict):
                continue
            side = str(competitor.get("homeAway") or "").lower()
            team = competitor.get("team") if isinstance(competitor.get("team"), dict) else {}
            name = str(team.get("displayName") or team.get("name") or "").strip()
            if side == "home":
                home = name
                home_id = str(team.get("id") or "")
            elif side == "away":
                away = name
        if not home or not away:
            continue
        venue = comp.get("venue") if isinstance(comp.get("venue"), dict) else {}
        address = venue.get("address") if isinstance(venue.get("address"), dict) else {}
        flag = comp.get("neutralSite")
        rows.append(
            {
                "home": home,
                "away": away,
                "home_id": home_id,
                "neutral": bool(flag) if isinstance(flag, bool) else None,
                "venue_name": str(venue.get("fullName") or ""),
                "venue_city": str(address.get("city") or ""),
                "venue_state": str(address.get("state") or ""),
            }
        )
    _SCOREBOARD_CACHE[key] = rows
    return rows


def _home_venue(team_id: str) -> dict | None:
    if not team_id:
        return None
    cache = _load_venue_cache()
    if team_id in cache:
        return cache[team_id] or None
    try:
        response = requests.get(ESPN_CORE_TEAM.format(team_id=team_id), timeout=20)
        response.raise_for_status()
        venue = response.json().get("venue") or {}
        address = venue.get("address") if isinstance(venue.get("address"), dict) else {}
        record = {
            "name": str(venue.get("fullName") or ""),
            "city": str(address.get("city") or ""),
            "state": str(address.get("state") or ""),
        }
    except (requests.RequestException, ValueError):
        record = {}
    cache[team_id] = record
    _save_venue_cache()
    return record or None


def _venue_decision(event: dict) -> tuple[bool | None, str]:
    game_name = _norm_place(event.get("venue_name") or "")
    game_city = _norm_place(event.get("venue_city") or "")
    game_state = _norm_place(event.get("venue_state") or "")
    home = _home_venue(str(event.get("home_id") or ""))
    if not home:
        return None, "no_home_arena"
    home_name = _norm_place(home.get("name") or "")
    home_city = _norm_place(home.get("city") or "")
    home_state = _norm_place(home.get("state") or "")
    if game_name and home_name and game_name == home_name:
        return False, "home_arena"
    if game_name and home_name and game_name != home_name:
        return True, "venue_not_home"
    cities_known = bool(game_city and home_city)
    states_agree = (not game_state or not home_state or game_state == home_state)
    if cities_known and game_city == home_city and states_agree:
        return False, "home_arena"
    if cities_known and game_city != home_city:
        return True, "venue_not_home"
    return None, "no_home_arena"


def resolve_neutral(home: str, away: str, on_date: date) -> tuple[bool | None, str]:
    """ESPN neutralSite, then the game venue against the home arena.

    Returns (None, source) when every source failed. Never defaults to False.
    """
    events: list[dict] = []
    for day in (on_date, on_date - timedelta(days=1), on_date + timedelta(days=1)):
        events.extend(_espn_scoreboard(day))
    hits = [
        event for event in events
        if same_club(home, event["home"]) and same_club(away, event["away"])
    ]
    unique = {(event["home"], event["away"]): event for event in hits}
    if len(unique) != 1:
        if not events:
            return None, "espn_unavailable"
        return None, "no_espn_game"
    event = next(iter(unique.values()))
    if event["neutral"] is not None:
        return event["neutral"], "espn_neutralSite"
    return _venue_decision(event)
