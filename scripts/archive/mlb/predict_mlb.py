#!/usr/bin/env python3
"""
Generate data/cache/mlb_value_plays.json from data/odds/live_mlb_odds.json,
data/mlb/team_stats.csv (scripts/fetch_mlb_stats.py), and optionally
data/mlb/pitcher_stats.csv (scripts/fetch_mlb_pitchers.py), and optionally
data/mlb/recent_form.csv (scripts/fetch_mlb_recent_form.py — run once per day;
includes recent_ra_avg for short-term runs allowed and recent_era from last 5 boxscores).

Requires fetch_mlb_odds.py to have run so live_mlb_odds.json exists.
Optional: scripts/fetch_mlb_weather.py after odds (writes data/cache/mlb_weather.json) for
temperature nudge on moneyline team quality and wind nudge on predicted totals.

Best results: run fetch_mlb_pitchers.py after odds so starter FIP/xFIP blend, K9/BB9, and innings_pitched are available.
Low-IP starters shrink pitcher weight toward team stats (see PITCH_MATCHUP_WEIGHT / _pitcher_confidence;
max ~45% pitcher / 55% team when both starters have 50+ IP (full confidence; see _pitcher_confidence).

card_date: prefers games_date_et from live odds (MLB calendar day in ET); else America/New_York today.

When at least one play is written, also copies mlb_value_plays.json to
data/cache/mlb_archive/YYYY-MM-DD.json (same slate key as fetch_mlb_odds.py: valid games_date_et or ET today).
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import warnings

# Set MLB_DEBUG_TEAM_QUALITY=1 to print per-team inputs inside _team_quality_for_model().
_MLB_DEBUG_TEAM_QUALITY = os.environ.get("MLB_DEBUG_TEAM_QUALITY", "").strip().lower() in (
    "1",
    "true",
    "yes",
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=r".*urllib3 v2 only supports OpenSSL.*")
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.play_history import archive_value_plays
from strategies.strategies import american_to_decimal, kelly_fraction

ODDS_PATH = ROOT / "data" / "odds" / "live_mlb_odds.json"
WEATHER_PATH = ROOT / "data" / "cache" / "mlb_weather.json"
OUT_PATH = ROOT / "data" / "cache" / "mlb_value_plays.json"
CACHE_ARCHIVE_DIR = ROOT / "data" / "cache" / "mlb_archive"
DECISION_LOG_DIR = ROOT / "data" / "cache" / "decision_log"
DECISION_LOG_CSV = DECISION_LOG_DIR / "all_decisions.csv"
PLAY_HISTORY_DB_PATH = ROOT / "data" / "espn.db"
PITCHER_META_PATH = ROOT / "data" / "mlb" / "pitcher_stats_meta.json"
_SLATE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Pre-selection: if odds snapshot is older than this, re-fetch before choosing plays.
ODDS_MAX_AGE_SECONDS = 5 * 60
# Post-selection: warn when American odds moved by more than this many cents.
ODDS_MOVE_WARN_CENTS = 15.0

# Staking for archive rows — must match app.py `_mlb_dataframe_for_play_history` / Save Picks.
BANKROLL_FOR_STAKES = 1000.0
_KELLY_FRAC_FOR_ARCHIVE = 0.25
PITCHER_STATS_PATH = ROOT / "data" / "mlb" / "pitcher_stats.csv"
RECENT_FORM_PATH = ROOT / "data" / "mlb" / "recent_form.csv"
PARK_FACTORS_PATH = ROOT / "data" / "mlb" / "mlb_park_factors.json"

# Recent win% streak adjustment: added to diff_team as (home_bonus - away_bonus).
FORM_WIN_PCT_COEFF = 0.08

# Recent runs-allowed / game (from recent_form.csv, up to 7 games in window vs ~4.5 league avg).
RECENT_PITCH_RA_COEFF = 0.04
RECENT_PITCH_RA_TARGET = 4.50

# Totals model is uncalibrated as of May 2026; disable until recalibrated. Set True after recalibration is verified.
ENABLE_TOTALS = False

# Edge and probability filters (decimal edge = EV fraction, e.g. 0.05 = 5%).
MIN_EDGE_DECIMAL = 0.10  # minimum 10% edge to qualify as a play (raised 2026-08-12; see data/cache/calibration_log.md)
MAX_EDGE_DECIMAL = 0.17  # skip plays above this; prints FLAGGED_HIGH_EDGE
MIN_MODEL_PROB = 0.42  # skip picks below this win probability; prints SKIP_LOW_PROB
MIN_PITCHER_IP_FOR_PICK = 10.0  # Both starters must have >= this IP in pitcher_stats.csv

# Moneyline only: hard skip when the chosen side is this heavy or worse (more negative).
MAX_FAVORITE_ODDS = -160
MIN_FAVORITE_EDGE_DECIMAL = 0.10  # Added 2026-05-18: diagnostic showed favorites at 5-10% edge ran 3-9, -55.6% ROI across 12 picks. Model overconfident on small-edge favorites.

# Moneyline only: gradual edge shrink for moderate chalk (-160 exclusive through -150 inclusive).
JUICE_PENALTY_THRESHOLD = -150
JUICE_PENALTY_RATE = 0.003

# Pull model win prob toward two-way fair implied (after logistic + clamp, before edge).
PROB_SHRINK_TOWARD_MARKET = 0.15

# When a starter is missing from pitcher_stats.csv, use league-average rate stats and
# IP=50 → confidence 1.0 with early-season /50 scale → pitcher_weight ≈ 0.45 (not 0/100).
MISSING_PITCHER_STATS_ROW: dict[str, float] = {
    "fip": 4.25,
    "xfip": 4.25,
    "k9": 8.8,
    "bb9": 3.2,
    "innings_pitched": 50.0,
}

# Max pitcher share when both starters have 50+ IP (confidence 1.0). Below that,
# pitcher_weight = PITCH_MATCHUP_WEIGHT * min(home_conf, away_conf), team_weight = 1 - pitcher_weight.
PITCH_MATCHUP_WEIGHT = 0.45
# Softer than 0.58 so wide diff_team (+ larger RD cap) does not pin every mismatch at 0.30/0.70.
LOGISTIC_K = 0.45
HOME_WIN_PROB_MIN = 0.30
HOME_WIN_PROB_MAX = 0.70
DIFF_TEAM_CLAMP = 2.0
RUN_DIFFERENTIAL_CAP = 500.0

# Always emit _team_quality_for_model-style stderr lines for these slates (away, home).
_TEAM_QUALITY_MATCHUP_DEBUG: frozenset[tuple[str, str]] = frozenset(
    {
        ("Colorado Rockies", "Toronto Blue Jays"),
        ("Cleveland Guardians", "Los Angeles Dodgers"),
    }
)

def _load_park_factors() -> dict[str, float]:
    """
    Load mlb_park_factors.json → {team_name: runs_factor_float}.
    Returns runs / 100.0 so 1.0 = neutral; missing teams default to 1.0.
    """
    if not PARK_FACTORS_PATH.exists():
        print(
            f"MLB predict: park factors not found at {PARK_FACTORS_PATH} — using neutral 1.0 for all teams.",
            file=sys.stderr,
            flush=True,
        )
        return {}
    try:
        with open(PARK_FACTORS_PATH, encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception as exc:
        print(f"MLB predict: could not read park factors: {exc} — using neutral 1.0.", file=sys.stderr)
        return {}
    out: dict[str, float] = {}
    for team, data in raw.items():
        if team.startswith("_"):
            continue
        try:
            out[team] = float(data["runs"]) / 100.0
        except (KeyError, TypeError, ValueError):
            out[team] = 1.0
    return out


PARK_FACTORS: dict[str, float] = _load_park_factors()


def _park_mult(home_team_raw: str) -> float:
    """
    Return the runs park factor multiplier for the home team's park.
    Falls back to any SCHEDULE_NAME_TO_STATS_NAME alias, then to 1.0.
    """
    v = PARK_FACTORS.get(home_team_raw)
    if v is not None:
        return v
    full = SCHEDULE_NAME_TO_STATS_NAME.get(home_team_raw)
    if full:
        v = PARK_FACTORS.get(full)
        if v is not None:
            return v
    return 1.0


# Schedule/API sometimes uses a short nickname; CSV uses full MLB Stats API team_name.
SCHEDULE_NAME_TO_STATS_NAME: dict[str, str] = {
    "Athletics": "Oakland Athletics",
    "Angels": "Los Angeles Angels",
    "Dodgers": "Los Angeles Dodgers",
    "Cubs": "Chicago Cubs",
    "White Sox": "Chicago White Sox",
    "Mets": "New York Mets",
    "Yankees": "New York Yankees",
    "Red Sox": "Boston Red Sox",
    "Blue Jays": "Toronto Blue Jays",
    "Guardians": "Cleveland Guardians",
    "Rays": "Tampa Bay Rays",
}


def _card_date_iso(blob: dict) -> str:
    gde = str(blob.get("games_date_et") or "").strip()
    if gde:
        return gde
    return datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def _slate_date_iso_for_archive(blob: dict) -> str:
    """Align with scripts/fetch_mlb_odds._slate_date_iso_for_archive — YYYY-MM-DD filename key."""
    raw = str(blob.get("games_date_et") or "").strip()
    if raw and _SLATE_DATE_RE.fullmatch(raw):
        return raw
    return datetime.now(ZoneInfo("America/New_York")).date().isoformat()


def _archive_mlb_value_plays_json(slate_iso: str, plays: list) -> None:
    """Copy live JSON to data/cache/mlb_archive/YYYY-MM-DD.json when there is ≥1 play."""
    if len(plays) < 1:
        return
    CACHE_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_ARCHIVE_DIR / f"{slate_iso}.json"
    shutil.copy2(OUT_PATH, dest)
    print(f"Archived picks → data/cache/mlb_archive/{slate_iso}.json", flush=True)


DECISION_LOG_COLUMNS = (
    "game_date",
    "run_timestamp",
    "run_sequence",
    "is_latest_run",
    "event_id",
    "away_team",
    "home_team",
    "away_moneyline",
    "home_moneyline",
    "away_pitcher",
    "home_pitcher",
    "away_pitcher_id",
    "home_pitcher_id",
    "away_pitcher_fip",
    "home_pitcher_fip",
    "away_pitcher_xfip",
    "home_pitcher_xfip",
    "away_pitcher_ip",
    "home_pitcher_ip",
    "away_pitcher_source",
    "home_pitcher_source",
    "away_team_recent_win_pct",
    "home_team_recent_win_pct",
    "away_team_form_bonus",
    "home_team_form_bonus",
    "away_recent_ra_avg",
    "home_recent_ra_avg",
    "away_pitch_adj",
    "home_pitch_adj",
    "park_factor",
    "weather_data_present",
    "raw_model_prob_home",
    "p_home",
    "fair_home_prob",
    "edge_h",
    "edge_a",
    "pick_team",
    "pick_odds",
    "pick_edge",
    "odds_american",
    "odds_american_fresh",
    "edge",
    "edge_at_fresh_odds",
    "qualifies_at_fresh",
    "odds_moved",
    "odds_captured_at",
    "pitchers_captured_at",
    "verdict",
    "verdict_detail",
)


def _pitcher_source_from_row(row, used_default: bool) -> str:
    if used_default:
        return "default"
    season = row.get("season") if row is not None else None
    if season is None or (isinstance(season, float) and season != season):
        return "default"
    s = str(season).strip()
    return s if s else "default"


def _pitcher_log_side(row, used_default: bool) -> dict[str, object]:
    rates = _starter_pitcher_rates(row)
    pid = None
    if not used_default and row is not None:
        try:
            pv = row.get("player_id")
            if pv is not None and str(pv).strip() not in ("", "nan"):
                pid = int(float(pv))
        except (TypeError, ValueError):
            pid = None
    return {
        "pitcher_id": pid,
        "pitcher_fip": float(rates["blended"]),
        "pitcher_xfip": float(rates["xfip"]),
        "pitcher_ip": float(rates["ip"]),
        "pitcher_source": _pitcher_source_from_row(row, used_default),
    }


def _build_decision_row(
    *,
    run_timestamp: str,
    game_date: str,
    event_id: str,
    away_team: str,
    home_team: str,
    away_moneyline: float | None,
    home_moneyline: float | None,
    away_pitcher: str,
    home_pitcher: str,
    away_pitcher_id: int | None,
    home_pitcher_id: int | None,
    away_pitcher_fip: float | None,
    home_pitcher_fip: float | None,
    away_pitcher_xfip: float | None,
    home_pitcher_xfip: float | None,
    away_pitcher_ip: float | None,
    home_pitcher_ip: float | None,
    away_pitcher_source: str,
    home_pitcher_source: str,
    away_team_recent_win_pct: float | None,
    home_team_recent_win_pct: float | None,
    away_team_form_bonus: float | None,
    home_team_form_bonus: float | None,
    away_recent_ra_avg: float | None,
    home_recent_ra_avg: float | None,
    away_pitch_adj: float | None,
    home_pitch_adj: float | None,
    park_factor: float | None,
    weather_data_present: bool,
    raw_model_prob_home: float | None,
    p_home: float | None,
    fair_home_prob: float | None,
    edge_h: float | None,
    edge_a: float | None,
    pick_team: str,
    pick_odds: float | None,
    pick_edge: float | None,
    verdict: str,
    verdict_detail: str,
    odds_american: float | None = None,
    odds_american_fresh: float | None = None,
    edge: float | None = None,
    edge_at_fresh_odds: float | None = None,
    qualifies_at_fresh: bool | None = None,
    odds_moved: bool = False,
    odds_captured_at: str | None = None,
    pitchers_captured_at: str | None = None,
) -> dict:
    return {
        "run_timestamp": run_timestamp,
        "game_date": game_date,
        "event_id": event_id,
        "away_team": away_team,
        "home_team": home_team,
        "away_moneyline": away_moneyline,
        "home_moneyline": home_moneyline,
        "away_pitcher": away_pitcher,
        "home_pitcher": home_pitcher,
        "away_pitcher_id": away_pitcher_id,
        "home_pitcher_id": home_pitcher_id,
        "away_pitcher_fip": away_pitcher_fip,
        "home_pitcher_fip": home_pitcher_fip,
        "away_pitcher_xfip": away_pitcher_xfip,
        "home_pitcher_xfip": home_pitcher_xfip,
        "away_pitcher_ip": away_pitcher_ip,
        "home_pitcher_ip": home_pitcher_ip,
        "away_pitcher_source": away_pitcher_source,
        "home_pitcher_source": home_pitcher_source,
        "away_team_recent_win_pct": away_team_recent_win_pct,
        "home_team_recent_win_pct": home_team_recent_win_pct,
        "away_team_form_bonus": away_team_form_bonus,
        "home_team_form_bonus": home_team_form_bonus,
        "away_recent_ra_avg": away_recent_ra_avg,
        "home_recent_ra_avg": home_recent_ra_avg,
        "away_pitch_adj": away_pitch_adj,
        "home_pitch_adj": home_pitch_adj,
        "park_factor": park_factor,
        "weather_data_present": weather_data_present,
        "raw_model_prob_home": raw_model_prob_home,
        "p_home": p_home,
        "fair_home_prob": fair_home_prob,
        "edge_h": edge_h,
        "edge_a": edge_a,
        "pick_team": pick_team,
        "pick_odds": pick_odds,
        "pick_edge": pick_edge,
        "odds_american": odds_american if odds_american is not None else pick_odds,
        "odds_american_fresh": odds_american_fresh,
        "edge": edge if edge is not None else pick_edge,
        "edge_at_fresh_odds": edge_at_fresh_odds,
        "qualifies_at_fresh": qualifies_at_fresh,
        "odds_moved": odds_moved,
        "odds_captured_at": odds_captured_at,
        "pitchers_captured_at": pitchers_captured_at,
        "verdict": verdict,
        "verdict_detail": verdict_detail,
    }


def _decision_row_csv_values(row: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for col in DECISION_LOG_COLUMNS:
        val = row.get(col)
        if val is None:
            out[col] = ""
        elif isinstance(val, bool):
            out[col] = "true" if val else "false"
        else:
            out[col] = str(val)
    return out


def _write_decision_log(decision_rows: list[dict], game_date: str) -> tuple[int, Path]:
    """
    Append one immutable decision run.

    Natural key: (game_date, run_timestamp, event_id). Pre-fix rows are retained
    as sequence 1; they contain only the final run that survived the old writer.
    """
    if not decision_rows:
        raise ValueError("decision_rows cannot be empty")
    DECISION_LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_timestamps = {
        str(row.get("run_timestamp", "")).strip()
        for row in decision_rows
        if str(row.get("run_timestamp", "")).strip()
    }
    if len(run_timestamps) != 1:
        raise ValueError("decision_rows must contain exactly one run_timestamp")
    run_timestamp = next(iter(run_timestamps))

    existing: list[dict[str, str]] = []
    fieldnames: list[str] = list(DECISION_LOG_COLUMNS)
    if DECISION_LOG_CSV.is_file():
        with open(DECISION_LOG_CSV, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for name in reader.fieldnames or []:
                if name not in fieldnames:
                    fieldnames.append(name)
            for old in reader:
                existing.append({c: old.get(c, "") for c in fieldnames})

    sequences_by_date: dict[str, dict[str, int]] = {}
    for old in existing:
        old_date = str(old.get("game_date", "")).strip()
        old_ts = str(old.get("run_timestamp", "")).strip()
        by_timestamp = sequences_by_date.setdefault(old_date, {})
        try:
            old_sequence = int(str(old.get("run_sequence", "")).strip())
        except ValueError:
            old_sequence = 0
        if old_ts and old_ts not in by_timestamp:
            by_timestamp[old_ts] = old_sequence or (len(by_timestamp) + 1)
        old["run_sequence"] = str(by_timestamp.get(old_ts, old_sequence or 1))
        if not str(old.get("is_latest_run", "")).strip():
            old["is_latest_run"] = "true"

    date_sequences = sequences_by_date.setdefault(game_date, {})
    if run_timestamp in date_sequences:
        run_sequence = date_sequences[run_timestamp]
    else:
        run_sequence = max(date_sequences.values(), default=0) + 1
        date_sequences[run_timestamp] = run_sequence

    existing_keys = {
        (
            str(row.get("game_date", "")).strip(),
            str(row.get("run_timestamp", "")).strip(),
            str(row.get("event_id", "")).strip(),
        )
        for row in existing
    }
    new_rows: list[dict[str, str]] = []
    for row in decision_rows:
        enriched = dict(row)
        enriched["run_sequence"] = run_sequence
        enriched["is_latest_run"] = True
        csv_row = _decision_row_csv_values(enriched)
        key = (game_date, run_timestamp, str(csv_row.get("event_id", "")).strip())
        if key not in existing_keys:
            new_rows.append({c: csv_row.get(c, "") for c in fieldnames})
            existing_keys.add(key)

    if new_rows:
        for old in existing:
            if str(old.get("game_date", "")).strip() == game_date:
                old["is_latest_run"] = (
                    "true"
                    if str(old.get("run_timestamp", "")).strip() == run_timestamp
                    else "false"
                )

    csv_tmp = DECISION_LOG_CSV.with_suffix(".csv.tmp")
    with open(csv_tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerows(new_rows)
    os.replace(csv_tmp, DECISION_LOG_CSV)

    safe_timestamp = re.sub(r"[^0-9A-Za-z]+", "", run_timestamp)
    json_path = DECISION_LOG_DIR / (
        f"{game_date}_run-{run_sequence:03d}_{safe_timestamp}.json"
    )
    if not json_path.exists():
        json_rows = []
        for row in decision_rows:
            enriched = dict(row)
            enriched["run_sequence"] = run_sequence
            enriched["is_latest_run"] = True
            json_rows.append(enriched)
        with open(json_path, "x", encoding="utf-8") as fh:
            json.dump(json_rows, fh, indent=2)
    return run_sequence, json_path


def _decision_log_base_kwargs(
    *,
    run_timestamp: str,
    game_date: str,
    g: dict,
    away: str,
    home: str,
    home_odds_am: float | None,
    away_odds_am: float | None,
    wx: Optional[dict],
    hp_row,
    hp_default: bool,
    ap_row,
    ap_default: bool,
    bonus_h: float,
    bonus_a: float,
    rwp_h: float | None,
    rwp_a: float | None,
    pitch_h: float,
    pitch_a: float,
    raa_h: float | None,
    raa_a: float | None,
    p_home_model: float | None,
    game_park_mult: float | None,
    p_home: float | None,
    fair_home: float | None,
    edge_h: float | None,
    edge_a: float | None,
    pick: str,
    odds_used: float | None,
    pick_edge: float | None,
) -> dict:
    away_p = _pitcher_log_side(ap_row, ap_default)
    home_p = _pitcher_log_side(hp_row, hp_default)
    weather_ok = bool(wx and wx.get("temp_f") is not None)
    return dict(
        run_timestamp=run_timestamp,
        game_date=game_date,
        event_id=str(g.get("event_id") or ""),
        away_team=away,
        home_team=home,
        away_moneyline=away_odds_am,
        home_moneyline=home_odds_am,
        away_pitcher=str(g.get("away_pitcher") or ""),
        home_pitcher=str(g.get("home_pitcher") or ""),
        away_pitcher_id=away_p["pitcher_id"],
        home_pitcher_id=home_p["pitcher_id"],
        away_pitcher_fip=away_p["pitcher_fip"],
        home_pitcher_fip=home_p["pitcher_fip"],
        away_pitcher_xfip=away_p["pitcher_xfip"],
        home_pitcher_xfip=home_p["pitcher_xfip"],
        away_pitcher_ip=away_p["pitcher_ip"],
        home_pitcher_ip=home_p["pitcher_ip"],
        away_pitcher_source=str(away_p["pitcher_source"]),
        home_pitcher_source=str(home_p["pitcher_source"]),
        away_team_recent_win_pct=rwp_a,
        home_team_recent_win_pct=rwp_h,
        away_team_form_bonus=bonus_a,
        home_team_form_bonus=bonus_h,
        away_recent_ra_avg=raa_a,
        home_recent_ra_avg=raa_h,
        away_pitch_adj=pitch_a,
        home_pitch_adj=pitch_h,
        park_factor=game_park_mult,
        weather_data_present=weather_ok,
        raw_model_prob_home=p_home_model,
        p_home=p_home,
        fair_home_prob=fair_home,
        edge_h=edge_h,
        edge_a=edge_a,
        pick_team=pick,
        pick_odds=odds_used,
        pick_edge=pick_edge,
    )


def _juice_penalized_edge(edge: float, odds_am: float) -> float:
    """
    For odds in (-160, -150] (more negative than -150 but not past MAX_FAVORITE_ODDS), scale edge down:
    edge *= (1 - rate * (|odds| - 150)). -150 unchanged; -159 gets a small haircut.
    Odds past -160 are handled by a hard skip in main(); odds weaker than -150 are unchanged.
    """
    if odds_am > JUICE_PENALTY_THRESHOLD:
        return edge
    if odds_am <= MAX_FAVORITE_ODDS:
        return edge
    factor = 1.0 - JUICE_PENALTY_RATE * (abs(float(odds_am)) - 150.0)
    return edge * max(0.0, factor)


def _load_pitchers_captured_at() -> str | None:
    if not PITCHER_META_PATH.exists():
        return None
    try:
        with open(PITCHER_META_PATH, encoding="utf-8") as fh:
            meta = json.load(fh)
        if isinstance(meta, dict):
            raw = meta.get("pitchers_captured_at")
            return str(raw).strip() if raw else None
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return None


def _parse_iso_z(ts: str | None) -> datetime | None:
    if not ts:
        return None
    s = str(ts).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def _odds_age_seconds(blob: dict) -> float | None:
    """Age of odds snapshot in seconds, or None if unknown."""
    ts = _parse_iso_z(blob.get("odds_captured_at") or blob.get("fetched_at_utc"))
    if ts is None:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - ts.astimezone(timezone.utc)).total_seconds())


def _load_fetch_mlb_odds_module():
    """Load scripts/fetch_mlb_odds.py without requiring scripts/ to be a package."""
    import importlib.util

    path = ROOT / "scripts" / "archive" / "mlb" / "fetch_mlb_odds.py"
    spec = importlib.util.spec_from_file_location("fetch_mlb_odds", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_fresh_odds_blob(blob: dict) -> dict:
    """
    If live odds are older than ODDS_MAX_AGE_SECONDS (or missing capture stamp),
    re-call The Odds API via fetch_mlb_odds.refresh_live_odds and reload.
    """
    age = _odds_age_seconds(blob)
    if age is not None and age <= ODDS_MAX_AGE_SECONDS:
        print(
            f"MLB predict: odds snapshot age={age:.0f}s (<= {ODDS_MAX_AGE_SECONDS}s) — using live file.",
            flush=True,
        )
        return blob

    reason = "missing odds_captured_at/fetched_at_utc" if age is None else f"age={age:.0f}s > {ODDS_MAX_AGE_SECONDS}s"
    print(
        f"MLB predict: odds stale ({reason}) — refreshing via The Odds API before selection.",
        flush=True,
    )
    fodds = _load_fetch_mlb_odds_module()
    try:
        return fodds.refresh_live_odds()
    except fodds.OddsApiError as exc:
        print(f"MLB predict: fresh odds fetch failed: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


def _crossed_even_money(old: float, new: float) -> bool:
    """True when American odds flip dog <-> favorite (sign change across even)."""
    return (old > 0 and new < 0) or (old < 0 and new > 0)


def _stamp_decision_freshness_defaults(
    decision_rows: list[dict],
    *,
    odds_captured_at: str | None,
    pitchers_captured_at: str | None,
) -> None:
    """Ensure every decision row has freshness columns (null fresh fields for skips)."""
    for row in decision_rows:
        if row.get("odds_american") is None:
            row["odds_american"] = row.get("pick_odds")
        if row.get("edge") is None:
            row["edge"] = row.get("pick_edge")
        row.setdefault("odds_american_fresh", None)
        row.setdefault("edge_at_fresh_odds", None)
        row.setdefault("qualifies_at_fresh", None)
        row["odds_moved"] = bool(row.get("odds_moved", False))
        row["odds_captured_at"] = odds_captured_at
        row["pitchers_captured_at"] = pitchers_captured_at


def _recheck_plays_at_fresh_odds(
    plays: list[dict],
    decision_rows: list[dict],
    *,
    value_summary_moneyline,
) -> None:
    """
    Re-pull current consensus moneylines and recompute edge for each moneyline play.
    Mutates plays and matching PLAYED decision rows in place.
    """
    ml_plays = [p for p in plays if str(p.get("market", "")).strip().lower() == "moneyline"]
    if not ml_plays:
        return

    fodds = _load_fetch_mlb_odds_module()
    try:
        odds_lookup, _, remaining, used = fodds.fetch_odds_from_api(fodds._read_odds_api_key())
    except fodds.OddsApiError as exc:
        print(
            f"WARNING: ODDS_FRESHNESS_RECHECK failed — could not re-pull odds: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return

    print(
        f"MLB predict: post-selection odds recheck "
        f"(credits used={used} remaining={remaining}, plays={len(ml_plays)}).",
        flush=True,
    )

    played_by_event: dict[str, dict] = {}
    for row in decision_rows:
        if str(row.get("verdict") or "") == "PLAYED":
            played_by_event[str(row.get("event_id") or "")] = row

    for play in ml_plays:
        away = str(play.get("away_team") or "").strip()
        home = str(play.get("home_team") or "").strip()
        selection = str(play.get("selection") or "").strip()
        old_odds = float(play.get("odds_american"))
        model_p = float(play.get("model_prob"))
        old_edge = float(play.get("edge"))
        game_start = fodds._parse_iso_utc(play.get("commence_time"))

        candidates = odds_lookup.get((fodds._norm_team(away), fodds._norm_team(home))) or []
        ml_data = fodds.select_odds_candidate(
            candidates,
            game_start,
            away=away,
            home=home,
            log=False,
        )
        if not ml_data:
            print(
                f"WARNING: ODDS_FRESHNESS_RECHECK no time-matched event for {away} @ {home}",
                flush=True,
            )
            play["odds_american_fresh"] = None
            play["edge_at_fresh_odds"] = None
            play["qualifies_at_fresh"] = False
            play["odds_moved"] = False
            continue

        fresh_home = ml_data.get("home_ml")
        fresh_away = ml_data.get("away_ml")
        if selection == home:
            fresh_sel = fresh_home
            fresh_other = fresh_away
        elif selection == away:
            fresh_sel = fresh_away
            fresh_other = fresh_home
        else:
            fresh_sel = None
            fresh_other = None

        if fresh_sel is None or fresh_other is None:
            print(
                f"WARNING: ODDS_FRESHNESS_RECHECK missing ML for {away} @ {home} "
                f"(selection={selection})",
                flush=True,
            )
            play["odds_american_fresh"] = None
            play["edge_at_fresh_odds"] = None
            play["qualifies_at_fresh"] = False
            play["odds_moved"] = False
            continue

        fresh_sel_f = float(fresh_sel)
        fresh_other_f = float(fresh_other)
        summ = value_summary_moneyline(model_p, fresh_sel_f, fresh_other_f)
        fresh_edge = _juice_penalized_edge(float(summ["edge"]), fresh_sel_f)

        moved = abs(fresh_sel_f - old_odds) > 1e-9
        side_flip = _crossed_even_money(old_odds, fresh_sel_f)
        edge_sign_flip = (old_edge > 0 and fresh_edge < 0) or (old_edge < 0 and fresh_edge > 0)
        qualifies = (
            fresh_edge >= MIN_EDGE_DECIMAL
            and not side_flip
            and not edge_sign_flip
        )

        play["odds_american_fresh"] = fresh_sel_f
        play["edge_at_fresh_odds"] = float(fresh_edge)
        play["qualifies_at_fresh"] = bool(qualifies)
        play["odds_moved"] = bool(moved)

        warn = (
            not qualifies
            or abs(fresh_sel_f - old_odds) > ODDS_MOVE_WARN_CENTS
            or side_flip
        )
        if warn:
            print(
                f"WARNING: ODDS_MOVED {away} @ {home} | pick={selection} | "
                f"old_line={old_odds:.0f} new_line={fresh_sel_f:.0f} | "
                f"old_edge={old_edge:.4f} new_edge={fresh_edge:.4f} | "
                f"qualifies_at_fresh={qualifies}",
                flush=True,
            )

        drow = played_by_event.get(str(play.get("event_id") or ""))
        if drow is not None:
            drow["odds_american"] = old_odds
            drow["odds_american_fresh"] = fresh_sel_f
            drow["edge"] = old_edge
            drow["edge_at_fresh_odds"] = float(fresh_edge)
            drow["qualifies_at_fresh"] = bool(qualifies)
            drow["odds_moved"] = bool(moved)


def _american_to_float(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v > 0 and v < 100:
        return None
    if v < 0 and v > -100:
        return None
    return v


def _load_recent_form_by_team_id() -> dict[int, dict]:
    """recent_form.csv keyed by team_id; empty if missing or unreadable."""
    if not RECENT_FORM_PATH.exists():
        return {}
    try:
        import pandas as pd

        df = pd.read_csv(RECENT_FORM_PATH)
    except Exception as exc:
        print(f"MLB predict: could not read recent_form.csv: {exc} — no form adjustment.", file=sys.stderr)
        return {}
    if df.empty or "team_id" not in df.columns:
        return {}
    out: dict[int, dict] = {}
    for _, row in df.iterrows():
        try:
            tid = int(row["team_id"])
        except (TypeError, ValueError):
            continue
        out[tid] = row.to_dict()
    return out


def _form_bonus_from_row(stats_row, form_by_team_id: dict[int, dict]) -> tuple[float, float | None]:
    """
    form_bonus = FORM_WIN_PCT_COEFF * (recent_win_pct - 0.5). Returns (bonus, recent_win_pct or None).
    """
    if not form_by_team_id or stats_row is None:
        return 0.0, None
    try:
        tid = int(stats_row.get("team_id"))
    except (TypeError, ValueError):
        return 0.0, None
    rec = form_by_team_id.get(tid)
    if not rec:
        return 0.0, None
    try:
        rwp = float(rec.get("recent_win_pct", 0.5))
    except (TypeError, ValueError):
        return 0.0, None
    if rwp != rwp:  # NaN
        return 0.0, None
    bonus = FORM_WIN_PCT_COEFF * (rwp - 0.5)
    return bonus, rwp


def _recent_pitch_adj_from_row(stats_row, form_by_team_id: dict[int, dict]) -> tuple[float, float | None]:
    """
    recent_pitch_adj = RECENT_PITCH_RA_COEFF * (RECENT_PITCH_RA_TARGET - recent_ra_avg).
    recent_ra_avg is mean runs allowed per game over the sample in recent_form (up to 7 games).
    Returns (adj, recent_ra_avg or None).
    """
    if not form_by_team_id or stats_row is None:
        return 0.0, None
    try:
        tid = int(stats_row.get("team_id"))
    except (TypeError, ValueError):
        return 0.0, None
    rec = form_by_team_id.get(tid)
    if not rec:
        return 0.0, None
    try:
        ra_avg = float(rec.get("recent_ra_avg"))
    except (TypeError, ValueError):
        return 0.0, None
    if ra_avg != ra_avg:  # NaN
        return 0.0, None
    adj = RECENT_PITCH_RA_COEFF * (RECENT_PITCH_RA_TARGET - ra_avg)
    return adj, ra_avg


def _find_team_row(stats_df, raw_name: str):
    """Return one stats row for this team name, or None."""
    from engine.mlb_engine import normalize_mlb_team_name_for_join

    if stats_df is None or stats_df.empty or "team_name" not in stats_df.columns:
        return None
    norm = normalize_mlb_team_name_for_join(raw_name)
    if not norm:
        return None
    full = SCHEDULE_NAME_TO_STATS_NAME.get(norm, norm)
    m = stats_df[stats_df["team_name"].astype(str).str.strip() == full]
    if len(m) == 1:
        return m.iloc[0]
    m = stats_df[stats_df["team_name"].astype(str).str.strip() == norm]
    if len(m) == 1:
        return m.iloc[0]
    suf = stats_df[stats_df["team_name"].astype(str).str.endswith(" " + norm, na=False)]
    if len(suf) == 1:
        return suf.iloc[0]
    return None


def _team_strength(row) -> float:
    """Higher = better team (rough heuristic from era / woba)."""
    try:
        era = float(row.get("era"))
    except (TypeError, ValueError):
        era = float("nan")
    try:
        woba = float(row.get("woba"))
    except (TypeError, ValueError):
        woba = float("nan")
    if era != era:  # NaN
        era = 4.2
    if woba != woba:
        woba = 0.305
    era = min(max(era, 2.8), 6.5)
    woba = min(max(woba, 0.26), 0.38)
    return (4.2 - era) * 0.28 + (woba - 0.305) * 42.0


def _team_strength_with_bullpen(row) -> float:
    """Team strength including bullpen ERA (lower bullpen ERA = better)."""
    base = _team_strength(row)
    try:
        bpen = float(row.get("bullpen_era"))
    except (TypeError, ValueError):
        bpen = float("nan")
    if bpen != bpen:
        bpen = 4.2
    bpen = min(max(bpen, 2.5), 6.0)
    pen_adj = (4.2 - bpen) * 0.12
    return base + pen_adj


def _team_quality_components(row):
    """
    Same math as _team_quality_for_model; returns values used for debug lines.
    (final_quality, win_pct_used, run_diff_used, core_strength, mult, team_name, rs_bonus)
    """
    core = _team_strength_with_bullpen(row)
    try:
        wp = float(row.get("win_pct"))
    except (TypeError, ValueError):
        wp = float("nan")
    if wp != wp:
        wp = 0.5
    wp = min(max(wp, 0.265), 0.70)
    # Center at wp=0.5 → 1.0×; spread vs old (0.70+0.60·wp) is doubled (~0.72–1.24 at clamp).
    mult = 1.0 + 1.2 * (wp - 0.5)

    try:
        rd = float(row.get("run_differential"))
    except (TypeError, ValueError):
        rd = float("nan")
    if rd != rd:
        rd = 0.0
    rd = max(-RUN_DIFFERENTIAL_CAP, min(RUN_DIFFERENTIAL_CAP, rd))
    rd_bump = rd / 750.0

    try:
        rspg = float(row.get("runs_scored_per_game"))
    except (TypeError, ValueError):
        rspg = float("nan")
    if rspg != rspg:
        rspg = 4.5
    rs_bonus = (rspg - 4.5) * 0.15

    final_quality = (core + rd_bump + rs_bonus) * mult
    tname = row.get("team_name") if row is not None else None
    return final_quality, wp, rd, core, mult, tname, rs_bonus


def _team_quality_for_model(row) -> float:
    """
    Team signal for win prob: core run prevention/offense + bullpen, run-differential bump,
    runs-per-game bonus (vs ~league-average 4.5), scaled by win percentage.
    """
    final_quality, wp, rd, core, mult, tname, rs_bonus = _team_quality_components(row)
    if _MLB_DEBUG_TEAM_QUALITY:
        print(
            "[MLB debug _team_quality_for_model] "
            f"team_name={tname!r} win_pct={wp:.6f} run_differential={rd:.2f} "
            f"core_strength={core:.6f} rs_bonus={rs_bonus:.6f} mult={mult:.6f} final_quality={final_quality:.6f}",
            file=sys.stderr,
            flush=True,
        )
    return final_quality


def _find_pitcher_row(pitcher_df, raw_name: str | None):
    """Match probable starter string to pitcher_stats.csv row (odds_name column)."""
    if pitcher_df is None or pitcher_df.empty or not raw_name:
        return None
    if "odds_name" not in pitcher_df.columns:
        return None
    key = " ".join(str(raw_name).split()).strip()
    if not key:
        return None
    m = pitcher_df[pitcher_df["odds_name"].astype(str).str.strip() == key]
    if len(m) == 1:
        return m.iloc[0]
    return None


def _starter_innings(row) -> float:
    """Innings pitched from pitcher_stats row; 0 if unknown (low confidence)."""
    if row is None:
        return 0.0
    try:
        v = float(row.get("innings_pitched"))
    except (TypeError, ValueError):
        return 0.0
    if v != v:
        return 0.0
    return max(0.0, v)


def _pitcher_confidence(innings_pitched: float) -> float:
    """
    min(1.0, IP/50); 50+ IP → 1.0, 25 IP → 0.5.
    Denominator 50 is for April / early season; mid-May onward consider raising to 75 or 100
    when starters have accumulated more innings (change the literal in the return below).
    """
    return min(1.0, max(0.0, innings_pitched) / 50.0)


def _starter_pitcher_rates(row) -> dict[str, float]:
    """
    FIP/xFIP blend for pitcher run-prevention signal (used for matchup + totals).
    blended = 0.5 * fip + 0.5 * xfip after <30 IP regression of both toward 4.25.
    """
    dflt_fip, dflt_k9, dflt_bb9 = 4.25, 8.8, 3.2
    if row is None:
        return {
            "blended": dflt_fip,
            "k9": dflt_k9,
            "bb9": dflt_bb9,
            "fip": dflt_fip,
            "xfip": dflt_fip,
            "ip": 0.0,
        }

    def _g(key: str, d: float) -> float:
        try:
            v = float(row.get(key))
            if v != v:
                return d
            return v
        except (TypeError, ValueError):
            return d

    fip_v = _g("fip", dflt_fip)
    try:
        xv_raw = row.get("xfip")
        if xv_raw is None or (isinstance(xv_raw, float) and xv_raw != xv_raw):
            xfip_v = fip_v
        else:
            xfip_v = float(xv_raw)
    except (TypeError, ValueError):
        xfip_v = fip_v

    k9 = _g("k9", dflt_k9)
    bb9 = _g("bb9", dflt_bb9)
    ip = _starter_innings(row)

    if ip < 30:
        fip_v = 0.5 * fip_v + 0.5 * dflt_fip
        xfip_v = 0.5 * xfip_v + 0.5 * dflt_fip

    blended = 0.5 * fip_v + 0.5 * xfip_v
    blended = min(max(blended, 2.5), 6.0)
    k9 = min(max(k9, 5.0), 13.0)
    bb9 = min(max(bb9, 1.0), 6.5)
    return {
        "blended": blended,
        "k9": k9,
        "bb9": bb9,
        "fip": fip_v,
        "xfip": xfip_v,
        "ip": ip,
    }


def _starter_fip_k_bb(row) -> tuple[float, float, float]:
    """Returns (blended_fip, k9, bb9) for matchup and totals."""
    r = _starter_pitcher_rates(row)
    return (r["blended"], r["k9"], r["bb9"])


def _pitcher_blend_debug_line(display_name: str, row) -> None:
    """Stdout: FIP, xFIP (after IP regression), blended, IP."""
    nm = (display_name or "").strip() or "?"
    r = _starter_pitcher_rates(row)
    print(
        f"[PITCHER] {nm}: FIP={r['fip']:.2f}, xFIP={r['xfip']:.2f}, blended={r['blended']:.2f}, IP={r['ip']:.1f}",
        flush=True,
    )


def _pitcher_matchup_diff_home(home_pitcher_row, away_pitcher_row) -> float:
    """
    > 0 when home rotation matchup favors the home starter (lower blended FIP/xFIP / more Ks / fewer walks).
    """
    h_fip, h_k9, h_bb9 = _starter_fip_k_bb(home_pitcher_row)
    a_fip, a_k9, a_bb9 = _starter_fip_k_bb(away_pitcher_row)
    return (
        0.48 * (a_fip - h_fip)
        + 0.28 * ((h_k9 - a_k9) / 2.2)
        + 0.24 * (a_bb9 - h_bb9)
    )


TOTALS_SCALING_CONSTANT = 2.15
TOTALS_LEAGUE_AVG_FIP = 4.25
TOTALS_PITCHER_ADJ_WEIGHT = 0.15
# Early-season scoring suppression (cold weather, pitch limits, etc.); applied in April only.
APRIL_TOTALS_ADJUSTMENT = -0.3
TOTALS_DIFF_THRESHOLD = 0.5
TOTALS_LOGISTIC_SLOPE = 0.8


def _team_era(row) -> float:
    """Blended team ERA from team_stats.csv; defaults to 4.20 if missing."""
    try:
        v = float(row.get("era"))
        if v != v:
            return 4.20
        return min(max(v, 2.5), 7.0)
    except (TypeError, ValueError):
        return 4.20


def _load_mlb_weather_by_matchup() -> dict[str, dict]:
    """Return matchup key 'Away @ Home' -> weather dict from mlb_weather.json; empty if missing."""
    if not WEATHER_PATH.exists():
        return {}
    try:
        with open(WEATHER_PATH, encoding="utf-8") as fh:
            raw = json.load(fh)
        w = raw.get("weather")
        if isinstance(w, dict):
            return w
    except Exception:
        pass
    return {}


def _matchup_weather_key(away: str, home: str) -> str:
    return f"{away.strip()} @ {home.strip()}"


def _temp_adj_from_weather(wx: Optional[dict]) -> float:
    """temp_adj = 0.02 * ((temp_f - 72) / 30); cold suppresses offense signal for home acclimation."""
    if not wx:
        return 0.0
    tf = wx.get("temp_f")
    if tf is None:
        return 0.0
    try:
        t = float(tf)
    except (TypeError, ValueError):
        return 0.0
    return 0.02 * ((t - 72.0) / 30.0)


def _totals_wind_bonus_mph_deg(wind_speed_mph: float, wind_direction_deg: float) -> float:
    """
    Totals-only nudge when wind_speed_mph > 8.
    Out (carry): direction in [135, 225] deg. In: [315, 360] U [0, 45]. Else crosswind -> 0.
    """
    if wind_speed_mph <= 8.0:
        return 0.0
    try:
        d = float(wind_direction_deg) % 360.0
    except (TypeError, ValueError):
        return 0.0
    if 135.0 <= d <= 225.0:
        return 0.4
    if d >= 315.0 or d <= 45.0:
        return -0.4
    return 0.0


def _weather_debug_print(away: str, home: str, wx: Optional[dict]) -> None:
    if wx and wx.get("temp_f") is not None:
        try:
            tf = float(wx["temp_f"])
            ws = float(wx.get("wind_speed_mph") or 0.0)
            wd = int(wx.get("wind_direction_deg") or 0)
            pp = int(wx.get("precip_prob") or 0)
        except (TypeError, ValueError):
            print(f"[WEATHER] {away} @ {home}: (invalid weather fields)", flush=True)
            return
        print(
            f"[WEATHER] {away} @ {home}: {tf:.1f}°F, wind {ws:.1f}mph dir={wd}, precip={pp}%",
            flush=True,
        )
    else:
        print(f"[WEATHER] {away} @ {home}: (no data)", flush=True)


def _predict_total(
    home_team_row,
    away_team_row,
    home_pitcher_row,
    away_pitcher_row,
    park_mult: float,
    wind_bonus: float = 0.0,
) -> float:
    """
    Predicted total runs for a game.
    Base: (home_era + away_era) * 0.5 * park_mult * TOTALS_SCALING_CONSTANT
    Adj: pitcher blended FIP/xFIP nudge (avg_blended - 4.25) * TOTALS_PITCHER_ADJ_WEIGHT.
    In April (month <= 4): APRIL_TOTALS_ADJUSTMENT applied to predicted total.
    """
    home_era = _team_era(home_team_row)
    away_era = _team_era(away_team_row)
    predicted = (home_era + away_era) * 0.5 * park_mult * TOTALS_SCALING_CONSTANT

    h_fip, _, _ = _starter_fip_k_bb(home_pitcher_row)
    a_fip, _, _ = _starter_fip_k_bb(away_pitcher_row)
    pitcher_adj = ((h_fip + a_fip) / 2.0 - TOTALS_LEAGUE_AVG_FIP) * TOTALS_PITCHER_ADJ_WEIGHT
    predicted += pitcher_adj

    if date.today().month <= 4:
        predicted += APRIL_TOTALS_ADJUSTMENT

    predicted += float(wind_bonus)
    return predicted


def _home_win_prob(
    home_team_row,
    away_team_row,
    home_pitcher_row,
    away_pitcher_row,
    home_team_name: str = "",
    form_diff: float = 0.0,
    recent_pitch_diff: float = 0.0,
    weather_temp_adj: float = 0.0,
) -> tuple[float, float]:
    """
    Returns (p_home, park_mult).
    Park factor is applied to the home team quality signal only (not pitcher side).
    form_diff = home form_bonus minus away form_bonus (recent win% streak).
    recent_pitch_diff = home minus away recent_pitch_adj (short-term runs allowed vs league avg).
    weather_temp_adj: add to home quality, subtract from away (home acclimation); from mlb_weather.json.
    All are folded into diff_team before logistic.
    """
    diff_pitch = _pitcher_matchup_diff_home(home_pitcher_row, away_pitcher_row)
    rh = _team_quality_for_model(home_team_row)
    ra = _team_quality_for_model(away_team_row)

    pm = _park_mult(home_team_name)
    rh *= 1.0 + 0.3 * (pm - 1.0)
    ta = float(weather_temp_adj)
    rh += ta
    ra -= ta

    diff_team = (rh - ra) + 0.02 + float(form_diff) + float(recent_pitch_diff)

    diff_pitch = max(-1.15, min(1.15, diff_pitch))
    diff_team = max(-DIFF_TEAM_CLAMP, min(DIFF_TEAM_CLAMP, diff_team))

    h_conf = _pitcher_confidence(_starter_innings(home_pitcher_row))
    a_conf = _pitcher_confidence(_starter_innings(away_pitcher_row))
    game_pitcher_conf = min(h_conf, a_conf)
    pitcher_w = PITCH_MATCHUP_WEIGHT * game_pitcher_conf
    team_w = 1.0 - pitcher_w
    combined = pitcher_w * diff_pitch + team_w * diff_team
    p = 1.0 / (1.0 + math.exp(-combined * LOGISTIC_K))
    return min(HOME_WIN_PROB_MAX, max(HOME_WIN_PROB_MIN, p)), pm


def _count_mlb_play_history_rows_for_date(db_path: Path, date_iso: str) -> int:
    """Rows already archived for this calendar date and MLB (any bet_type)."""
    if not db_path.is_file():
        return 0
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute(
            "SELECT COUNT(*) FROM play_history WHERE date_generated = ? AND sport = ?",
            (date_iso, "MLB"),
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _mlb_plays_dicts_to_archive_df(plays: list[dict]) -> "pd.DataFrame":
    """
    Same row shape as app.py `_mlb_dataframe_for_play_history` for `archive_value_plays`.
    Input must be the same dicts written to mlb_value_plays.json (moneyline / total only).
    """
    import pandas as pd

    if not plays:
        return pd.DataFrame()
    mlb_df = pd.DataFrame(plays)
    out_rows: list[dict] = []
    for _, r in mlb_df.iterrows():
        away = str(r.get("away_team", "")).strip()
        home = str(r.get("home_team", "")).strip()
        if not away or not home:
            continue
        sel = str(r.get("selection", "")).strip()
        market_raw = str(r.get("market", "")).strip().lower()
        point_val = None
        if market_raw in ("moneyline", "h2h"):
            market = "h2h"
        elif market_raw in ("spreads", "spread"):
            market = "spreads"
            for k in ("spread", "point", "spread_line"):
                v = r.get(k)
                if v is not None and pd.notna(v):
                    try:
                        point_val = float(v)
                        break
                    except (TypeError, ValueError):
                        pass
        elif market_raw in ("totals", "total"):
            market = "totals"
            tl = r.get("total_line")
            if tl is not None and pd.notna(tl):
                try:
                    point_val = float(tl)
                except (TypeError, ValueError):
                    point_val = None
        else:
            market = "h2h"
        edge_dec = r.get("edge")
        if edge_dec is not None and pd.notna(edge_dec):
            try:
                val_pct = float(edge_dec) * 100.0
            except (TypeError, ValueError):
                val_pct = 0.0
        else:
            val_pct = 0.0
            ep = r.get("edge_pct")
            if ep is not None and pd.notna(ep):
                try:
                    fv = float(ep)
                    val_pct = fv if abs(fv) >= 1.0 else fv * 100.0
                except (TypeError, ValueError):
                    pass
        try:
            odds = float(r.get("odds_american", -110) or -110)
        except (TypeError, ValueError):
            odds = -110.0
        try:
            mp = float(r.get("model_prob", 0.5) or 0.5)
        except (TypeError, ValueError):
            mp = 0.5
        try:
            frac = kelly_fraction(odds, mp, fraction=_KELLY_FRAC_FOR_ARCHIVE)
            rec_stake = round(BANKROLL_FOR_STAKES * frac, 2)
        except (TypeError, ValueError):
            rec_stake = None
        parts: list[str] = []
        ap_a = str(r.get("away_pitcher", "")).strip()
        ap_h = str(r.get("home_pitcher", "")).strip()
        if ap_a or ap_h:
            parts.append(f"SP: {ap_a or 'TBD'} @ {ap_h or 'TBD'}")
        eid = r.get("event_id")
        if eid is not None and str(eid).strip():
            parts.append(f"event_id={eid}")
        reasoning = " · ".join(parts) if parts else None
        out_rows.append(
            {
                "League": "MLB",
                "Event": f"{away} @ {home}",
                "Selection": sel or "—",
                "Market": market,
                "Odds": odds,
                "Value (%)": max(0.0, min(99.0, val_pct)),
                "model_prob": mp,
                "home_team": home,
                "away_team": away,
                "commence_time": r.get("commence_time", ""),
                "point": point_val,
                "Recommended Stake": rec_stake,
                "confidence_tier": "Medium",
                "reasoning_summary": reasoning,
            }
        )
    return pd.DataFrame(out_rows)


def main() -> int:
    import pandas as pd

    from engine.mlb_engine import (
        DEFAULT_MLB_TEAM_STATS_CSV,
        implied_probability_fair_two_sided,
        load_live_mlb_odds,
        value_summary_moneyline,
    )

    if not ODDS_PATH.exists():
        print("Missing data/odds/live_mlb_odds.json — run scripts/fetch_mlb_odds.py first.", file=sys.stderr)
        return 1

    blob = load_live_mlb_odds(ODDS_PATH)
    blob = _ensure_fresh_odds_blob(blob)
    card_date = _card_date_iso(blob)
    odds_captured_at = (
        str(blob.get("odds_captured_at") or blob.get("fetched_at_utc") or "").strip() or None
    )
    pitchers_captured_at = _load_pitchers_captured_at()
    print(
        f"MLB predict: odds_captured_at={odds_captured_at} "
        f"pitchers_captured_at={pitchers_captured_at}",
        flush=True,
    )

    stats_path = DEFAULT_MLB_TEAM_STATS_CSV
    if not stats_path.exists():
        print(
            f"MLB predict: no team stats at {stats_path} — matched 0 games (run scripts/fetch_mlb_stats.py).",
            file=sys.stderr,
        )
        stats_df = pd.DataFrame()
    else:
        try:
            stats_df = pd.read_csv(stats_path)
            _need = (
                "team_name",
                "win_pct",
                "run_differential",
                "era",
                "woba",
                "bullpen_era",
            )
            _have = set(stats_df.columns.astype(str))
            _miss = [c for c in _need if c not in _have]
            print(
                "MLB predict: team_stats loaded with pandas.read_csv — "
                f"path={stats_path} rows={len(stats_df)} "
                f"columns_match={not _miss} missing={_miss if _miss else 'none'}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as e:
            print(f"MLB predict: failed to read team stats: {e} — matched 0 games.", file=sys.stderr)
            stats_df = pd.DataFrame()

    if PITCHER_STATS_PATH.exists():
        try:
            pitcher_df = pd.read_csv(PITCHER_STATS_PATH)
        except Exception as e:
            print(f"MLB predict: could not read pitcher_stats.csv: {e}", file=sys.stderr)
            pitcher_df = pd.DataFrame()
    else:
        pitcher_df = pd.DataFrame()

    form_by_team_id = _load_recent_form_by_team_id()
    if form_by_team_id:
        print(
            f"MLB predict: recent_form.csv loaded — {len(form_by_team_id)} team row(s).",
            file=sys.stderr,
            flush=True,
        )

    games = blob.get("games") or []
    weather_by_matchup = _load_mlb_weather_by_matchup()
    if weather_by_matchup:
        print(
            f"MLB predict: loaded weather for {len(weather_by_matchup)} matchup(s) from {WEATHER_PATH}.",
            file=sys.stderr,
            flush=True,
        )

    matched = 0
    plays: list[dict] = []
    decision_rows: list[dict] = []
    run_timestamp = datetime.now(ZoneInfo("UTC")).isoformat().replace("+00:00", "Z")
    game_date = _slate_date_iso_for_archive(blob)

    for g in games:
        if not isinstance(g, dict):
            continue
        home = str(g.get("home_team") or "").strip()
        away = str(g.get("away_team") or "").strip()
        wx = weather_by_matchup.get(_matchup_weather_key(away, home))
        _weather_debug_print(away, home, wx)

        ml = g.get("moneyline") or {}
        home_odds_am = _american_to_float(ml.get("home_odds"))
        away_odds_am = _american_to_float(ml.get("away_odds"))

        hr = _find_team_row(stats_df, home)
        ar = _find_team_row(stats_df, away)
        if hr is not None and ar is not None:
            matched += 1
            if (away, home) in _TEAM_QUALITY_MATCHUP_DEBUG:
                print(
                    f"[MLB matchup debug team_quality] {away} @ {home}",
                    file=sys.stderr,
                    flush=True,
                )
                for r in (ar, hr):
                    fq, wp, rd_u, core, mult, tname, rs_b = _team_quality_components(r)
                    print(
                        "[MLB debug _team_quality_for_model] "
                        f"team_name={tname!r} win_pct={wp:.6f} run_differential={rd_u:.2f} "
                        f"core_strength={core:.6f} rs_bonus={rs_b:.6f} mult={mult:.6f} final_quality={fq:.6f}",
                        file=sys.stderr,
                        flush=True,
                    )

        skip_parts: list[str] = []
        if hr is None:
            skip_parts.append(f"no_team_stats_row_home({home!r})")
        if ar is None:
            skip_parts.append(f"no_team_stats_row_away({away!r})")
        if home_odds_am is None:
            skip_parts.append("missing_or_invalid_home_moneyline")
        if away_odds_am is None:
            skip_parts.append("missing_or_invalid_away_moneyline")
        if skip_parts:
            detail = f"{away} @ {home} | SKIP (before model/edges): {'; '.join(skip_parts)}"
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    run_timestamp=run_timestamp,
                    game_date=game_date,
                    event_id=str(g.get("event_id") or ""),
                    away_team=away,
                    home_team=home,
                    away_moneyline=away_odds_am,
                    home_moneyline=home_odds_am,
                    away_pitcher=str(g.get("away_pitcher") or ""),
                    home_pitcher=str(g.get("home_pitcher") or ""),
                    away_pitcher_id=None,
                    home_pitcher_id=None,
                    away_pitcher_fip=None,
                    home_pitcher_fip=None,
                    away_pitcher_xfip=None,
                    home_pitcher_xfip=None,
                    away_pitcher_ip=None,
                    home_pitcher_ip=None,
                    away_pitcher_source="",
                    home_pitcher_source="",
                    away_team_recent_win_pct=None,
                    home_team_recent_win_pct=None,
                    away_team_form_bonus=None,
                    home_team_form_bonus=None,
                    away_recent_ra_avg=None,
                    home_recent_ra_avg=None,
                    away_pitch_adj=None,
                    home_pitch_adj=None,
                    park_factor=None,
                    weather_data_present=bool(wx and wx.get("temp_f") is not None),
                    raw_model_prob_home=None,
                    p_home=None,
                    fair_home_prob=None,
                    edge_h=None,
                    edge_a=None,
                    pick_team="",
                    pick_odds=None,
                    pick_edge=None,
                    verdict="SKIP_MISSING_DATA",
                    verdict_detail=detail,
                )
            )
            continue

        hp_row = _find_pitcher_row(pitcher_df, g.get("home_pitcher"))
        ap_row = _find_pitcher_row(pitcher_df, g.get("away_pitcher"))
        hp_default = hp_row is None
        ap_default = ap_row is None
        hp = hp_row if hp_row is not None else MISSING_PITCHER_STATS_ROW
        ap = ap_row if ap_row is not None else MISSING_PITCHER_STATS_ROW

        _pitcher_blend_debug_line(str(g.get("away_pitcher") or "away"), ap)
        _pitcher_blend_debug_line(str(g.get("home_pitcher") or "home"), hp)

        away_p_log = _pitcher_log_side(ap, ap_default)
        home_p_log = _pitcher_log_side(hp, hp_default)
        away_source = str(away_p_log["pitcher_source"])
        home_source = str(home_p_log["pitcher_source"])
        away_ip = float(away_p_log["pitcher_ip"])
        home_ip = float(home_p_log["pitcher_ip"])
        pitcher_data_bad = (
            away_source == "default"
            or home_source == "default"
            or away_ip < MIN_PITCHER_IP_FOR_PICK
            or home_ip < MIN_PITCHER_IP_FOR_PICK
        )
        if pitcher_data_bad:
            detail = (
                f"{away} @ {home} | SKIP_MISSING_PITCHER_DATA: "
                f"away_source={away_source}, away_ip={away_ip:.1f}, "
                f"home_source={home_source}, home_ip={home_ip:.1f}"
            )
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    run_timestamp=run_timestamp,
                    game_date=game_date,
                    event_id=str(g.get("event_id") or ""),
                    away_team=away,
                    home_team=home,
                    away_moneyline=away_odds_am,
                    home_moneyline=home_odds_am,
                    away_pitcher=str(g.get("away_pitcher") or ""),
                    home_pitcher=str(g.get("home_pitcher") or ""),
                    away_pitcher_id=away_p_log["pitcher_id"],
                    home_pitcher_id=home_p_log["pitcher_id"],
                    away_pitcher_fip=away_p_log["pitcher_fip"],
                    home_pitcher_fip=home_p_log["pitcher_fip"],
                    away_pitcher_xfip=away_p_log["pitcher_xfip"],
                    home_pitcher_xfip=home_p_log["pitcher_xfip"],
                    away_pitcher_ip=away_ip,
                    home_pitcher_ip=home_ip,
                    away_pitcher_source=away_source,
                    home_pitcher_source=home_source,
                    away_team_recent_win_pct=None,
                    home_team_recent_win_pct=None,
                    away_team_form_bonus=None,
                    home_team_form_bonus=None,
                    away_recent_ra_avg=None,
                    home_recent_ra_avg=None,
                    away_pitch_adj=None,
                    home_pitch_adj=None,
                    park_factor=None,
                    weather_data_present=bool(wx and wx.get("temp_f") is not None),
                    raw_model_prob_home=None,
                    p_home=None,
                    fair_home_prob=None,
                    edge_h=None,
                    edge_a=None,
                    pick_team="",
                    pick_odds=None,
                    pick_edge=None,
                    verdict="SKIP_MISSING_PITCHER_DATA",
                    verdict_detail=detail,
                )
            )
            continue

        bonus_h, rwp_h = _form_bonus_from_row(hr, form_by_team_id)
        bonus_a, rwp_a = _form_bonus_from_row(ar, form_by_team_id)
        pitch_h, raa_h = _recent_pitch_adj_from_row(hr, form_by_team_id)
        pitch_a, raa_a = _recent_pitch_adj_from_row(ar, form_by_team_id)
        for tlabel, b, rwp in ((home, bonus_h, rwp_h), (away, bonus_a, rwp_a)):
            if b != 0.0 and rwp is not None:
                print(
                    f"[FORM] {tlabel}: recent_win_pct={rwp:.3f} form_bonus={b:+.3f}",
                    flush=True,
                )
        for tlabel, adj, raa in ((home, pitch_h, raa_h), (away, pitch_a, raa_a)):
            if raa is not None:
                print(
                    f"[RECENT_PITCH] {tlabel}: recent_ra_avg={raa:.3f} pitch_adj={adj:+.3f}",
                    flush=True,
                )
        form_diff = bonus_h - bonus_a
        recent_pitch_diff = pitch_h - pitch_a
        temp_adj = _temp_adj_from_weather(wx)

        p_home_model, game_park_mult = _home_win_prob(
            hr,
            ar,
            hp,
            ap,
            home_team_name=home,
            form_diff=form_diff,
            recent_pitch_diff=recent_pitch_diff,
            weather_temp_adj=temp_adj,
        )

        fair_home, fair_away = implied_probability_fair_two_sided(
            float(home_odds_am), float(away_odds_am)
        )
        p_home = float(
            p_home_model
            - PROB_SHRINK_TOWARD_MARKET * (float(p_home_model) - float(fair_home))
        )

        # edge_h: evaluate HOME side using home_odds_am (first arg = that side's American price).
        # edge_away: evaluate AWAY side using away_odds_am. Uses shrunk p_home toward market fair.
        summ_home = value_summary_moneyline(
            float(p_home), float(home_odds_am), float(away_odds_am)
        )
        summ_away = value_summary_moneyline(
            float(1.0 - p_home), float(away_odds_am), float(home_odds_am)
        )
        edge_h = float(summ_home["edge"])
        edge_a = float(summ_away["edge"])

        if edge_h >= edge_a:
            pick_side = "home"
        else:
            pick_side = "away"

        if pick_side == "home":
            pick = home
            odds_used = float(home_odds_am)
            model_p = float(p_home)
            summ = value_summary_moneyline(model_p, odds_used, float(away_odds_am))
        else:
            pick = away
            odds_used = float(away_odds_am)
            model_p = float(1.0 - p_home)
            summ = value_summary_moneyline(model_p, odds_used, float(home_odds_am))

        edge = float(summ["edge"])
        pick_edge = edge
        _dl = _decision_log_base_kwargs(
            run_timestamp=run_timestamp,
            game_date=game_date,
            g=g,
            away=away,
            home=home,
            home_odds_am=home_odds_am,
            away_odds_am=away_odds_am,
            wx=wx,
            hp_row=hp,
            hp_default=hp_default,
            ap_row=ap,
            ap_default=ap_default,
            bonus_h=bonus_h,
            bonus_a=bonus_a,
            rwp_h=rwp_h,
            rwp_a=rwp_a,
            pitch_h=pitch_h,
            pitch_a=pitch_a,
            raa_h=raa_h,
            raa_a=raa_a,
            p_home_model=float(p_home_model),
            game_park_mult=float(game_park_mult),
            p_home=float(p_home),
            fair_home=float(fair_home),
            edge_h=edge_h,
            edge_a=edge_a,
            pick=pick,
            odds_used=odds_used,
            pick_edge=pick_edge,
        )
        if odds_used <= MAX_FAVORITE_ODDS:
            detail = (
                f"SKIP_HEAVY_CHALK: {pick} at {odds_used:.0f} exceeds MAX_FAVORITE_ODDS={MAX_FAVORITE_ODDS}"
            )
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    **_dl,
                    verdict="SKIP_HEAVY_CHALK",
                    verdict_detail=detail,
                )
            )
            continue
        edge = _juice_penalized_edge(edge, odds_used)
        summary_line = (
            f"{away} @ {home} | ho={home_odds_am} ao={away_odds_am} | "
            f"p_home={p_home:.3f} raw_model={float(p_home_model):.3f} fair_home={fair_home:.3f} | "
            f"park={game_park_mult:.3f} | "
            f"edge_h={edge_h:.4f} edge_a={edge_a:.4f} | pick={pick} at {odds_used}"
        )
        print(summary_line, flush=True)

        if model_p < MIN_MODEL_PROB:
            detail = f"SKIP_LOW_PROB: {pick} | model_prob={model_p:.3f}"
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    **_dl,
                    verdict="SKIP_LOW_PROB",
                    verdict_detail=detail,
                )
            )
            continue

        if edge > MAX_EDGE_DECIMAL:
            detail = f"FLAGGED_HIGH_EDGE: {pick} | edge={edge:.3f} exceeds MAX"
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    **_dl,
                    verdict="FLAGGED_HIGH_EDGE",
                    verdict_detail=detail,
                )
            )
            continue

        if edge < MIN_EDGE_DECIMAL:
            if edge_h < 0 and edge_a < 0:
                detail = (
                    f"{away} @ {home} | NO_PLAY: both edges negative "
                    f"(edge_h={edge_h:.4f} edge_a={edge_a:.4f}); best_pick_edge={edge:.4f} < MIN {MIN_EDGE_DECIMAL}"
                )
                verdict = "NO_PLAY_BOTH_NEGATIVE"
            else:
                detail = (
                    f"{away} @ {home} | NO_PLAY: best_pick_edge={edge:.4f} < MIN {MIN_EDGE_DECIMAL} "
                    f"(edge_h={edge_h:.4f} edge_a={edge_a:.4f})"
                )
                verdict = "NO_PLAY_BELOW_MIN_EDGE"
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    **_dl,
                    verdict=verdict,
                    verdict_detail=detail,
                )
            )
            continue

        if odds_used < 0 and edge < MIN_FAVORITE_EDGE_DECIMAL:
            detail = (
                f"{away} @ {home} | SKIP_FAVORITE_LOW_EDGE: {pick} at {odds_used:.0f} | "
                f"edge={edge:.3f} below MIN_FAVORITE_EDGE_DECIMAL={MIN_FAVORITE_EDGE_DECIMAL}"
            )
            print(detail, flush=True)
            decision_rows.append(
                _build_decision_row(
                    **_dl,
                    verdict="SKIP_FAVORITE_LOW_EDGE",
                    verdict_detail=detail,
                )
            )
            continue

        decision_rows.append(
            _build_decision_row(
                **_dl,
                verdict="PLAYED",
                verdict_detail=summary_line,
            )
        )
        plays.append(
            {
                "card_date": card_date,
                "event_id": str(g.get("event_id") or ""),
                "commence_time": str(g.get("commence_time") or ""),
                "home_team": home,
                "away_team": away,
                "home_pitcher": g.get("home_pitcher"),
                "away_pitcher": g.get("away_pitcher"),
                "market": "moneyline",
                "selection": pick,
                "odds_american": odds_used,
                "model_prob": float(model_p),
                "edge": float(edge),
                "park_mult": float(game_park_mult),
                "odds_captured_at": odds_captured_at,
                "pitchers_captured_at": pitchers_captured_at,
            }
        )

    # Stamp freshness defaults on all decisions, then re-pull live lines for PLAYED moneylines.
    _stamp_decision_freshness_defaults(
        decision_rows,
        odds_captured_at=odds_captured_at,
        pitchers_captured_at=pitchers_captured_at,
    )
    _recheck_plays_at_fresh_odds(
        plays,
        decision_rows,
        value_summary_moneyline=value_summary_moneyline,
    )

    # ——— Totals (over/under) pass ———
    if ENABLE_TOTALS:
        totals_considered = 0
        for g in games:
            if not isinstance(g, dict):
                continue
            home = str(g.get("home_team") or "").strip()
            away = str(g.get("away_team") or "").strip()
            wx_t = weather_by_matchup.get(_matchup_weather_key(away, home))

            total_data = g.get("total") or {}
            market_line = total_data.get("line")
            over_odds_am = _american_to_float(total_data.get("over_odds"))
            under_odds_am = _american_to_float(total_data.get("under_odds"))

            hr = _find_team_row(stats_df, home)
            ar = _find_team_row(stats_df, away)

            skip_t: list[str] = []
            if hr is None:
                skip_t.append(f"no_team_stats_home({home!r})")
            if ar is None:
                skip_t.append(f"no_team_stats_away({away!r})")
            if market_line is None:
                skip_t.append("missing_total_line")
            if over_odds_am is None:
                skip_t.append("missing_over_odds")
            if under_odds_am is None:
                skip_t.append("missing_under_odds")
            if skip_t:
                print(f"{away} @ {home} | TOTALS SKIP: {'; '.join(skip_t)}", flush=True)
                continue

            market_line = float(market_line)

            hp = _find_pitcher_row(pitcher_df, g.get("home_pitcher"))
            ap = _find_pitcher_row(pitcher_df, g.get("away_pitcher"))
            if hp is None:
                hp = MISSING_PITCHER_STATS_ROW
            if ap is None:
                ap = MISSING_PITCHER_STATS_ROW

            pm = _park_mult(home)
            wind_bonus = 0.0
            if wx_t:
                try:
                    wspd = float(wx_t.get("wind_speed_mph") or 0.0)
                    wdir = float(wx_t.get("wind_direction_deg") or 0.0)
                    wind_bonus = _totals_wind_bonus_mph_deg(wspd, wdir)
                except (TypeError, ValueError):
                    wind_bonus = 0.0
            pred_total = _predict_total(hr, ar, hp, ap, pm, wind_bonus=wind_bonus)
            total_diff = pred_total - market_line

            over_prob = 1.0 / (1.0 + math.exp(-total_diff * TOTALS_LOGISTIC_SLOPE))

            over_dec = american_to_decimal(float(over_odds_am))
            under_dec = american_to_decimal(float(under_odds_am))
            edge_over = over_prob * over_dec - 1.0
            edge_under = (1.0 - over_prob) * under_dec - 1.0

            if total_diff > TOTALS_DIFF_THRESHOLD:
                t_side = "over"
                t_selection = f"Over {market_line}"
                t_odds_am = float(over_odds_am)
                t_model_p = over_prob
                t_edge = edge_over
            elif total_diff < -TOTALS_DIFF_THRESHOLD:
                t_side = "under"
                t_selection = f"Under {market_line}"
                t_odds_am = float(under_odds_am)
                t_model_p = 1.0 - over_prob
                t_edge = edge_under
            else:
                print(
                    f"{away} @ {home} | TOTALS NO_PLAY: pred={pred_total:.2f} line={market_line} diff={total_diff:+.2f} (within ±{TOTALS_DIFF_THRESHOLD})",
                    flush=True,
                )
                continue

            totals_considered += 1
            print(
                f"{away} @ {home} | TOTALS: pred={pred_total:.2f} line={market_line} diff={total_diff:+.2f} "
                f"side={t_side} prob={t_model_p:.3f} edge={t_edge:.4f} odds={t_odds_am}",
                flush=True,
            )

            if t_model_p < MIN_MODEL_PROB:
                print(f"TOTALS SKIP_LOW_PROB: {t_selection} | model_prob={t_model_p:.3f}", flush=True)
                continue
            if t_edge > MAX_EDGE_DECIMAL:
                print(f"TOTALS FLAGGED_HIGH_EDGE: {t_selection} | edge={t_edge:.3f} exceeds MAX", flush=True)
                continue
            if t_edge < MIN_EDGE_DECIMAL:
                print(
                    f"{away} @ {home} | TOTALS NO_PLAY: edge={t_edge:.4f} < MIN {MIN_EDGE_DECIMAL}",
                    flush=True,
                )
                continue

            plays.append(
                {
                    "card_date": card_date,
                    "event_id": str(g.get("event_id") or ""),
                    "commence_time": str(g.get("commence_time") or ""),
                    "home_team": home,
                    "away_team": away,
                    "home_pitcher": g.get("home_pitcher"),
                    "away_pitcher": g.get("away_pitcher"),
                    "market": "total",
                    "selection": t_selection,
                    "odds_american": t_odds_am,
                    "model_prob": float(t_model_p),
                    "edge": float(t_edge),
                    "park_mult": float(pm),
                    "predicted_total": round(float(pred_total), 2),
                    "total_line": float(market_line),
                    "odds_captured_at": odds_captured_at,
                    "pitchers_captured_at": pitchers_captured_at,
                }
            )

    ml_plays = [p for p in plays if p.get("market") == "moneyline"]
    tot_plays = [p for p in plays if p.get("market") == "total"]
    _totals_log = f"Totals plays: {len(tot_plays)}" if ENABLE_TOTALS else "Totals: disabled"
    print(
        f"MLB predict: matched {matched} game(s) between odds slate and team_stats (both teams found). "
        f"Moneyline plays: {len(ml_plays)}, {_totals_log}.",
        flush=True,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "card_date": card_date,
        "odds_captured_at": odds_captured_at,
        "pitchers_captured_at": pitchers_captured_at,
        "plays": plays,
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {OUT_PATH} ({len(plays)} play(s)), card_date={card_date}.")
    _archive_mlb_value_plays_json(_slate_date_iso_for_archive(blob), plays)

    as_of = date.today()
    date_iso = as_of.isoformat()
    plays_for_ph = [
        p
        for p in plays
        if str(p.get("market", "")).strip().lower() in ("moneyline", "h2h")
        or (ENABLE_TOTALS and str(p.get("market", "")).strip().lower() == "total")
    ]
    existing_mlb = _count_mlb_play_history_rows_for_date(PLAY_HISTORY_DB_PATH, date_iso)
    if existing_mlb > 0:
        ph_status = f"skipped, already archived ({existing_mlb} MLB row(s) for date_generated={date_iso})"
        n_archived = 0
    elif not plays_for_ph:
        ph_status = "0 rows archived (no moneyline plays in JSON)"
        n_archived = 0
    else:
        _archive_df = _mlb_plays_dicts_to_archive_df(plays_for_ph)
        n_archived = archive_value_plays(_archive_df, db_path=PLAY_HISTORY_DB_PATH, as_of_date=as_of)
        ph_status = f"archived {n_archived} row(s) to play_history for date_generated={date_iso}"

    print(f"play_history summary: JSON written → {OUT_PATH}", flush=True)
    print(f"play_history summary: {ph_status}", flush=True)

    try:
        run_sequence, decision_json_path = _write_decision_log(decision_rows, game_date)
        print(
            f"decision_log: wrote run {run_sequence} ({len(decision_rows)} decisions) to "
            f"{decision_json_path.relative_to(ROOT)} and appended to all_decisions.csv",
            flush=True,
        )
    except Exception as exc:
        print(f"MLB predict: decision_log write failed: {exc}", file=sys.stderr, flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
