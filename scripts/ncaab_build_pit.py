#!/usr/bin/env python3
"""Rebuild NCAAB training rows from point-in-time Barttorvik ratings.

End-of-season team files are not joined onto games inside that season.
Daily archives: https://barttorvik.com/timemachine/bundles/<YEAR>_team_results_daily.zip
Seasons 2010-2027. Columns used: adjoe, adjde, barthag, adjt, record.
Four factors and 3-point rate are not in those archives, so they are not trained on.
"""

from __future__ import annotations

import importlib.util
import io
import sys
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from engine.ncaab_ratings import EFFICIENCY_COLS
from engine.utils import game_season_from_date, ncaab_season

DATA_DIR = APP_ROOT / "data" / "ncaab"
BUNDLE_DIR = DATA_DIR / "timemachine"
HISTORICAL_GAMES = DATA_DIR / "historical_games.csv"
TRAINING_PATH = DATA_DIR / "training_data.csv"
HOLDOUT_PATH = DATA_DIR / "backtest_2027_games.csv"
NEUTRAL_CACHE = DATA_DIR / "espn_neutral_games.csv"
TEAM_HCA_PATH = DATA_DIR / "team_hca_by_season.csv"
CONF_HCA_PATH = DATA_DIR / "conf_hca_by_season.csv"
ESPN_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/"
    "mens-college-basketball/scoreboard"
)

_spec = importlib.util.spec_from_file_location(
    "fetch_ncaab_odds",
    Path(__file__).resolve().parent / "fetch_ncaab_odds.py",
)
_odds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_odds)
_names_align = _odds._names_align

_hspec = importlib.util.spec_from_file_location(
    "fetch_historical_games",
    Path(__file__).resolve().parent / "fetch_historical_games.py",
)
_hist = importlib.util.module_from_spec(_hspec)
_hspec.loader.exec_module(_hist)


def _download_bundle(year: int) -> Path:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    path = BUNDLE_DIR / f"{year}_team_results_daily.zip"
    if path.exists() and path.stat().st_size > 1000:
        return path
    url = f"https://barttorvik.com/timemachine/bundles/{year}_team_results_daily.zip"
    print(f"GET {url}")
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if not response.content.startswith(b"PK"):
        raise RuntimeError(f"{url} did not return a zip ({response.content[:40]!r})")
    path.write_bytes(response.content)
    return path


def _load_ratings(year: int) -> pd.DataFrame:
    path = _download_bundle(year)
    with zipfile.ZipFile(path) as archive:
        name = archive.namelist()[0]
        frame = pd.read_csv(io.BytesIO(archive.read(name)))
    frame["date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d", errors="coerce")
    frame = frame.dropna(subset=["date"])
    frame["team"] = frame["team"].astype(str).str.strip()
    wins, losses = [], []
    for rec in frame.get("record", pd.Series([""] * len(frame))).astype(str):
        try:
            won, lost = rec.split("-")[:2]
            wins.append(int(won))
            losses.append(int(lost))
        except (ValueError, IndexError):
            wins.append(0)
            losses.append(0)
    frame["gp"] = [w + l for w, l in zip(wins, losses)]
    keep = ["date", "team", "conf", "gp", "adjoe", "adjde", "barthag", "adjt"]
    out = frame[keep].copy()
    for col in ("adjoe", "adjde", "barthag", "adjt", "gp"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.drop_duplicates(["date", "team"], keep="last")
    return out.sort_values(["team", "date"])


def _prior_table(ratings: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Last snapshot of each season, used as next season's prior."""
    rows = []
    for year, frame in ratings.items():
        last = frame.sort_values("date").groupby("team", as_index=False).tail(1)
        last = last.copy()
        last["prior_season"] = year
        rows.append(last)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _load_games() -> tuple[pd.DataFrame, pd.DataFrame]:
    games = pd.read_csv(HISTORICAL_GAMES)
    before = len(games)
    games["date"] = pd.to_datetime(games["date"], errors="coerce")
    games = games.dropna(subset=["date", "home_team", "away_team"])
    games["home_team"] = games["home_team"].astype(str).str.strip()
    games["away_team"] = games["away_team"].astype(str).str.strip()
    games = games.drop_duplicates(["date", "home_team", "away_team"], keep="first")
    print(f"historical_games: {before} rows, {len(games)} after dropping duplicate date/home/away keys")
    games["season"] = games["date"].apply(lambda d: game_season_from_date(d.date()))
    print(games.groupby("season").size().to_string())

    print("GET https://barttorvik.com/2026_results.csv")
    response = requests.get("https://barttorvik.com/2026_results.csv", timeout=60)
    response.raise_for_status()
    raw = pd.read_csv(io.StringIO(response.text), header=None)
    parsed = _hist._to_historical_games(raw, season_year=2026) if not raw.empty else pd.DataFrame()
    if not parsed.empty:
        parsed["date"] = pd.to_datetime(parsed["date"], errors="coerce")
        parsed["home_team"] = parsed["home_team"].astype(str).str.strip()
        parsed["away_team"] = parsed["away_team"].astype(str).str.strip()
        have = set(zip(games["date"].dt.strftime("%Y-%m-%d"), games["home_team"], games["away_team"]))
        parsed["_key"] = list(zip(parsed["date"].dt.strftime("%Y-%m-%d"), parsed["home_team"], parsed["away_team"]))
        add = parsed[~parsed["_key"].isin(have)].drop(columns=["_key"])
        add["season"] = 2026
        print(f"Added {len(add)} 2026 games missing from historical_games (through {add['date'].max() if len(add) else 'n/a'})")
        games = pd.concat([games, add], ignore_index=True)

    season_path = DATA_DIR / "season_games_2027.csv"
    holdout = pd.DataFrame()
    if season_path.exists():
        holdout = pd.read_csv(season_path)
        holdout["date"] = pd.to_datetime(holdout["date"], errors="coerce")
        holdout = holdout.dropna(subset=["date"])
        holdout["season"] = 2027
        holdout["home_team"] = holdout["home_team"].astype(str).str.strip()
        holdout["away_team"] = holdout["away_team"].astype(str).str.strip()
        print(f"2027 holdout games: {len(holdout)}")
    games["season"] = games["season"].astype(int)
    # 2021 is present (November 2020 onward). Do not train on the 2027 holdout.
    train_games = games[games["season"].between(2021, 2026)].copy()
    print(f"Training games 2021-2026: {len(train_games)}")
    return train_games, holdout


def _asof_join(games: pd.DataFrame, ratings: pd.DataFrame, team_col: str, prefix: str) -> pd.DataFrame:
    left = games[["date", team_col]].copy()
    left["_row"] = games.index
    left = left.sort_values("date")
    right = ratings.rename(columns={
        "team": team_col,
        "adjoe": f"{prefix}_ADJOE_pit",
        "adjde": f"{prefix}_ADJDE_pit",
        "barthag": f"{prefix}_BARTHAG_pit",
        "adjt": f"{prefix}_ADJ_T_pit",
        "gp": f"{prefix}_gp",
        "conf": f"{prefix}_conf",
    })
    right = right.sort_values("date")
    merged = pd.merge_asof(
        left,
        right,
        on="date",
        by=team_col,
        direction="backward",
        allow_exact_matches=False,
    )
    return merged.set_index("_row")


def _attach_ratings(games: pd.DataFrame, ratings: dict[int, pd.DataFrame], priors: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    for season, part in games.groupby("season"):
        season = int(season)
        if season not in ratings:
            print(f"No daily ratings for season {season}; those games are dropped", file=sys.stderr)
            continue
        part = part.copy()
        home = _asof_join(part, ratings[season], "home_team", "home")
        away = _asof_join(part, ratings[season], "away_team", "away")
        part = part.join(home.drop(columns=["date", "home_team"], errors="ignore"))
        part = part.join(away.drop(columns=["date", "away_team"], errors="ignore"))
        prior = priors[priors["prior_season"] == season - 1]
        if not prior.empty:
            rename = {
                "adjoe": "ADJOE_prior",
                "adjde": "ADJDE_prior",
                "barthag": "BARTHAG_prior",
                "adjt": "ADJ_T_prior",
            }
            p = prior.rename(columns=rename)[["team"] + list(rename.values())]
            part = part.merge(p.add_prefix("home_").rename(columns={"home_team": "home_team"}), on="home_team", how="left")
            # prefix made home_team from team -> home_team already if we rename team first
        pieces.append(part)
    if not pieces:
        return pd.DataFrame()
    # The prior merge above is messy if home_team prefix collides. Do priors separately.
    return pd.concat(pieces, ignore_index=True)


def _attach_priors(games: pd.DataFrame, priors: pd.DataFrame) -> pd.DataFrame:
    out = games.copy()
    for side in ("home", "away"):
        p = priors.rename(columns={
            "team": f"{side}_team",
            "prior_season": f"{side}_prior_season",
            "adjoe": f"{side}_ADJOE_prior",
            "adjde": f"{side}_ADJDE_prior",
            "barthag": f"{side}_BARTHAG_prior",
            "adjt": f"{side}_ADJ_T_prior",
        })
        p = p[[f"{side}_team", f"{side}_prior_season", f"{side}_ADJOE_prior", f"{side}_ADJDE_prior", f"{side}_BARTHAG_prior", f"{side}_ADJ_T_prior"]]
        out[f"{side}_prior_season_key"] = out["season"] - 1
        out = out.merge(
            p,
            left_on=[f"{side}_team", f"{side}_prior_season_key"],
            right_on=[f"{side}_team", f"{side}_prior_season"],
            how="left",
        )
        out = out.drop(columns=[f"{side}_prior_season", f"{side}_prior_season_key"])
    return out


def _form_and_rest(games: pd.DataFrame) -> pd.DataFrame:
    """Same-season games before this one. Rows with no prior game stay NaN and are dropped later."""
    g = games.sort_values(["season", "date"]).copy()
    hist: dict[tuple[int, str], list[tuple[float, float]]] = defaultdict(list)
    last_date: dict[tuple[int, str], pd.Timestamp] = {}
    rows = []
    for idx, row in g.iterrows():
        season = int(row["season"])
        home, away = row["home_team"], row["away_team"]
        margin = float(row["home_score"]) - float(row["away_score"]) if pd.notna(row.get("home_score")) and pd.notna(row.get("away_score")) else float(row.get("margin", float("nan")))

        def _form(key, n):
            past = hist.get(key) or []
            if not past:
                return float("nan"), float("nan")
            take = past[-n:]
            return sum(x[0] for x in take) / len(take), sum(x[1] for x in take) / len(take)

        def _rest(key):
            prev = last_date.get(key)
            if prev is None:
                return float("nan")
            delta = (row["date"].normalize() - prev.normalize()).days
            if delta < 0:
                return float("nan")
            return float(min(14, delta))

        hkey, akey = (season, home), (season, away)
        h5_m, h5_w = _form(hkey, 5)
        h10_m, h10_w = _form(hkey, 10)
        a5_m, a5_w = _form(akey, 5)
        a10_m, a10_w = _form(akey, 10)
        rows.append({
            "_idx": idx,
            "home_last5_margin": h5_m,
            "home_last10_margin": h10_m,
            "home_last5_winpct": h5_w,
            "away_last5_margin": a5_m,
            "away_last10_margin": a10_m,
            "away_last5_winpct": a5_w,
            "days_rest_home": _rest(hkey),
            "days_rest_away": _rest(akey),
        })
        if margin == margin:
            hist[hkey].append((margin, 1.0 if margin > 0 else 0.0))
            hist[akey].append((-margin, 1.0 if margin < 0 else 0.0))
            last_date[hkey] = row["date"]
            last_date[akey] = row["date"]
    form = pd.DataFrame(rows).set_index("_idx")
    return g.join(form)


def _hca_lookup() -> tuple[dict, dict]:
    team, conf = {}, {}
    if TEAM_HCA_PATH.exists():
        frame = pd.read_csv(TEAM_HCA_PATH)
        for _, row in frame.iterrows():
            team[(int(row["season"]), str(row["team"]).strip())] = float(row["home_hca"])
    if CONF_HCA_PATH.exists():
        frame = pd.read_csv(CONF_HCA_PATH)
        for _, row in frame.iterrows():
            conf[(int(row["season"]), str(row["conf"]).strip())] = float(row["home_hca"])
    return team, conf


def _assign_hca(games: pd.DataFrame, team_hca: dict, conf_hca: dict) -> pd.Series:
    values = []
    league = {}
    for season in set(team_hca):
        pass
    by_season: dict[int, list[float]] = defaultdict(list)
    for (season, _team), value in team_hca.items():
        by_season[season].append(value)
    league = {s: sum(v) / len(v) for s, v in by_season.items() if v}
    for _, row in games.iterrows():
        season = int(row["season"])
        prior = season - 1
        home = str(row["home_team"])
        if (prior, home) in team_hca:
            values.append(team_hca[(prior, home)])
            continue
        conf_name = row.get("home_conf")
        if pd.notna(conf_name) and (prior, str(conf_name)) in conf_hca:
            values.append(conf_hca[(prior, str(conf_name))])
            continue
        if prior in league:
            values.append(league[prior])
            continue
        values.append(float("nan"))
    return pd.Series(values, index=games.index)


def _fill_missing_hca(games: pd.DataFrame) -> pd.DataFrame:
    """2021 has no prior-season HCA file. Use only games already played."""
    out = games.sort_values("date")
    home_margins: dict[str, list[float]] = defaultdict(list)
    all_margins: list[float] = []
    filled = 0
    for idx, row in out.iterrows():
        margin = pd.to_numeric(row.get("home_score"), errors="coerce")
        away = pd.to_numeric(row.get("away_score"), errors="coerce")
        if pd.isna(margin) or pd.isna(away):
            margin = pd.to_numeric(row.get("margin"), errors="coerce")
        else:
            margin = float(margin) - float(away)
        if pd.isna(out.at[idx, "home_hca"]):
            team = str(row["home_team"])
            if len(home_margins[team]) >= 3 and all_margins:
                out.at[idx, "home_hca"] = (sum(home_margins[team]) / len(home_margins[team])) - (sum(all_margins) / len(all_margins))
            elif all_margins:
                out.at[idx, "home_hca"] = sum(all_margins) / len(all_margins)
            filled += 1
        if margin == margin:
            home_margins[str(row["home_team"])].append(float(margin))
            all_margins.append(float(margin))
    print(f"HCA filled from games already played (no prior season): {filled}")
    return out


def _espn_neutral_for_date(yyyymmdd: str) -> list[dict]:
    try:
        response = requests.get(
            ESPN_SCOREBOARD,
            params={"groups": 50, "limit": 300, "dates": yyyymmdd},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError):
        return []
    out = []
    for event in payload.get("events") or []:
        comps = event.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        home = away = ""
        for competitor in comp.get("competitors") or []:
            team = (competitor.get("team") or {})
            name = str(team.get("displayName") or "").strip()
            if competitor.get("homeAway") == "home":
                home = name
            elif competitor.get("homeAway") == "away":
                away = name
        flag = comp.get("neutralSite")
        if home and away and isinstance(flag, bool):
            out.append({"home": home, "away": away, "neutral": flag})
    return out


def _load_neutral_flags(games: pd.DataFrame) -> pd.DataFrame:
    cached = pd.DataFrame()
    if NEUTRAL_CACHE.exists():
        cached = pd.read_csv(NEUTRAL_CACHE)
    have_dates = set(cached["date"].astype(str)) if not cached.empty and "date" in cached.columns else set()
    needed = sorted({d.strftime("%Y%m%d") for d in games["date"]})
    missing = [d for d in needed if d not in have_dates]
    print(f"ESPN neutral: {len(needed)} dates, {len(missing)} not cached")
    rows = []
    if missing:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(_espn_neutral_for_date, day): day for day in missing}
            done = 0
            for future in as_completed(futures):
                day = futures[future]
                done += 1
                if done % 100 == 0:
                    print(f"  ESPN {done}/{len(missing)}")
                for item in future.result():
                    rows.append({"date": day, **item})
        fresh = pd.DataFrame(rows)
        # Dates with zero games still need a marker so we don't refetch forever.
        seen = set(fresh["date"].astype(str)) if not fresh.empty else set()
        empty_marks = [{"date": day, "home": "", "away": "", "neutral": False} for day in missing if day not in seen]
        fresh = pd.concat([fresh, pd.DataFrame(empty_marks)], ignore_index=True) if empty_marks or not fresh.empty else pd.DataFrame(columns=["date", "home", "away", "neutral"])
        cached = pd.concat([cached, fresh], ignore_index=True)
        cached.to_csv(NEUTRAL_CACHE, index=False)
    return cached


def _flag_neutral(games: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    out = games.copy()
    flags = flags[flags["home"].astype(str).str.len() > 0].copy() if not flags.empty else flags
    by_date: dict[str, list[dict]] = defaultdict(list)
    if not flags.empty:
        for _, row in flags.iterrows():
            by_date[str(row["date"])].append(row)
    neutral = []
    source = []
    for _, row in out.iterrows():
        day = row["date"].strftime("%Y%m%d")
        hits = [
            item for item in by_date.get(day, [])
            if _names_align(row["home_team"], item["home"]) and _names_align(row["away_team"], item["away"])
        ]
        if len(hits) == 1:
            neutral.append(bool(hits[0]["neutral"]))
            source.append("espn")
        else:
            neutral.append(pd.NA)
            source.append("unmatched")
    out["is_neutral"] = neutral
    out["neutral_source"] = source
    known = out["neutral_source"].eq("espn").sum()
    print(f"Neutral source ESPN: {known} / {len(out)}; unmatched left out of training")
    return out


def _tourney_flags(date: pd.Timestamp) -> tuple[int, int]:
    month, day = int(date.month), int(date.day)
    conf = 1 if (month == 3 and 1 <= day <= 15) else 0
    ncaa = 1 if ((month == 3 and day >= 16) or (month == 4 and day <= 10)) else 0
    return conf, ncaa


def _finalize(games: pd.DataFrame) -> pd.DataFrame:
    games = games.copy()
    games["actual_margin"] = pd.to_numeric(games["home_score"], errors="coerce") - pd.to_numeric(games["away_score"], errors="coerce")
    if "margin" in games.columns:
        games["actual_margin"] = games["actual_margin"].fillna(pd.to_numeric(games["margin"], errors="coerce"))
    flags = games["date"].apply(_tourney_flags)
    games["is_conference_tourney"] = [f[0] for f in flags]
    games["is_ncaa_tourney"] = [f[1] for f in flags]
    games["uses_point_in_time_stats"] = True
    games["date"] = games["date"].dt.strftime("%Y-%m-%d")
    keep = [
        "date", "season", "home_team", "away_team", "trank_line", "actual_margin",
        "home_ADJOE_pit", "home_ADJDE_pit", "home_BARTHAG_pit", "home_ADJ_T_pit", "home_gp",
        "away_ADJOE_pit", "away_ADJDE_pit", "away_BARTHAG_pit", "away_ADJ_T_pit", "away_gp",
        "home_ADJOE_prior", "home_ADJDE_prior", "home_BARTHAG_prior", "home_ADJ_T_prior",
        "away_ADJOE_prior", "away_ADJDE_prior", "away_BARTHAG_prior", "away_ADJ_T_prior",
        "home_hca", "is_neutral", "neutral_source",
        "home_last5_margin", "home_last10_margin", "home_last5_winpct",
        "away_last5_margin", "away_last10_margin", "away_last5_winpct",
        "days_rest_home", "days_rest_away",
        "is_conference_tourney", "is_ncaa_tourney",
        "uses_point_in_time_stats",
    ]
    for col in keep:
        if col not in games.columns:
            games[col] = pd.NA
    return games[keep]


def _build_frame(games: pd.DataFrame, ratings: dict[int, pd.DataFrame], priors: pd.DataFrame, team_hca, conf_hca, flags) -> pd.DataFrame:
    if games.empty:
        return games
    games = games.reset_index(drop=True)
    parts = []
    for season, part in games.groupby("season"):
        season = int(season)
        if season not in ratings:
            print(f"Skipping season {season}: no daily ratings", file=sys.stderr)
            continue
        part = part.copy()
        home = _asof_join(part, ratings[season], "home_team", "home")
        away = _asof_join(part, ratings[season], "away_team", "away")
        part = part.join(home.drop(columns=["date", "home_team"], errors="ignore"))
        part = part.join(away.drop(columns=["date", "away_team"], errors="ignore"))
        parts.append(part)
    if not parts:
        return pd.DataFrame()
    games = pd.concat(parts, ignore_index=True)
    games = _attach_priors(games, priors)
    games = _form_and_rest(games)
    games["home_hca"] = _assign_hca(games, team_hca, conf_hca)
    games = _fill_missing_hca(games)
    games = _flag_neutral(games, flags)
    before = len(games)
    needed = [
        "home_ADJOE_pit", "away_ADJOE_pit", "home_last5_margin", "away_last5_margin",
        "days_rest_home", "days_rest_away", "home_hca", "is_neutral",
    ]
    mask = pd.Series(True, index=games.index)
    for col in needed:
        mask &= games[col].notna()
    games = games[mask].copy()
    print(f"Rows with point-in-time ratings, form, rest, HCA, and a neutral flag: {len(games)} / {before}")
    return _finalize(games)


def fill_three_point_rate() -> None:
    """Write real 3P rate from season-ending fffinal into 2022-2024 team files. Not used in the model."""
    import csv as csvmod
    for year in (2022, 2023, 2024):
        path = DATA_DIR / f"team_stats_{year}.csv"
        if not path.exists():
            print(f"No {path.name} to fill THREE_PT_RATE")
            continue
        url = f"https://barttorvik.com/{year}_fffinal.csv"
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        parsed = list(csvmod.reader(io.StringIO(response.text)))
        header, data_rows = parsed[0], parsed[1:]
        if "3P rate" not in header or "TeamName" not in header:
            print(f"{year} fffinal has no 3P rate; leaving the column unused")
            continue
        name_i, rate_i = header.index("TeamName"), header.index("3P rate")
        rates = {}
        for row in data_rows:
            if len(row) > max(name_i, rate_i):
                try:
                    rates[row[name_i].strip()] = float(row[rate_i])
                except ValueError:
                    continue
        stats = pd.read_csv(path)
        team_col = "TEAM" if "TEAM" in stats.columns else "Team" if "Team" in stats.columns else None
        if team_col is None:
            continue
        stats["THREE_PT_RATE"] = stats[team_col].map(rates)
        filled = int(stats["THREE_PT_RATE"].notna().sum())
        stats.to_csv(path, index=False)
        print(f"{path.name}: THREE_PT_RATE filled for {filled} / {len(stats)} from {year}_fffinal.csv (not a model feature)")


def main() -> int:
    print("Leakage: previous training joined end-of-season ratings onto games inside that season.")
    print("Point-in-time source: barttorvik.com/timemachine/bundles/<YEAR>_team_results_daily.zip (2010-2027).")
    print("Those files have adjoe, adjde, barthag, adjt, record. They do not have four factors or 3P rate.")
    print(f"Current season key {ncaab_season()} is held out of training for the 2026-27 backtest.")
    years = list(range(2020, 2028))
    ratings = {year: _load_ratings(year) for year in years}
    for year, frame in ratings.items():
        print(f"  {year} daily rows {len(frame)} dates {frame['date'].min().date()} .. {frame['date'].max().date()}")
    priors = _prior_table(ratings)
    train_games, holdout = _load_games()
    flags = _load_neutral_flags(pd.concat([train_games, holdout], ignore_index=True) if not holdout.empty else train_games)
    team_hca, conf_hca = _hca_lookup()
    train = _build_frame(train_games, ratings, priors, team_hca, conf_hca, flags)
    if train.empty:
        print("No training rows.", file=sys.stderr)
        return 1
    train.to_csv(TRAINING_PATH, index=False)
    print(f"Wrote {len(train)} training rows to {TRAINING_PATH}")
    print(train.groupby("season").size().to_string())
    if not holdout.empty:
        hold = _build_frame(holdout, ratings, priors, team_hca, conf_hca, flags)
        hold.to_csv(HOLDOUT_PATH, index=False)
        print(f"Wrote {len(hold)} 2027 holdout rows to {HOLDOUT_PATH}")
    fill_three_point_rate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
