#!/usr/bin/env python3
"""
Fetch the current NCAAB season's team ratings from Bart Torvik.

Season key is the spring year (October or later -> next year), from engine.utils.ncaab_season.
URL: https://barttorvik.com/{season}_team_results.csv
Saves: data/ncaab/team_stats_{season}.csv

Columns Barttorvik actually sends are kept. Four factors are not in this file;
they are reported and left for a later pass. Nothing is written as a blank placeholder.
"""

from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path

import pandas as pd
import requests

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from engine.utils import ncaab_season

REQUEST_TIMEOUT = 30

# Source header -> our column. Only applied when the source column exists.
COLUMN_RENAME = {
    "team": "TEAM",
    "conf": "CONF",
    "adjoe": "ADJOE",
    "adjde": "ADJDE",
    "barthag": "BARTHAG",
    "adjt": "ADJ_T",
    "WAB": "WAB",
}

# Model four-factor / shooting names, and the headers that would satisfy them.
FOUR_FACTOR_SOURCES = {
    "EFG_O": ("efg%", "efg_o", "efg o"),
    "EFG_D": ("efg% def", "efg_d", "efgd"),
    "TOR": ("to%", "tor", "to%."),
    "ORB": ("or%", "orb"),
    "FTR": ("ftr",),
    "FTRD": ("ftr def", "ftrd"),
    "THREE_PT_RATE": ("3p rate", "3pr"),
    "3P_O": ("3p%",),
    "2P_O": ("2p%",),
}


def _present_four_factors(columns: list[str]) -> dict[str, str | None]:
    lowered = {str(c).strip().lower(): c for c in columns}
    found: dict[str, str | None] = {}
    for canonical, aliases in FOUR_FACTOR_SOURCES.items():
        match = next((lowered[a] for a in aliases if a in lowered), None)
        found[canonical] = match
    return found


def fetch_barttorvik_team_results(season: int) -> pd.DataFrame:
    """Fetch team-level CSV for ``season`` and map columns that are actually present."""
    url = f"https://barttorvik.com/{season}_team_results.csv"
    print(f"GET {url}")
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    df = pd.read_csv(io.StringIO(response.text))
    if df.empty:
        return df

    four = _present_four_factors(list(df.columns))
    present = {name: src for name, src in four.items() if src}
    absent = [name for name, src in four.items() if not src]
    print(f"Four-factor / shooting columns in {season}_team_results.csv:")
    if present:
        for name, src in present.items():
            print(f"  {name} <- {src}")
    else:
        print("  none")
    if absent:
        print(
            "  Not in this feed (not written, not filled): "
            + ", ".join(absent)
        )
        print(
            f"  Four factors are joined next from https://barttorvik.com/{season}_fffinal.csv."
        )

    rename = {src: dest for src, dest in COLUMN_RENAME.items() if src in df.columns}
    df = df.rename(columns=rename)

    if "record" in df.columns:
        wins, games = [], []
        for rec in df["record"].astype(str):
            try:
                won, lost = rec.split("-")
                wins.append(int(won.strip()))
                games.append(int(won.strip()) + int(lost.strip()))
            except (ValueError, AttributeError):
                wins.append(pd.NA)
                games.append(pd.NA)
        df["W"] = wins
        df["G"] = games

    df["season"] = season
    keep = ["season", "TEAM", "CONF", "G", "W", "ADJOE", "ADJDE", "BARTHAG", "ADJ_T", "WAB"]
    keep += [name for name in present if name not in keep]
    cols = [c for c in keep if c in df.columns]
    return df[cols].copy()


# fffinal header -> model feature. Values are percents, matching team_stats_2022-2025.
# ORB is offensive rebound percentage (OR%), not a raw rebound count.
FFFINAL_MAP = {
    "eFG%": "EFG_O",
    "eFG% Def": "EFG_D",
    "TO%": "TOR",
    "OR%": "ORB",
    "FTR": "FTR",
    "3P rate": "THREE_PT_RATE",
}
COMPARE_FEATURES = ["EFG_O", "EFG_D", "TOR", "ORB", "FTR", "THREE_PT_RATE"]


def _canon_team(name: str) -> str:
    text = (name or "").lower().replace("&", " and ")
    text = re.sub(r"[()]", " ", text)
    text = re.sub(r"[.'’]", "", text)
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\bstate\b", "st", text)
    text = re.sub(r"\bsaint\b", "st", text)
    return re.sub(r"\s+", " ", text).strip()


def _join_fffinal(stats: pd.DataFrame, season: int) -> pd.DataFrame:
    """Attach four factors from {season}_fffinal.csv. Exact name, else one canon match."""
    url = f"https://barttorvik.com/{season}_fffinal.csv"
    print(f"GET {url}")
    response = requests.get(url, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    # Duplicate "Rk" headers and a longer data row make pandas shift TeamName.
    # Keep the header order and ignore extra trailing fields.
    parsed = list(csv.reader(io.StringIO(response.text)))
    if not parsed:
        print("fffinal was empty.", file=sys.stderr)
        return stats
    header, data_rows = parsed[0], parsed[1:]
    ff = pd.DataFrame(
        [row[: len(header)] + [""] * max(0, len(header) - len(row)) for row in data_rows],
        columns=header,
    )
    missing_headers = [src for src in FFFINAL_MAP if src not in ff.columns]
    if missing_headers or "TeamName" not in ff.columns:
        print(f"fffinal missing columns: {missing_headers or 'TeamName'}", file=sys.stderr)
        return stats
    keep = ["TeamName"] + list(FFFINAL_MAP)
    ff = ff[keep].rename(columns=FFFINAL_MAP)
    for col in COMPARE_FEATURES:
        ff[col] = pd.to_numeric(ff[col], errors="coerce")
    # Percent vs decimal: training eFG is ~50, not ~0.50.
    med = ff["EFG_O"].median(skipna=True)
    if pd.notna(med) and med < 1.5:
        print(f"fffinal eFG median {med:.3f} is a decimal; multiplying four factors by 100 to match training percents.")
        for col in COMPARE_FEATURES:
            ff[col] = ff[col] * 100.0
    else:
        print(f"fffinal eFG median {med:.2f} is already on the training percent scale. ORB is OR% (not raw rebounds).")

    by_canon: dict[str, list[str]] = {}
    for name in ff["TeamName"].astype(str):
        by_canon.setdefault(_canon_team(name), []).append(name)
    ff_by_name = ff.drop_duplicates("TeamName").set_index("TeamName")
    attached = []
    unmatched_stats = []
    for team in stats["TEAM"].astype(str):
        if team in ff_by_name.index:
            attached.append(team)
            continue
        hits = by_canon.get(_canon_team(team), [])
        unique = list(dict.fromkeys(hits))
        if len(unique) == 1:
            attached.append(unique[0])
            print(f"Four-factor name alias: {team} -> {unique[0]}")
        else:
            attached.append(None)
            unmatched_stats.append(team)
    stats = stats.copy()
    stats["_ff_name"] = attached
    merged = stats.merge(ff_by_name, left_on="_ff_name", right_index=True, how="left")
    merged = merged.drop(columns=["_ff_name"])
    if unmatched_stats:
        print(f"UNMATCHED four-factor teams ({len(unmatched_stats)}):", file=sys.stderr)
        for name in unmatched_stats:
            print(f"  UNMATCHED FOUR FACTORS: {name}", file=sys.stderr)
    n_ok = int(merged["EFG_O"].notna().sum()) if "EFG_O" in merged.columns else 0
    print(f"Joined four factors for {n_ok} / {len(merged)} teams")
    _print_feature_scales(merged)
    return merged


def _print_feature_scales(live: pd.DataFrame) -> None:
    """Training 2022-2025 mean/std beside the live season, one row per model feature."""
    path = APP_ROOT / "data" / "ncaab" / "training_data.csv"
    if not path.exists():
        print(f"No {path} for the scale comparison.", file=sys.stderr)
        return
    train = pd.read_csv(path)
    train = train[train["season"].between(2022, 2025)]
    print("Feature scale check (training 2022-2025 games vs live team file). Units: percent, except as noted.")
    print(f"{'feature':<16} {'train_n':>8} {'train_mean':>11} {'train_std':>10} {'live_n':>8} {'live_mean':>10} {'live_std':>9}")
    for feature in COMPARE_FEATURES:
        def _as_series(frame: pd.DataFrame, column: str) -> pd.Series:
            if column not in frame.columns:
                return pd.Series(dtype=float)
            return pd.to_numeric(frame[column], errors="coerce")

        train_vals = pd.concat(
            [_as_series(train, f"home_{feature}"), _as_series(train, f"away_{feature}")],
            ignore_index=True,
        ).dropna()
        live_vals = _as_series(live, feature).dropna()
        print(
            f"{feature:<16} {len(train_vals):8d} {train_vals.mean():11.2f} {train_vals.std():10.2f} "
            f"{len(live_vals):8d} {live_vals.mean():10.2f} {live_vals.std():9.2f}"
        )


def main() -> None:
    season = ncaab_season()
    output = APP_ROOT / "data" / "ncaab" / f"team_stats_{season}.csv"
    print(f"NCAAB season key: {season}")
    df = fetch_barttorvik_team_results(season)
    if df.empty:
        print("No data returned.", file=sys.stderr)
        sys.exit(1)
    df = _join_fffinal(df, season)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    print(f"Saved {len(df)} teams, columns {list(df.columns)} -> {output}")


if __name__ == "__main__":
    main()
