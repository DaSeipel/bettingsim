"""Overall record tab body."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.play_history import load_play_history
from engine.utils import NCAAB_RECORD_SEASONS, ncaab_record_season
from ui.config import ENABLE_MLB, season_bounds

NCAAB_SEASON_LABELS = {
    2026: "2025-26 v1 model (pre-rebuild)",
    2027: "2026-27",
}

# Match the MLB Record tab tracked universe (display/query filter only — do not alter espn.db).
MLB_PIPELINE_START_DATE = date(2026, 5, 3)
MLB_RECORD_MIN_EDGE_PCT = 5.0
MLB_MONEYLINE_SENTINEL = -999.0


def _clean_results(history: pd.DataFrame) -> pd.DataFrame:
    if history.empty:
        return history.copy()
    frame = history.copy()
    frame["result_clean"] = frame["result"].apply(
        lambda value: str(value).strip().upper() if value is not None and not pd.isna(value) else None
    )
    return frame


def _dedupe_play_history_natural_key(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep last row per play_history UNIQUE key (same game + bet may be re-archived)."""
    if frame.empty:
        return frame
    cols = [
        "date_generated",
        "sport",
        "home_team",
        "away_team",
        "bet_type",
        "recommended_side",
        "spread_or_total",
    ]
    if not all(column in frame.columns for column in cols):
        return frame
    return frame.drop_duplicates(subset=cols, keep="last")


def _filter_mlb_tracked_universe(frame: pd.DataFrame) -> pd.DataFrame:
    """Same filter as the MLB Record tab: ML, edge ≥ 5%, date ≥ 2026-05-03, dedupe keep-last."""
    if frame.empty:
        return frame
    out = _dedupe_play_history_natural_key(frame)
    if "spread_or_total" not in out.columns or "my_edge_pct" not in out.columns:
        return out.iloc[0:0].copy()
    sot = pd.to_numeric(out["spread_or_total"], errors="coerce")
    ml_ok = (sot - MLB_MONEYLINE_SENTINEL).abs() <= 0.01
    edge_ok = pd.to_numeric(out["my_edge_pct"], errors="coerce") >= MLB_RECORD_MIN_EDGE_PCT
    dates = pd.to_datetime(out["date_generated"], errors="coerce").dt.date
    date_ok = dates >= MLB_PIPELINE_START_DATE
    return out[ml_ok & edge_ok & date_ok].copy()


def _fixed_pl(
    frame: pd.DataFrame,
    profit_for_result: Callable[[Any, str, float], float],
    *,
    results: tuple[str, ...] = ("W", "L", "P"),
) -> tuple[pd.DataFrame, float, float]:
    resolved = frame[frame["result_clean"].isin(results)].copy()
    if resolved.empty:
        return resolved, 0.0, 0.0
    resolved["pnl"] = resolved.apply(
        lambda row: profit_for_result(
            row.get("market_odds_at_time"),
            row.get("result_clean"),
            10.0,
        ),
        axis=1,
    )
    total = float(resolved["pnl"].sum())
    wagered = float(len(resolved) * 10)
    return resolved, total, (total / wagered * 100 if wagered else 0.0)


def _sport_mask(history: pd.DataFrame, sport: str) -> pd.Series:
    values = history["sport"].astype(str).str.strip().str.upper()
    return values.str.startswith("NCAAB") if sport == "NCAAB" else values.eq(sport)


def _ncaab_rows(history: pd.DataFrame) -> pd.DataFrame:
    """NCAAB spread rows with a season from the stored field, else the game date."""
    if history.empty or "sport" not in history.columns:
        return history.iloc[0:0].copy()
    sport = history["sport"].astype(str).str.strip().str.upper()
    frame = history[sport.str.startswith("NCAAB") & ~sport.str.contains("TOTAL")].copy()
    if frame.empty:
        return frame
    frame = _clean_results(frame)
    frame = frame[frame["result_clean"] != "V"]
    if "season" in frame.columns:
        stored = pd.to_numeric(frame["season"], errors="coerce")
    else:
        stored = pd.Series(pd.NA, index=frame.index)
    derived = frame.apply(
        lambda row: ncaab_record_season(row.get("game_date") if pd.notna(row.get("game_date")) else row.get("date_generated")),
        axis=1,
    )
    frame["_season"] = stored.where(stored.notna(), derived)
    frame = frame.sort_values("play_id").drop_duplicates(
        ["date_generated", "home_team", "away_team", "recommended_side"],
        keep="last",
    ) if "play_id" in frame.columns else frame
    return frame


def _line_summary(
    label: str,
    window: pd.DataFrame,
    profit_for_result: Callable[[Any, str, float], float],
    *,
    counts_toward_pl: bool,
) -> dict:
    resolved, total, roi = _fixed_pl(window, profit_for_result)
    return {
        "label": label,
        "frame": resolved,
        "plays": len(window),
        "wins": int((resolved["result_clean"] == "W").sum()) if not resolved.empty else 0,
        "losses": int((resolved["result_clean"] == "L").sum()) if not resolved.empty else 0,
        "pushes": int((resolved["result_clean"] == "P").sum()) if not resolved.empty else 0,
        "pl": total if counts_toward_pl else None,
        "roi": roi if counts_toward_pl else None,
        "hypothetical_pl": total,
        "counts_toward_pl": counts_toward_pl,
    }


def _ncaab_record_lines(
    history: pd.DataFrame,
    profit_for_result: Callable[[Any, str, float], float],
) -> list[dict]:
    """One line per season. 2026-27 shadow is its own line and is not in P/L."""
    frame = _ncaab_rows(history)
    lines = []
    for season, _start, _end in NCAAB_RECORD_SEASONS:
        label = NCAAB_SEASON_LABELS[season]
        part = frame[frame["_season"] == season] if not frame.empty else frame
        if season == 2027:
            shadow = _ncaab_is_shadow(part) if not part.empty else pd.Series(dtype=bool)
            lines.append(_line_summary(f"{label} live", part[~shadow] if not part.empty else part, profit_for_result, counts_toward_pl=True))
            lines.append(_line_summary(f"{label} shadow", part[shadow] if not part.empty else part, profit_for_result, counts_toward_pl=False))
        else:
            lines.append(_line_summary(label, part, profit_for_result, counts_toward_pl=True))
    return lines


def calculate_record_summary(
    history: pd.DataFrame,
    *,
    profit_for_result: Callable[[Any, str, float], float],
    on_date=None,
) -> dict:
    """Calculate the shared current-window combined and per-sport record."""
    on_date = on_date or pd.Timestamp.now(tz="America/New_York").date()
    empty = {
        "frame": pd.DataFrame(),
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "pl": 0.0,
        "roi": 0.0,
        "sports": {},
        "start_date": None,
        "end_date": on_date,
    }
    required = {"sport", "date_generated", "result"}
    if history.empty or not required.issubset(history.columns):
        return empty

    cleaned = _clean_results(history)
    generated_dates = pd.to_datetime(
        cleaned["date_generated"], errors="coerce"
    ).dt.date
    sport_summaries = {}
    resolved_frames = []
    included_starts = []
    for sport in ("MLB",):
        start, end = season_bounds(sport, on_date)
        window = cleaned[
            _sport_mask(cleaned, sport) & generated_dates.between(start, min(end, on_date))
        ].copy()
        if window.empty:
            continue
        # MLB Overall row must match the MLB Record tab tracked universe (not all season rows).
        window = _filter_mlb_tracked_universe(window)
        sport_start = max(start, MLB_PIPELINE_START_DATE)
        if window.empty:
            continue
        resolved, total, roi = _fixed_pl(
            window, profit_for_result, results=("W", "L")
        )
        resolved_frames.append(resolved)
        included_starts.append(sport_start)
        sport_summaries["MLB"] = {
            "label": "MLB" if ENABLE_MLB else "MLB 2026 (archived)",
            "frame": resolved,
            "plays": len(window),
            "wins": int((resolved["result_clean"] == "W").sum()) if not resolved.empty else 0,
            "losses": int((resolved["result_clean"] == "L").sum()) if not resolved.empty else 0,
            "pushes": int((resolved["result_clean"] == "P").sum()) if not resolved.empty else 0,
            "pl": total,
            "roi": roi,
            "counts_toward_pl": True,
            "start_date": sport_start,
            "end_date": min(end, on_date),
        }

    ordered = {}
    for line in _ncaab_record_lines(cleaned, profit_for_result):
        ordered[line["label"]] = line
        if line["counts_toward_pl"] and not line["frame"].empty:
            resolved_frames.append(line["frame"])
    if "MLB" in sport_summaries:
        ordered["MLB"] = sport_summaries["MLB"]
    sport_summaries = ordered

    resolved = (
        pd.concat(resolved_frames, ignore_index=True)
        if resolved_frames
        else pd.DataFrame()
    )
    total = float(resolved["pnl"].sum()) if not resolved.empty else 0.0
    wagered = float(len(resolved) * 10)
    return {
        "frame": resolved,
        "wins": int((resolved["result_clean"] == "W").sum()) if not resolved.empty else 0,
        "losses": int((resolved["result_clean"] == "L").sum()) if not resolved.empty else 0,
        "pushes": int((resolved["result_clean"] == "P").sum()) if not resolved.empty else 0,
        "pl": total,
        "roi": total / wagered * 100 if wagered else 0.0,
        "sports": sport_summaries,
        "start_date": min(included_starts) if included_starts else None,
        "end_date": on_date,
    }


def record_lines_table(summary: dict) -> pd.DataFrame:
    """Season lines first. Combined is the last row and excludes shadow."""
    rows = []
    for sport_summary in summary["sports"].values():
        record = f"{sport_summary['wins']}-{sport_summary['losses']}-{sport_summary['pushes']}"
        if sport_summary.get("counts_toward_pl", True):
            pl = f"${sport_summary['pl']:+.2f}"
            roi = f"{sport_summary['roi']:+.1f}%"
        else:
            pl = "not in P/L"
            roi = "—"
        rows.append({"Line": sport_summary.get("label", ""), "Record": record, "P/L": pl, "ROI": roi})
    rows.append(
        {
            "Line": "Combined",
            "Record": f"{summary['wins']}-{summary['losses']}-{summary['pushes']}",
            "P/L": f"${summary['pl']:+.2f}",
            "ROI": f"{summary['roi']:+.1f}%",
        }
    )
    return pd.DataFrame(rows)


def render_overall_record(
    history: pd.DataFrame,
    *,
    profit_for_result: Callable[[Any, str, float], float],
) -> None:
    st.subheader("Overall Record")
    st.caption("NCAAB seasons are separate. 2026-27 shadow is not in P/L. Combined is live results only.")
    summary = calculate_record_summary(
        history, profit_for_result=profit_for_result
    )
    st.dataframe(record_lines_table(summary), use_container_width=True, hide_index=True)


NCAAB_SEASONS = {
    "2025-26": (date(2025, 11, 1), date(2026, 4, 6)),
    "2026-27": (date(2026, 11, 1), date(2027, 4, 12)),
}


def _ncaab_is_shadow(frame: pd.DataFrame) -> pd.Series:
    status = frame["build_status"].astype(str).eq("shadow") if "build_status" in frame.columns else False
    if "shadow" not in frame.columns:
        return status if isinstance(status, pd.Series) else pd.Series(False, index=frame.index)
    flag = pd.to_numeric(frame["shadow"], errors="coerce").fillna(0).astype(int).eq(1)
    if isinstance(status, pd.Series):
        return flag | status
    return flag


def _ncaab_pick_side(row: pd.Series) -> str:
    side = str(row.get("recommended_side") or "").strip().lower()
    home = str(row.get("home_team") or "").strip().lower()
    away = str(row.get("away_team") or "").strip().lower()
    if side and side == home:
        return "Home"
    if side and side == away:
        return "Away"
    return ""


def _ncaab_edge(row: pd.Series) -> float | None:
    value = pd.to_numeric(row.get("blended_edge"), errors="coerce")
    if pd.notna(value):
        return float(value)
    return None


def _ncaab_market_spread(row: pd.Series) -> float | None:
    value = pd.to_numeric(row.get("market_spread"), errors="coerce")
    if pd.notna(value):
        return float(value)
    line = pd.to_numeric(row.get("spread_or_total"), errors="coerce")
    if pd.isna(line) or float(line) == -999:
        return None
    side = _ncaab_pick_side(row)
    if side == "Home":
        return float(line)
    if side == "Away":
        return -float(line)
    return None


def _ncaab_bucket_table(frame: pd.DataFrame, label_col: str, order: list[str] | None = None) -> pd.DataFrame:
    rows = []
    labels = list(order) if order else [str(value) for value in frame[label_col].dropna().unique()]
    labels_as_text = frame[label_col].astype(str)
    for label in labels:
        group = frame[labels_as_text == str(label)]
        graded = group[group["result_clean"].isin(["W", "L"])]
        wins = int((group["result_clean"] == "W").sum())
        losses = int((group["result_clean"] == "L").sum())
        decided = wins + losses
        clv = pd.to_numeric(group.get("clv_pts"), errors="coerce")
        clv_mean = float(clv.mean()) if clv is not None and clv.notna().any() else None
        rows.append(
            {
                label_col: label,
                "Plays": len(group),
                "W-L": f"{wins}-{losses}",
                "Win %": f"{(100.0 * wins / decided):.1f}%" if decided else "—",
                "Avg CLV": f"{clv_mean:+.2f}" if clv_mean is not None else "—",
            }
        )
    return pd.DataFrame(rows)


def _render_ncaab_group(title: str, frame: pd.DataFrame, *, shadow: bool) -> None:
    st.markdown(f"#### {title}")
    if frame.empty:
        st.caption("No plays in this season.")
        return
    wins = int((frame["result_clean"] == "W").sum())
    losses = int((frame["result_clean"] == "L").sum())
    pushes = int((frame["result_clean"] == "P").sum())
    pending = int(frame["result_clean"].isna().sum())
    clv = pd.to_numeric(frame["clv_pts"], errors="coerce") if "clv_pts" in frame.columns else pd.Series(dtype=float)
    clv_mean = float(clv.mean()) if clv.notna().any() else None
    cols = st.columns(4)
    cols[0].metric("Record", f"{wins}-{losses}-{pushes}")
    cols[1].metric("Pending", pending)
    cols[2].metric("Plays", len(frame))
    cols[3].metric("Avg CLV", f"{clv_mean:+.2f}" if clv_mean is not None else "—")
    if shadow:
        work = frame.copy()
        work["_edge"] = work.apply(_ncaab_edge, axis=1)
        work["_abs_edge"] = pd.to_numeric(work["_edge"], errors="coerce").abs()
        work["Edge"] = pd.cut(
            work["_abs_edge"],
            bins=[3, 4, 5, float("inf")],
            labels=["3-4", "4-5", "5+"],
            right=False,
        )
        st.markdown("**Blended edge**")
        edge_frame = work[work["Edge"].notna()]
        if edge_frame.empty:
            st.caption("No shadow plays with a blended edge.")
        else:
            st.dataframe(
                _ncaab_bucket_table(edge_frame, "Edge", ["3-4", "4-5", "5+"]),
                use_container_width=True,
                hide_index=True,
            )
        work["Side"] = work.apply(_ncaab_pick_side, axis=1)
        st.markdown("**Home vs away**")
        side_frame = work[work["Side"].isin(["Home", "Away"])]
        st.dataframe(
            _ncaab_bucket_table(side_frame, "Side", ["Home", "Away"]),
            use_container_width=True,
            hide_index=True,
        )
        work["_spread"] = work.apply(_ncaab_market_spread, axis=1)
        big = work[pd.to_numeric(work["_spread"], errors="coerce").abs() > 15].copy()

        def _dog_or_fav(row: pd.Series) -> str:
            spread = row.get("_spread")
            side = row.get("Side")
            if spread is None or pd.isna(spread) or side not in ("Home", "Away"):
                return ""
            home_favored = float(spread) < 0
            pick_is_fav = (side == "Home" and home_favored) or (side == "Away" and not home_favored)
            return "Favorite" if pick_is_fav else "Dog"

        st.markdown("**Spread greater than 15**")
        if big.empty:
            st.caption("No shadow plays on a spread past 15.")
        else:
            big["Dog / fav"] = big.apply(_dog_or_fav, axis=1)
            big = big[big["Dog / fav"].isin(["Dog", "Favorite"])]
            st.dataframe(
                _ncaab_bucket_table(big, "Dog / fav", ["Dog", "Favorite"]),
                use_container_width=True,
                hide_index=True,
            )
    table = frame.copy()
    table["Date"] = table["date_generated"].astype(str).str[:10]
    table["Game"] = table["away_team"].astype(str) + " @ " + table["home_team"].astype(str)
    table["Pick"] = table["recommended_side"].astype(str)
    table["Edge"] = table.apply(_ncaab_edge, axis=1)
    table["Result"] = table["result_clean"].fillna("Pending")
    show_cols = ["Date", "Game", "Pick", "Edge", "Result"]
    if "clv_pts" in table.columns:
        table["CLV"] = pd.to_numeric(table["clv_pts"], errors="coerce")
        show_cols.append("CLV")
    st.dataframe(
        table[show_cols].sort_values(["Date", "Edge"], ascending=[False, False]),
        use_container_width=True,
        hide_index=True,
    )


SHADOW_BREAKEVEN = 52.4
SHADOW_SMALL_N = 30
SHADOW_WIN_COL = "Win % (BE 52.4%)"
SHADOW_BANDS = ["0-5", "5-10", "10-15", "15+"]
SHADOW_EDGE_BUCKETS = ["3-4", "4-5", "5+"]
SHADOW_ROLES = ["Dog", "Favorite"]


def _shadow_profit(american_odds, result: str, stake: float = 10.0) -> float:
    """$10 flat at American odds. Pushes are $0. Pending results are not passed in."""
    result = str(result or "").strip().upper()
    if result == "P":
        return 0.0
    if result == "L":
        return -float(stake)
    if result != "W":
        return 0.0
    try:
        odds = float(american_odds)
    except (TypeError, ValueError):
        return 0.0
    if odds >= 100:
        return float(stake) * (odds / 100.0)
    if odds <= -100:
        return float(stake) * (100.0 / abs(odds))
    return 0.0


def _fmt_signed_line(value: Any) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "—"
    number = float(number)
    if number > 0:
        return f"+{number:.1f}"
    if number < 0:
        return f"{number:.1f}"
    return "0"


def _fmt_american(value: Any) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "—"
    number = int(round(float(number)))
    return f"+{number}" if number > 0 else str(number)


def _spread_band(abs_spread: Any) -> str:
    number = pd.to_numeric(abs_spread, errors="coerce")
    if pd.isna(number):
        return ""
    number = abs(float(number))
    if number < 5:
        return "0-5"
    if number < 10:
        return "5-10"
    if number < 15:
        return "10-15"
    return "15+"


def _dog_or_fav(pick_line: Any) -> str:
    number = pd.to_numeric(pick_line, errors="coerce")
    if pd.isna(number):
        return ""
    number = float(number)
    if number > 0:
        return "Dog"
    if number < 0:
        return "Favorite"
    return "Pick'em"


def _win_cell(wins: int, decided: int, plays: int) -> str:
    text = f"{(100.0 * wins / decided):.1f}%" if decided else "—"
    if plays < SHADOW_SMALL_N:
        return f"{text} · small sample"
    return text


def _load_conference_2027() -> tuple[dict[str, str], str]:
    """2027 conference by Barttorvik team name. Prefer team_conf_by_season, else team_stats_2027."""
    root = Path(__file__).resolve().parents[1] / "data" / "ncaab"
    conf_path = root / "team_conf_by_season.csv"
    if conf_path.exists():
        conf = pd.read_csv(conf_path)
        season = pd.to_numeric(conf["season"], errors="coerce") if "season" in conf.columns else pd.Series(dtype=float)
        part = conf[season == 2027]
        mapping = {
            str(team).strip(): str(conf_name).strip()
            for team, conf_name in zip(part.get("team", []), part.get("conf", []))
            if str(team).strip() and str(conf_name).strip() and str(conf_name).strip().lower() != "nan"
        }
        if mapping:
            return mapping, "team_conf_by_season"
    stats_path = root / "team_stats_2027.csv"
    if stats_path.exists():
        stats = pd.read_csv(stats_path)
        mapping = {
            str(team).strip(): str(conf_name).strip()
            for team, conf_name in zip(stats.get("TEAM", []), stats.get("CONF", []))
            if str(team).strip() and str(conf_name).strip() and str(conf_name).strip().lower() != "nan"
        }
        return mapping, "team_stats_2027"
    return {}, "team_conf_by_season"


def _conference_split(home: Any, away: Any, mapping: dict[str, str]) -> str:
    home_conf = mapping.get(str(home or "").strip())
    away_conf = mapping.get(str(away or "").strip())
    if not home_conf or not away_conf:
        return "Unknown"
    if home_conf == away_conf:
        return "Conference"
    return "Non-conference"


def _pick_line(row: pd.Series) -> float | None:
    line = pd.to_numeric(row.get("spread_or_total"), errors="coerce")
    if pd.notna(line) and float(line) != -999:
        return float(line)
    home_spread = _ncaab_market_spread(row)
    side = _ncaab_pick_side(row)
    if home_spread is None:
        return None
    if side == "Home":
        return float(home_spread)
    if side == "Away":
        return -float(home_spread)
    return None


def _close_for_pick(row: pd.Series, pick_side: str) -> float | None:
    close = pd.to_numeric(row.get("closing_spread"), errors="coerce")
    if pd.isna(close):
        return None
    if pick_side == "Home":
        return float(close)
    if pick_side == "Away":
        return -float(close)
    return None


def _prepare_shadow(frame: pd.DataFrame, conferences: dict[str, str]) -> pd.DataFrame:
    work = frame.copy()
    work["_side"] = work.apply(_ncaab_pick_side, axis=1)
    work["_edge"] = pd.to_numeric(work.apply(_ncaab_edge, axis=1), errors="coerce")
    work["_abs_edge"] = work["_edge"].abs()
    work["_pick_line"] = work.apply(_pick_line, axis=1)
    work["_role"] = work["_pick_line"].map(_dog_or_fav)
    work["_home_spread"] = work.apply(_ncaab_market_spread, axis=1)
    abs_market = pd.to_numeric(work["_home_spread"], errors="coerce").abs()
    abs_pick = pd.to_numeric(work["_pick_line"], errors="coerce").abs()
    work["_abs_spread"] = abs_market.where(abs_market.notna(), abs_pick)
    work["_band"] = work["_abs_spread"].map(_spread_band)
    work["_close_pick"] = work.apply(lambda row: _close_for_pick(row, row["_side"]), axis=1)
    work["_price"] = pd.to_numeric(work["market_odds_at_time"], errors="coerce") if "market_odds_at_time" in work.columns else pd.NA
    work["_clv"] = pd.to_numeric(work["clv_pts"], errors="coerce") if "clv_pts" in work.columns else pd.NA
    game_date = work["game_date"] if "game_date" in work.columns else pd.Series(pd.NA, index=work.index)
    work["_date"] = pd.to_datetime(
        game_date.where(game_date.notna(), work.get("date_generated")),
        errors="coerce",
    ).dt.date
    work["_game_type"] = [
        _conference_split(home, away, conferences)
        for home, away in zip(work["home_team"], work["away_team"])
    ]
    bucket = pd.cut(
        work["_abs_edge"],
        bins=[3, 4, 5, float("inf")],
        labels=SHADOW_EDGE_BUCKETS,
        right=False,
    )
    work["_edge_bucket"] = bucket.astype("object")
    work.loc[work["_edge_bucket"].isna(), "_edge_bucket"] = ""
    work["_edge_bucket"] = work["_edge_bucket"].astype(str).replace({"nan": ""})
    return work


def _group_stats(group: pd.DataFrame, profit_for_result: Callable[..., float] | None) -> dict:
    wins = int((group["result_clean"] == "W").sum()) if not group.empty else 0
    losses = int((group["result_clean"] == "L").sum()) if not group.empty else 0
    pushes = int((group["result_clean"] == "P").sum()) if not group.empty else 0
    decided = wins + losses
    plays = len(group)
    clv = pd.to_numeric(group["_clv"], errors="coerce") if not group.empty else pd.Series(dtype=float)
    known = clv.dropna()
    graded = group[group["result_clean"].isin(["W", "L", "P"])] if not group.empty else group
    profit_fn = profit_for_result or _shadow_profit
    hypo = 0.0
    if not graded.empty:
        hypo = float(
            graded.apply(
                lambda row: profit_fn(row.get("_price"), row.get("result_clean"), 10.0),
                axis=1,
            ).sum()
        )
    beat = f"{100.0 * float((known > 0).sum()) / len(known):.1f}%" if not known.empty else "—"
    return {
        "Plays": plays,
        "Record": f"{wins}-{losses}-{pushes}",
        SHADOW_WIN_COL: _win_cell(wins, decided, plays),
        "Avg CLV": f"{float(known.mean()):+.2f}" if not known.empty else "—",
        "% beat close": beat,
        "Hypo P/L": f"${hypo:+.2f}",
        "_small": plays < SHADOW_SMALL_N,
    }


def _show_stat_table(table: pd.DataFrame) -> None:
    if table.empty:
        st.caption("No plays.")
        return
    small = table["_small"].tolist() if "_small" in table.columns else [False] * len(table)
    display = table.drop(columns=["_small"], errors="ignore").reset_index(drop=True)

    def _gray(row: pd.Series) -> list[str]:
        if small[int(row.name)]:
            return ["color: #9a9a9a"] * len(row)
        return [""] * len(row)

    st.dataframe(display.style.apply(_gray, axis=1), use_container_width=True, hide_index=True)


def _labeled_table(
    specs: list[tuple[dict[str, str], pd.DataFrame]],
    label_cols: list[str],
    profit_for_result: Callable[..., float] | None,
    *,
    with_hypo: bool = False,
) -> None:
    stat_cols = ["Plays", "Record", SHADOW_WIN_COL, "Avg CLV", "% beat close"]
    if with_hypo:
        stat_cols.append("Hypo P/L")
    rows = []
    for labels, group in specs:
        stats = _group_stats(group, profit_for_result)
        rows.append({**labels, **{column: stats[column] for column in stat_cols}, "_small": stats["_small"]})
    _show_stat_table(pd.DataFrame(rows, columns=label_cols + stat_cols + ["_small"]))


def _shadow_chart(work: pd.DataFrame, profit_for_result: Callable[..., float] | None) -> None:
    """One cumulative P/L point per graded day. Hidden until seven such days exist."""
    profit_fn = profit_for_result or _shadow_profit
    graded = work[work["result_clean"].isin(["W", "L", "P"]) & work["_date"].notna()].copy()
    if not graded.empty:
        graded["_pnl"] = graded.apply(
            lambda row: profit_fn(row.get("_price"), row.get("result_clean"), 10.0),
            axis=1,
        )
        daily = graded.groupby("_date", as_index=False)["_pnl"].sum().sort_values("_date")
    else:
        daily = graded
    if len(daily) < 7:
        st.caption("Chart appears after 7 days of results")
        return
    daily["cumulative"] = daily["_pnl"].cumsum()
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=daily["_date"],
            y=daily["cumulative"],
            mode="lines+markers",
            line={"color": "#66bb6a", "width": 2},
            hovertemplate="%{x}<br>Hypo P/L $%{y:.2f}<extra></extra>",
            showlegend=False,
        )
    )
    figure.add_hline(
        y=0,
        line_width=1,
        line_dash="dash",
        line_color="rgba(255,255,255,.42)",
    )
    figure.update_layout(
        height=280,
        margin={"t": 16, "b": 28, "l": 48, "r": 16},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.03)",
        showlegend=False,
        font={"color": "rgba(255,255,255,.75)", "size": 11},
        xaxis={"gridcolor": "rgba(255,255,255,.06)", "type": "date"},
        yaxis={
            "title": "Hypo P/L ($)",
            "gridcolor": "rgba(255,255,255,.06)",
            "zeroline": False,
        },
    )
    st.plotly_chart(figure, use_container_width=True)


def _render_shadow_2027(
    frame: pd.DataFrame,
    profit_for_result: Callable[..., float] | None,
) -> None:
    """2026-27 shadow detail. The 2025-26 section does not use this."""
    st.markdown("#### Shadow")
    if frame.empty:
        st.caption("No plays in this season.")
        return
    conferences, conf_source = _load_conference_2027()
    work = _prepare_shadow(frame, conferences)
    stats = _group_stats(work, profit_for_result)
    st.caption(
        "Hypothetical P/L is $10 flat at the pick price and is not part of the record P/L. "
        f"Win % uses {SHADOW_BREAKEVEN:.1f}% as breakeven at -110. "
        f"Rows with fewer than {SHADOW_SMALL_N} plays are gray and marked small sample. "
        "% beat close is CLV greater than 0."
    )
    cols = st.columns(5)
    cols[0].metric("Record", stats["Record"])
    cols[1].metric("Plays", stats["Plays"])
    cols[2].metric("Hypo P/L", stats["Hypo P/L"])
    cols[3].metric("Avg CLV", stats["Avg CLV"])
    cols[4].metric("% beat close", stats["% beat close"])
    pending = int(work["result_clean"].isna().sum())
    if pending:
        st.caption(f"{pending} pending.")
    if stats["_small"]:
        st.caption(f"Small sample: {stats['Plays']} plays.")

    st.markdown("**Blended edge**")
    edge_specs = []
    for label in SHADOW_EDGE_BUCKETS:
        edge_specs.append(({"Edge": label}, work[work["_edge_bucket"] == label]))
    edge_specs.append(({"Edge": "Total"}, work[work["_edge_bucket"].isin(SHADOW_EDGE_BUCKETS)]))
    _labeled_table(edge_specs, ["Edge"], profit_for_result)
    missing_edge = int((~work["_edge_bucket"].isin(SHADOW_EDGE_BUCKETS)).sum())
    if missing_edge:
        st.caption(f"{missing_edge} play(s) are under a 3-point blended edge and are outside these buckets.")

    st.markdown("**Home vs away**")
    side_specs = [({"Side": label}, work[work["_side"] == label]) for label in ("Home", "Away")]
    other_side = work[~work["_side"].isin(["Home", "Away"])]
    if not other_side.empty:
        side_specs.append(({"Side": "Unknown"}, other_side))
    side_specs.append(({"Side": "Total"}, work))
    _labeled_table(side_specs, ["Side"], profit_for_result)

    st.markdown("**Spread bands**")
    st.caption("Absolute market spread. 5, 10, and 15 start the next band. Dog and favorite use the pick's line.")
    band_specs = []
    for band in SHADOW_BANDS:
        for role in SHADOW_ROLES:
            part = work[(work["_band"] == band) & (work["_role"] == role)]
            band_specs.append(({"Band": band, "Dog / fav": role}, part))
        pickem = work[(work["_band"] == band) & (work["_role"] == "Pick'em")]
        if not pickem.empty:
            band_specs.append(({"Band": band, "Dog / fav": "Pick'em"}, pickem))
    assigned = work["_band"].isin(SHADOW_BANDS) & work["_role"].isin(SHADOW_ROLES + ["Pick'em"])
    leftover = work[~assigned]
    if not leftover.empty:
        band_specs.append(({"Band": "Unknown", "Dog / fav": ""}, leftover))
    band_specs.append(({"Band": "Total", "Dog / fav": ""}, work))
    _labeled_table(band_specs, ["Band", "Dog / fav"], profit_for_result)

    st.markdown("**Conference vs non-conference**")
    if conf_source == "team_conf_by_season":
        st.caption("Same conference in team_conf_by_season for 2027 is a conference game.")
    else:
        st.caption(
            "team_conf_by_season has no 2027 rows yet. Conference is the CONF column in team_stats_2027, "
            "the same Barttorvik source. Same conference on both teams is a conference game."
        )
    conf_specs = []
    for label in ("Conference", "Non-conference"):
        conf_specs.append(({"Split": label}, work[work["_game_type"] == label]))
    unknown_conf = work[work["_game_type"] == "Unknown"]
    if not unknown_conf.empty:
        conf_specs.append(({"Split": "Unknown"}, unknown_conf))
    conf_specs.append(({"Split": "Total"}, work))
    _labeled_table(conf_specs, ["Split"], profit_for_result)

    st.markdown("**Threshold what-if**")
    st.caption("Each row keeps plays whose absolute blended edge is at least that number. Price is the pick price.")
    threshold_rows = []
    for minimum in (3, 4, 5):
        part = work[work["_abs_edge"] >= minimum]
        stats_row = _group_stats(part, profit_for_result)
        threshold_rows.append(
            {
                "Min edge": minimum,
                "Plays": stats_row["Plays"],
                "Record": stats_row["Record"],
                SHADOW_WIN_COL: stats_row[SHADOW_WIN_COL],
                "Hypo P/L": stats_row["Hypo P/L"],
                "Avg CLV": stats_row["Avg CLV"],
                "% beat close": stats_row["% beat close"],
                "_small": stats_row["_small"],
            }
        )
    _show_stat_table(pd.DataFrame(threshold_rows))

    st.markdown("**Hypothetical P/L**")
    _shadow_chart(work, profit_for_result)

    st.markdown("**Plays**")
    dated = work[work["_date"].notna()]
    if dated.empty:
        start = end = date.today()
    else:
        start = min(dated["_date"])
        end = max(dated["_date"])
    edge_options = list(SHADOW_EDGE_BUCKETS)
    if (work["_edge_bucket"] == "").any():
        edge_options.append("Under 3")
    filter_cols = st.columns(4)
    picked_dates = filter_cols[0].date_input(
        "Date range",
        value=(start, end),
        key="ncaab_shadow_2027_dates",
    )
    picked_bands = filter_cols[1].multiselect(
        "Spread band",
        SHADOW_BANDS,
        default=SHADOW_BANDS,
        key="ncaab_shadow_2027_bands",
    )
    picked_sides = filter_cols[2].multiselect(
        "Side",
        ["Home", "Away"],
        default=["Home", "Away"],
        key="ncaab_shadow_2027_sides",
    )
    picked_edges = filter_cols[3].multiselect(
        "Edge bucket",
        edge_options,
        default=edge_options,
        key="ncaab_shadow_2027_edges",
    )
    view = work
    if isinstance(picked_dates, (list, tuple)) and len(picked_dates) == 2:
        dates = pd.to_datetime(view["_date"], errors="coerce")
        view = view[dates.between(pd.Timestamp(picked_dates[0]), pd.Timestamp(picked_dates[1]))]
    elif isinstance(picked_dates, date):
        view = view[view["_date"] == picked_dates]
    view = view[view["_band"].isin(picked_bands)]
    view = view[view["_side"].isin(picked_sides)]
    edge_keep = set(picked_edges)
    if "Under 3" in edge_keep:
        edge_keep.add("")
    view = view[view["_edge_bucket"].isin(edge_keep)]
    if view.empty:
        st.caption("No plays match these filters.")
        return
    table = view.copy()
    table["Date"] = table["_date"].astype(str)
    table["Game"] = table["away_team"].astype(str) + " @ " + table["home_team"].astype(str)
    table["Pick"] = table["recommended_side"].astype(str)
    table["Edge"] = [
        "—" if pd.isna(edge) else (f"{float(edge):.2f} {side}".strip() if side else f"{float(edge):.2f}")
        for edge, side in zip(table["_abs_edge"], table["_side"])
    ]
    table["Pick line"] = table["_pick_line"].map(_fmt_signed_line)
    table["Close"] = table["_close_pick"].map(_fmt_signed_line)
    table["Price"] = table["_price"].map(_fmt_american)
    table["Band"] = table["_band"].replace({"": "—"})
    table["Side"] = table["_side"].replace({"": "—"})
    table["Game type"] = table["_game_type"]
    table["CLV"] = table["_clv"].map(lambda value: "—" if pd.isna(value) else f"{float(value):+.2f}")
    table["Result"] = table["result_clean"].fillna("Pending")
    show_cols = ["Date", "Game", "Pick", "Edge", "Pick line", "Close", "Price", "Band", "Side", "Game type", "CLV", "Result"]
    ordered = table.sort_values(["_date", "_abs_edge"], ascending=[False, False])
    st.dataframe(ordered[show_cols], use_container_width=True, hide_index=True)


def render_ncaab_record(
    clear_history_cache: Callable[[], None],
    profit_for_result: Callable[[Any, str, float], float] | None = None,
) -> None:
    """Season record for NCAAB. Shadow and live are separate. The 30-day window is not used."""
    st.subheader("NCAAB Record")
    st.caption(
        "2025-26 is the v1 model (pre-rebuild). 2026-27 shadow is separate and is not in P/L."
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "grade_ncaab_shadow.py"
    if st.button(
        "Auto-grade NCAAB",
        type="primary",
        key="ncaab_autograde",
        help="Run grade_ncaab_shadow.py. Uses the pick-time Odds API line and fills CLV from the stored close.",
    ):
        with st.spinner("Grading shadow plays…"):
            try:
                run = subprocess.run(
                    [sys.executable, str(script)],
                    cwd=str(script.parent.parent),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                st.error("NCAAB auto-grade timed out after 60 seconds.")
                return
            except OSError as exc:
                st.error(f"Could not start grade_ncaab_shadow.py: {exc}")
                return
        if run.returncode != 0:
            detail = ((run.stdout or "") + "\n" + (run.stderr or "")).strip()
            st.error(detail[-1500:] or f"grade_ncaab_shadow.py exited {run.returncode}.")
            return
        clear_history_cache()
        st.success((run.stdout or "Graded.").strip())
        st.rerun()

    if profit_for_result is not None:
        season_lines = _ncaab_record_lines(load_play_history(), profit_for_result)
        live_lines = [line for line in season_lines if line["counts_toward_pl"]]
        combined_wins = sum(line["wins"] for line in live_lines)
        combined_losses = sum(line["losses"] for line in live_lines)
        combined_pushes = sum(line["pushes"] for line in live_lines)
        combined_pl = sum(line["pl"] or 0 for line in live_lines)
        rows = []
        for line in season_lines:
            if line["counts_toward_pl"]:
                pl = f"${line['pl']:+.2f}"
            else:
                hypo = line.get("hypothetical_pl")
                pl = "not in P/L" if hypo is None else f"not in P/L · hypo ${hypo:+.2f}"
            rows.append(
                {
                    "Line": line["label"],
                    "Record": f"{line['wins']}-{line['losses']}-{line['pushes']}",
                    "P/L": pl,
                }
            )
        rows.append(
            {
                "Line": "Combined (live only)",
                "Record": f"{combined_wins}-{combined_losses}-{combined_pushes}",
                "P/L": f"${combined_pl:+.2f}",
            }
        )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    choices = [NCAAB_SEASON_LABELS[season] for season, _start, _end in NCAAB_RECORD_SEASONS]
    choice = st.radio("Season", choices, index=1, horizontal=True)
    season_year = next(year for year, label in NCAAB_SEASON_LABELS.items() if label == choice)
    start, end = next((start, end) for year, start, end in NCAAB_RECORD_SEASONS if year == season_year)
    st.caption(f"{start.isoformat()} through {end.isoformat()}. Season is the game date, not the day the play was logged.")
    if season_year == 2026:
        st.caption("v1 model (pre-rebuild). These results used the old feature set.")
    else:
        st.caption("Shadow does not count toward P/L. The hypothetical next to it is $10 flat at the pick price.")
    history = _ncaab_rows(load_play_history())
    history = history[history["_season"] == season_year] if not history.empty else history
    if history.empty:
        st.info("No NCAAB plays in this season.")
        return
    shadow_mask = _ncaab_is_shadow(history)
    if season_year == 2027:
        _render_shadow_2027(history[shadow_mask], profit_for_result)
    else:
        _render_ncaab_group("Shadow", history[shadow_mask], shadow=True)
    _render_ncaab_group("Live", history[~shadow_mask], shadow=False)
