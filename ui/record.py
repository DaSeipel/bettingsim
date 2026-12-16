"""Overall record tab body."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from engine.play_history import load_play_history
from ui.config import season_bounds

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
    for sport in ("MLB", "NCAAB"):
        start, end = season_bounds(sport, on_date)
        window = cleaned[
            _sport_mask(cleaned, sport) & generated_dates.between(start, min(end, on_date))
        ].copy()
        if window.empty:
            continue
        # MLB Overall row must match the MLB Record tab tracked universe (not all season rows).
        resolved_results: tuple[str, ...] = ("W", "L", "P")
        sport_start = start
        if sport == "MLB":
            window = _filter_mlb_tracked_universe(window)
            resolved_results = ("W", "L")  # MLB tab headline excludes pushes
            sport_start = max(start, MLB_PIPELINE_START_DATE)
        if window.empty:
            continue
        resolved, total, roi = _fixed_pl(
            window, profit_for_result, results=resolved_results
        )
        resolved_frames.append(resolved)
        included_starts.append(sport_start)
        sport_summaries[sport] = {
            "frame": resolved,
            "plays": len(window),
            "wins": int((resolved["result_clean"] == "W").sum()) if not resolved.empty else 0,
            "losses": int((resolved["result_clean"] == "L").sum()) if not resolved.empty else 0,
            "pushes": int((resolved["result_clean"] == "P").sum()) if not resolved.empty else 0,
            "pl": total,
            "roi": roi,
            "start_date": sport_start,
            "end_date": min(end, on_date),
        }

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


def render_overall_record(
    history: pd.DataFrame,
    *,
    profit_for_result: Callable[[Any, str, float], float],
) -> None:
    st.subheader("Overall Record")
    summary = calculate_record_summary(
        history, profit_for_result=profit_for_result
    )
    resolved = summary["frame"]
    columns = st.columns(4)
    columns[0].metric(
        "Record",
        f"{summary['wins']}-{summary['losses']}-{summary['pushes']}",
    )
    columns[1].metric("P/L", f"${summary['pl']:+.2f}")
    columns[2].metric("ROI", f"{summary['roi']:+.1f}%")
    columns[3].metric("Resolved plays", len(resolved))
    if resolved.empty:
        st.caption("No resolved plays yet.")
        return
    by_sport = []
    for sport, sport_summary in summary["sports"].items():
        by_sport.append(
            {
                "Sport": sport,
                "W-L": f"{sport_summary['wins']}-{sport_summary['losses']}",
                "P/L": f"${sport_summary['pl']:+.2f}",
                "ROI": f"{sport_summary['roi']:+.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(by_sport), use_container_width=True, hide_index=True)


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


def render_ncaab_record(clear_history_cache: Callable[[], None]) -> None:
    """Season record for NCAAB. Shadow and live are separate. The 30-day window is not used."""
    st.subheader("NCAAB Record")
    st.caption("Shadow and live are scored apart. Cover probability and Kelly stay off this record.")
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

    choice = st.radio("Season", list(NCAAB_SEASONS), index=1, horizontal=True)
    start, end = NCAAB_SEASONS[choice]
    st.caption(f"{start.isoformat()} through {end.isoformat()}. The April 6, 2026 title game closes 2025-26.")
    history = load_play_history(from_date=start, to_date=end)
    if history.empty:
        st.info("No NCAAB plays in this season.")
        return
    history = history.copy()
    sport = history["sport"].astype(str).str.strip().str.upper()
    history = history[sport.str.startswith("NCAAB") & ~sport.str.contains("TOTAL")]
    if history.empty:
        st.info("No NCAAB plays in this season.")
        return
    history["result_clean"] = history["result"].apply(
        lambda value: str(value).strip().upper() if value is not None and not pd.isna(value) and str(value).strip() else None
    )
    history = history[history["result_clean"] != "V"]
    history = history.sort_values("play_id").drop_duplicates(
        ["date_generated", "home_team", "away_team", "recommended_side"],
        keep="last",
    )
    if choice == "2025-26":
        st.caption("Rows dated after the April 6, 2026 title game are void and left out.")
    shadow_mask = _ncaab_is_shadow(history)
    _render_ncaab_group("Shadow", history[shadow_mask], shadow=True)
    _render_ncaab_group("Live", history[~shadow_mask], shadow=False)
