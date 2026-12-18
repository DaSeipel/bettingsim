"""TODAY tab: today's locked NCAAB card, last night, and the shadow record."""

from __future__ import annotations

import html
import json
import sqlite3
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from engine.odds_quota import get_quota_status
from ui.record import (
    _close_for_pick,
    _conference_split,
    _load_conference_2027,
    _ncaab_edge,
    _ncaab_is_shadow,
    _ncaab_market_spread,
    _ncaab_pick_side,
    _ncaab_rows,
    _pick_line,
    _shadow_profit,
    _spread_band,
    calculate_record_summary,
    record_lines_table,
)

EASTERN = ZoneInfo("America/New_York")
ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "data" / "cache" / "ncaab_picks_lock.json"
SKIP_PATH = ROOT / "data" / "cache" / "ncaab_slate_skips.json"
DECISION_LOG = ROOT / "data" / "cache" / "ncaab_decision_log" / "all_decisions.csv"
ODDS_DB = ROOT / "data" / "odds.db"
NAME_MAP = ROOT / "data" / "ncaab" / "team_name_map.csv"
REVIEW_DAY = date(2027, 1, 15)
REVIEW_PLAYS = 150
GRAY = "rgba(255,255,255,.45)"
ACCENT = "#7ec8e3"
GREEN = "#66bb6a"
RED = "#ef5350"
SNAPSHOT_TIMES = (time(18, 30), time(21, 30))


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


def _signed_currency(value: float) -> str:
    sign = "+" if value > 0 else ("-" if value < 0 else "")
    return f"{sign}${abs(value):,.2f}"


def _fmt_line(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "—"
    if number > 0:
        return f"+{number:.1f}"
    if number < 0:
        return f"{number:.1f}"
    return "0"


def _fmt_american(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "—"
    whole = int(round(number))
    return f"+{whole}" if whole > 0 else str(whole)


def _clock(moment: datetime) -> str:
    local = moment.astimezone(EASTERN)
    return local.strftime("%-I:%M %p")


def _play_day(row: pd.Series) -> date | None:
    raw = row.get("game_date")
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or not str(raw).strip():
        raw = row.get("date_generated")
    parsed = pd.to_datetime(raw, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _job_failed(kind: str) -> bool:
    """Latest launchd run only. An older error left in the stderr file does not count."""
    log = _read_text(ROOT / "data" / "cache" / f"ncaab_schedule_{kind}.log")
    err = _read_text(ROOT / "data" / "cache" / f"ncaab_schedule_{kind}.err")
    if kind == "lock":
        start = log.rfind("=== fetch_barttorvik")
        success = "Locked picks"
    elif kind == "late_lock":
        start = log.rfind("=== fetch_ncaab_odds")
        success = "Locked picks"
    else:
        start = log.rfind("=== fetch_ncaab_season_games")
        if start < 0:
            start = log.rfind("=== grade_ncaab_shadow")
        success = "Graded against"
    tail = log[start:] if start >= 0 else log
    stdout_failed = "Traceback" in tail or "\nFAILED " in tail or tail.startswith("FAILED ")
    stdout_ok = success in tail and not stdout_failed
    if stdout_ok:
        return False
    err_tail = err[-2500:]
    return any(token in err_tail for token in ("Traceback", "Operation not permitted", "FAILED "))


def _load_lock() -> dict:
    if not LOCK_PATH.exists():
        return {}
    try:
        payload = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _lock_status(now: datetime) -> tuple[str, str, str]:
    """Return pill class, mark, and label. Amber only after 11:15 ET with no lock."""
    local = now.astimezone(EASTERN)
    today = local.date()
    lock = _load_lock()
    locked_at = None
    raw = str(lock.get("locked_at") or "")
    if raw:
        try:
            locked_at = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            locked_at = None
    locked_today = str(lock.get("game_date") or "") == today.isoformat()
    if _job_failed("lock"):
        return "pill pill--bad", "✗", "Lock failed"
    if _job_failed("late_lock"):
        return "pill pill--bad", "✗", "Late lock failed"
    if locked_today and locked_at is not None:
        return "pill pill--ok", "✓", f"Lock {_clock(locked_at)}"
    if local.time() >= time(11, 15):
        return "pill pill--warn", "✗", "No lock"
    return "pill", "·", "Lock 11:00 AM"


def _grade_status(now: datetime) -> tuple[str, str, str]:
    local = now.astimezone(EASTERN)
    log_path = ROOT / "data" / "cache" / "ncaab_schedule_grade.log"
    ran_today = False
    ran_at = None
    if log_path.exists():
        ran_at = datetime.fromtimestamp(log_path.stat().st_mtime, EASTERN)
        ran_today = ran_at.date() == local.date()
    if _job_failed("grade"):
        return "pill pill--bad", "✗", "Grade failed"
    if ran_today and ran_at is not None and "Graded against" in _read_text(log_path):
        return "pill pill--ok", "✓", f"Grade {_clock(ran_at)}"
    if local.time() < time(9, 15):
        return "pill", "·", "Grade 9:00 AM"
    return "pill", "✗", "Grade not run"


def _next_snapshot(now: datetime) -> str:
    local = now.astimezone(EASTERN)
    for slot in SNAPSHOT_TIMES:
        candidate = datetime.combine(local.date(), slot, EASTERN)
        if candidate > local:
            return candidate.strftime("%-I:%M %p")
    tomorrow = datetime.combine(local.date() + timedelta(days=1), SNAPSHOT_TIMES[0], EASTERN)
    return tomorrow.strftime("%-I:%M %p")


def _credits() -> tuple[int | None, bool]:
    remaining = get_quota_status().get("requests_remaining")
    try:
        count = int(remaining)
    except (TypeError, ValueError):
        return None, False
    return count, count < 100


def _name_map() -> dict[str, str]:
    if not NAME_MAP.exists():
        return {}
    frame = pd.read_csv(NAME_MAP)
    if "odds_api_name" not in frame.columns or "barttorvik_name" not in frame.columns:
        return {}
    return {
        str(odds).strip(): str(bart).strip()
        for odds, bart in zip(frame["odds_api_name"], frame["barttorvik_name"])
        if str(odds).strip() and str(bart).strip()
    }


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _scored_today(today: date) -> list[dict]:
    """Latest decision-log row per game scored on this slate date."""
    if not DECISION_LOG.exists():
        return []
    frame = pd.read_csv(DECISION_LOG)
    if frame.empty or "game_date" not in frame.columns:
        return []
    frame = frame[frame["game_date"].astype(str).str.slice(0, 10) == today.isoformat()].copy()
    if frame.empty:
        return []
    frame["_ts"] = frame["run_timestamp"].astype(str) if "run_timestamp" in frame.columns else ""
    if "event_id" in frame.columns:
        frame["_key"] = frame["event_id"].fillna("").astype(str).str.strip()
        missing = frame["_key"].eq("")
        frame.loc[missing, "_key"] = (
            frame.loc[missing, "away_team"].astype(str) + "|" + frame.loc[missing, "home_team"].astype(str)
        )
    else:
        frame["_key"] = frame["away_team"].astype(str) + "|" + frame["home_team"].astype(str)
    frame = frame.sort_values("_ts").drop_duplicates("_key", keep="last")
    return frame.to_dict("records")


def _lean_side(row: dict) -> str:
    side = str(row.get("pick_side") or "").strip()
    if side in {"Home", "Away"}:
        return side
    edge = _number(row.get("blended_edge"))
    if edge is None or edge == 0:
        return ""
    return "Home" if edge > 0 else "Away"


def _commence_by_event() -> dict[str, Any]:
    if not ODDS_DB.exists():
        return {}
    query = """
        SELECT s.event_id, s.commence_time
        FROM ncaab_market_snapshots AS s
        INNER JOIN (
            SELECT event_id, MAX(captured_at) AS captured_at
            FROM ncaab_market_snapshots
            GROUP BY event_id
        ) AS latest
          ON s.event_id = latest.event_id AND s.captured_at = latest.captured_at
    """
    try:
        conn = sqlite3.connect(ODDS_DB)
        rows = conn.execute(query).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return {str(event): commence for event, commence in rows if event}


def _latest_lines() -> dict[tuple[str, str], dict]:
    """Latest snapshot per event, keyed by Barttorvik away/home names."""
    if not ODDS_DB.exists():
        return {}
    mapping = _name_map()

    def bart(name: str) -> str:
        text = str(name or "").strip()
        return mapping.get(text, text)

    query = """
        SELECT s.away_team, s.home_team, s.home_spread, s.commence_time, s.captured_at
        FROM ncaab_market_snapshots AS s
        INNER JOIN (
            SELECT event_id, MAX(captured_at) AS captured_at
            FROM ncaab_market_snapshots
            GROUP BY event_id
        ) AS latest
          ON s.event_id = latest.event_id AND s.captured_at = latest.captured_at
    """
    try:
        conn = sqlite3.connect(ODDS_DB)
        rows = conn.execute(query).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        try:
            conn.close()
        except Exception:
            pass
    lines = {}
    for away, home, home_spread, commence, captured in rows:
        lines[(bart(away), bart(home))] = {
            "home_spread": home_spread,
            "commence_time": commence,
            "captured_at": captured,
        }
    return lines


def _dated(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    out["_day"] = out.apply(_play_day, axis=1)
    return out


def _card_rows(history: pd.DataFrame, today: date) -> pd.DataFrame:
    """NCAAB rows, shadow included, for the lock date when that date is today."""
    lock = _load_lock()
    if str(lock.get("game_date") or "") != today.isoformat():
        return history.iloc[0:0].copy()
    frame = _dated(_ncaab_rows(history))
    if frame.empty:
        return frame
    return frame[frame["_day"] == today].copy()


def _shadow_frame(history: pd.DataFrame) -> pd.DataFrame:
    frame = _dated(_ncaab_rows(history))
    if frame.empty:
        return frame
    season = pd.to_numeric(frame["_season"], errors="coerce")
    shadow = _ncaab_is_shadow(frame)
    return frame[(season == 2027) & shadow].copy()


def _row_profit(row: pd.Series, profit_for_result: Callable[..., float] | None) -> float:
    result = str(row.get("result_clean") or "").strip().upper()
    if result not in {"W", "L", "P"}:
        return 0.0
    profit = profit_for_result or _shadow_profit
    return float(profit(row.get("market_odds_at_time"), result, 10.0))


def _needs_results(history: pd.DataFrame, today: date) -> pd.DataFrame:
    """NCAAB rows before today with no result. Archived MLB and voids are excluded."""
    if history.empty or "sport" not in history.columns:
        return history.iloc[0:0].copy()
    sport = history["sport"].astype(str).str.strip().str.upper()
    frame = history[sport.str.startswith("NCAAB") & ~sport.str.contains("TOTAL")].copy()
    if frame.empty:
        return frame
    result = frame["result"].apply(
        lambda value: str(value).strip().upper() if value is not None and not pd.isna(value) and str(value).strip() else ""
    )
    frame = frame[result.eq("")].copy()
    frame["_day"] = frame.apply(_play_day, axis=1)
    return frame[frame["_day"].notna() & (frame["_day"] < today)].copy()


def _decorate_card(frame: pd.DataFrame, lines: dict[tuple[str, str], dict]) -> pd.DataFrame:
    if frame.empty:
        return frame
    work = frame.copy()
    work["_side"] = work.apply(_ncaab_pick_side, axis=1)
    work["_edge"] = pd.to_numeric(work.apply(_ncaab_edge, axis=1), errors="coerce")
    work["_pick_line"] = work.apply(_pick_line, axis=1)
    work["_home_spread"] = work.apply(_ncaab_market_spread, axis=1)
    work["_band"] = pd.to_numeric(work["_home_spread"], errors="coerce").abs().map(_spread_band)
    conferences, _source = _load_conference_2027()
    work["_game_type"] = [
        _conference_split(home, away, conferences)
        for home, away in zip(work["home_team"], work["away_team"])
    ]
    tips = []
    current_lines = []
    moves = []
    for row in work.itertuples(index=True):
        quote = lines.get((str(row.away_team), str(row.home_team)))
        side = work.at[row.Index, "_side"]
        lock_line = _number(work.at[row.Index, "_pick_line"])
        if not quote:
            tips.append(pd.NaT)
            current_lines.append(None)
            moves.append(None)
            continue
        tips.append(pd.to_datetime(quote.get("commence_time"), utc=True, errors="coerce"))
        home_now = _number(quote.get("home_spread"))
        if home_now is None or side not in {"Home", "Away"} or lock_line is None:
            current_lines.append(None)
            moves.append(None)
            continue
        current = home_now if side == "Home" else -home_now
        current_lines.append(current)
        moves.append(lock_line - current)
    work["_tip"] = tips
    work["_current"] = current_lines
    work["_move"] = moves
    return work.sort_values(["_tip", "home_team"], na_position="last")


def _header(now: datetime) -> None:
    local = now.astimezone(EASTERN)
    lock_class, lock_mark, lock_label = _lock_status(now)
    grade_class, grade_mark, grade_label = _grade_status(now)
    credits, low_credits = _credits()
    credit_class = "pill pill--warn" if low_credits else "pill"
    credit_label = "Credits —" if credits is None else f"{credits} credits"
    pills = (
        f'<span class="{lock_class}">{html.escape(lock_mark)} {html.escape(lock_label)}</span>'
        f'<span class="{grade_class}">{html.escape(grade_mark)} {html.escape(grade_label)}</span>'
        f'<span class="pill">Next snapshot {_next_snapshot(now)}</span>'
        f'<span class="{credit_class}">{html.escape(credit_label)}</span>'
    )
    st.markdown(
        '<div class="today-head">'
        '<div>'
        '<div class="today-title">Bobby Bottle\'s Betting Model</div>'
        f'<div class="today-date">{local.strftime("%A, %B %-d, %Y")}</div>'
        "</div>"
        f'<div class="today-pills">{pills}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _pending_banner(rows: pd.DataFrame) -> None:
    if rows.empty:
        return
    items = []
    ordered = rows.sort_values("_day")
    for row in ordered.itertuples(index=True):
        day_value = ordered.at[row.Index, "_day"]
        day = day_value.isoformat() if day_value else ""
        matchup = f"{row.away_team} @ {row.home_team}"
        items.append(f"<li>{html.escape(day)} {html.escape(matchup)}</li>")
    st.markdown(
        '<div class="pending-note">'
        f"<strong>{len(rows)} NCAAB play(s) still need a result</strong>"
        f"<ul>{''.join(items)}</ul>"
        "</div>",
        unsafe_allow_html=True,
    )
    components.html(
        """
        <a href="#" onclick="
          const doc = window.parent.document;
          const clickTab = (label) => {
            const tab = [...doc.querySelectorAll('[role=tab]')].find(
              (node) => (node.innerText || '').trim() === label
            );
            if (tab) tab.click();
          };
          clickTab('RECORD');
          setTimeout(() => {
            clickTab('Mark Results');
            const anchor = doc.getElementById('mark-results-section');
            if (anchor) anchor.scrollIntoView();
          }, 60);
          return false;
        ">Open Mark Results</a>
        """,
        height=28,
    )


def _kpis(
    card: pd.DataFrame,
    shadow: pd.DataFrame,
    today: date,
    profit_for_result: Callable[..., float] | None,
) -> None:
    plays = len(card)
    if plays:
        edges = pd.to_numeric(card["_edge"], errors="coerce").abs()
        best_index = edges.idxmax()
        best_edge = float(edges.loc[best_index])
        best_side = str(card.loc[best_index, "_side"] or "")
        best_label = f"{best_edge:.2f} {best_side}".strip()
    else:
        best_label = "—"
    graded = shadow[shadow["result_clean"].isin(["W", "L", "P"])] if not shadow.empty else shadow
    wins = int((graded["result_clean"] == "W").sum()) if not graded.empty else 0
    losses = int((graded["result_clean"] == "L").sum()) if not graded.empty else 0
    pushes = int((graded["result_clean"] == "P").sum()) if not graded.empty else 0
    hypo = float(graded.apply(lambda row: _row_profit(row, profit_for_result), axis=1).sum()) if not graded.empty else 0.0
    yesterday = today - timedelta(days=1)
    yday = graded[graded["_day"] == yesterday] if not graded.empty else graded
    yday_pl = float(yday.apply(lambda row: _row_profit(row, profit_for_result), axis=1).sum()) if not yday.empty else 0.0
    clv = pd.to_numeric(shadow["clv_pts"], errors="coerce") if not shadow.empty and "clv_pts" in shadow.columns else pd.Series(dtype=float)
    known = clv.dropna()
    beat = f"{100.0 * float((known > 0).sum()) / len(known):.1f}%" if not known.empty else "—"
    days_left = max(0, (REVIEW_DAY - today).days)
    shadow_n = len(shadow)
    delta_class = "kpi-delta--up" if yday_pl > 0 else ("kpi-delta--down" if yday_pl < 0 else "")
    cards = [
        ("Plays today", str(plays), ""),
        ("Best edge", best_label, ""),
        ("Shadow record", f"{wins}-{losses}-{pushes}", "2026-27"),
        ("Hypo P/L", _signed_currency(hypo), f"{yday_pl:+.2f}"),
        ("% beat close", beat, ""),
        ("Review progress", f"{shadow_n} / {REVIEW_PLAYS}", f"{days_left} days left"),
    ]
    cells = []
    for label, value, sub in cards:
        sub_html = ""
        if sub:
            klass = f"kpi-sub {delta_class}" if label == "Hypo P/L" else "kpi-sub"
            sub_html = f'<div class="{klass}">{html.escape(sub)}</div>'
        cells.append(
            '<div class="kpi">'
            f'<div class="kpi-label">{html.escape(label)}</div>'
            f'<div class="kpi-value">{html.escape(value)}</div>'
            f"{sub_html}"
            "</div>"
        )
    st.markdown(f'<div class="kpi-row">{"".join(cells)}</div>', unsafe_allow_html=True)


def _near_misses(today: date) -> tuple[int, list[dict]]:
    scored = _scored_today(today)
    commence = _commence_by_event()
    misses = []
    for row in scored:
        if _truthy(row.get("is_play")):
            continue
        edge = _number(row.get("blended_edge"))
        if edge is None or not (2 <= abs(edge) <= 3):
            continue
        side = _lean_side(row)
        home_line = _number(row.get("market_spread"))
        line = None
        if home_line is not None and side == "Home":
            line = home_line
        elif home_line is not None and side == "Away":
            line = -home_line
        tip = pd.to_datetime(commence.get(str(row.get("event_id") or "").strip()), utc=True, errors="coerce")
        misses.append({**row, "_side": side, "_line": line, "_edge": edge, "_tip": tip})
    misses.sort(key=lambda row: (pd.isna(row["_tip"]), row["_tip"] if not pd.isna(row["_tip"]) else pd.Timestamp.max, -abs(row["_edge"])))
    return len(scored), misses


def _near_miss_table(misses: list[dict]) -> None:
    st.markdown('<div class="section-heading">Near misses</div>', unsafe_allow_html=True)
    if not misses:
        st.markdown('<div class="empty-line">No games with an edge from 2 to 3.</div>', unsafe_allow_html=True)
        return
    body = []
    for row in misses:
        tip = row["_tip"]
        tip_label = "—" if pd.isna(tip) else tip.tz_convert(EASTERN).strftime("%-I:%M %p")
        side = row["_side"] or "—"
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('away_team')))} @ {html.escape(str(row.get('home_team')))}</td>"
            f"<td class='num'>{html.escape(tip_label)}</td>"
            f"<td>{html.escape(side)}</td>"
            f"<td class='num'>{html.escape(_fmt_line(row['_line']))}</td>"
            f"<td class='num'>{abs(row['_edge']):.2f}</td>"
            "</tr>"
        )
    st.markdown(
        '<div class="card-table-wrap"><table class="card-table">'
        "<thead><tr><th>Game</th><th>Tip</th><th>Side</th><th>Line</th><th>Edge</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _today_table(card: pd.DataFrame, today: date) -> None:
    st.markdown('<div class="section-heading">Today’s card</div>', unsafe_allow_html=True)
    if card.empty:
        scored, misses = _near_misses(today)
        st.markdown(
            f'<div class="empty-line">{scored} games scored · 0 qualified</div>',
            unsafe_allow_html=True,
        )
        _near_miss_table(misses)
        return
    body = []
    for row in card.itertuples(index=True):
        tip = card.at[row.Index, "_tip"]
        tip_label = "TBD" if pd.isna(tip) else tip.tz_convert(EASTERN).strftime("%-I:%M %p")
        move = _number(card.at[row.Index, "_move"])
        current_line = card.at[row.Index, "_current"]
        if move is None:
            current = "—"
        else:
            color = GREEN if move > 0 else (RED if move < 0 else "inherit")
            current = (
                f"{html.escape(_fmt_line(current_line))} "
                f'<span style="color:{color}">{move:+.1f}</span>'
            )
        edge = _number(card.at[row.Index, "_edge"])
        side = str(card.at[row.Index, "_side"] or "")
        edge_label = "—" if edge is None else f"{abs(edge):.2f} {side}".strip()
        band = card.at[row.Index, "_band"] or "—"
        kind_raw = card.at[row.Index, "_game_type"]
        kind = "Conf" if kind_raw == "Conference" else ("Non-conf" if kind_raw == "Non-conference" else "—")
        body.append(
            "<tr>"
            f"<td class='num'>{html.escape(tip_label)}</td>"
            f"<td>{html.escape(str(row.away_team))} @ {html.escape(str(row.home_team))}</td>"
            f"<td>{html.escape(str(row.recommended_side))}</td>"
            f"<td class='num'>{html.escape(_fmt_line(card.at[row.Index, '_pick_line']))}</td>"
            f"<td class='num'>{current}</td>"
            f"<td class='num'>{html.escape(_fmt_american(row.market_odds_at_time))}</td>"
            f"<td class='num'>{html.escape(edge_label)}</td>"
            f"<td class='tags'>{html.escape(str(band))} · {html.escape(side or '—')} · {html.escape(kind)}</td>"
            "</tr>"
        )
    st.markdown(
        '<div class="card-table-wrap"><table class="card-table">'
        "<thead><tr>"
        "<th>Tip</th><th>Game</th><th>Pick</th><th>Lock line</th>"
        "<th>Current</th><th>Price</th><th>Edge</th><th></th>"
        "</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _skipped_line(today: date) -> None:
    if not SKIP_PATH.exists():
        return
    try:
        payload = json.loads(SKIP_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if str(payload.get("game_date") or "") != today.isoformat():
        return
    rows = payload.get("skipped") or []
    if not isinstance(rows, list):
        return
    names = sum(1 for row in rows if row.get("reason") == "name")
    neutral = sum(1 for row in rows if row.get("reason") == "neutral")
    label = f"{len(rows)} games skipped ({names} names, {neutral} neutral)"
    with st.expander(label):
        if not rows:
            st.caption("None.")
            return
        for row in rows:
            away = str(row.get("away") or "")
            home = str(row.get("home") or "")
            reason = "name" if row.get("reason") == "name" else "neutral"
            detail = str(row.get("detail") or "")
            st.markdown(f"{away} @ {home} — {reason}. {detail}")


def _last_night(
    shadow: pd.DataFrame,
    today: date,
    profit_for_result: Callable[..., float] | None,
) -> None:
    yesterday = today - timedelta(days=1)
    night = shadow[shadow["_day"] == yesterday].copy() if not shadow.empty else shadow
    if night.empty:
        st.markdown('<div class="section-heading">Last night</div>', unsafe_allow_html=True)
        st.markdown('<div class="empty-line">No settled shadow plays last night.</div>', unsafe_allow_html=True)
        return
    wins = int((night["result_clean"] == "W").sum())
    losses = int((night["result_clean"] == "L").sum())
    pushes = int((night["result_clean"] == "P").sum())
    pnl = float(night.apply(lambda row: _row_profit(row, profit_for_result), axis=1).sum())
    clv = pd.to_numeric(night["clv_pts"], errors="coerce") if "clv_pts" in night.columns else pd.Series(dtype=float)
    known = clv.dropna()
    avg = "—" if known.empty else f"{float(known.mean()):+.2f}"
    beat = 0 if known.empty else int((known > 0).sum())
    beat_label = "—" if known.empty else f"{beat}/{len(known)}"
    st.markdown(
        '<div class="section-row">'
        '<div class="section-heading">Last night</div>'
        f'<div class="section-stats">{wins}-{losses}-{pushes} · {html.escape(_signed_currency(pnl))}'
        f" · avg CLV {html.escape(avg)} · {html.escape(beat_label)} beat close</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    rank = {"W": 0, "L": 1, "P": 2}
    night["_rank"] = night["result_clean"].map(lambda result: rank.get(str(result), 3))
    night["_clv_sort"] = clv
    ordered = night.sort_values(["_rank", "_clv_sort"], ascending=[True, False], na_position="last")
    cells = []
    for row in ordered.itertuples(index=True):
        result = str(ordered.at[row.Index, "result_clean"] or "").strip().upper() or "—"
        if result == "W":
            badge = "badge badge--win"
        elif result == "L":
            badge = "badge badge--loss"
        else:
            badge = "badge"
        series = ordered.loc[row.Index]
        side = _ncaab_pick_side(series)
        pick_line = _pick_line(series)
        close = _close_for_pick(series, side)
        clv_value = _number(ordered.at[row.Index, "clv_pts"] if "clv_pts" in ordered.columns else None)
        if clv_value is None:
            clv_color = GRAY
            clv_label = "—"
        elif clv_value > 0:
            clv_color = GREEN
            clv_label = f"{clv_value:+.1f}"
        elif clv_value < 0:
            clv_color = RED
            clv_label = f"{clv_value:+.1f}"
        else:
            clv_color = GRAY
            clv_label = "+0.0"
        cells.append(
            '<div class="night-cell">'
            f'<div class="night-pick">{html.escape(str(row.recommended_side))}'
            f' <span class="{badge}">{html.escape(result)}</span></div>'
            f'<div class="night-clv" style="color:{clv_color}">{html.escape(clv_label)}</div>'
            f'<div class="night-lines">{html.escape(_fmt_line(pick_line))} → {html.escape(_fmt_line(close))}</div>'
            "</div>"
        )
    st.markdown(f'<div class="night-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def _chart(shadow: pd.DataFrame, profit_for_result: Callable[..., float] | None) -> None:
    st.markdown('<div class="section-heading">Shadow P/L</div>', unsafe_allow_html=True)
    graded = shadow[shadow["result_clean"].isin(["W", "L", "P"])] if not shadow.empty else shadow
    if graded.empty:
        st.markdown('<div class="empty-line">No settled shadow plays yet.</div>', unsafe_allow_html=True)
        return
    graded = graded.copy()
    graded["_pnl"] = graded.apply(lambda row: _row_profit(row, profit_for_result), axis=1)
    daily = graded.groupby("_day", as_index=False)["_pnl"].sum().sort_values("_day")
    daily["_label"] = daily["_day"].map(lambda day: day.strftime("%b %-d"))
    slots = max(len(daily), 10)
    positions = list(range(len(daily)))
    colors = [GREEN if value >= 0 else RED for value in daily["_pnl"]]
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=positions,
            y=daily["_pnl"],
            marker_color=colors,
            width=0.28,
            name="Day",
            hovertemplate="%{customdata}<br>Day %{y:+.2f}<extra></extra>",
            customdata=daily["_label"],
        )
    )
    show_line = len(daily) >= 7
    if show_line:
        daily["cumulative"] = daily["_pnl"].cumsum()
        figure.add_trace(
            go.Scatter(
                x=positions,
                y=daily["cumulative"],
                mode="lines+markers",
                name="Cumulative",
                line={"color": ACCENT, "width": 2},
                marker={"size": 6, "color": ACCENT},
                hovertemplate="%{customdata}<br>Cumulative %{y:+.2f}<extra></extra>",
                customdata=daily["_label"],
            )
        )
    figure.add_hline(y=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,.42)")
    figure.update_layout(
        height=240,
        margin={"t": 8, "b": 28, "l": 48, "r": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,.03)",
        showlegend=show_line,
        legend={"orientation": "h", "y": 1.12, "x": 0, "font": {"size": 11}},
        bargap=0.45,
        font={
            "color": "rgba(255,255,255,.75)",
            "size": 12,
            "family": 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        },
        xaxis={
            "tickmode": "array",
            "tickvals": positions,
            "ticktext": daily["_label"].tolist(),
            "range": [-0.6, slots - 0.4],
            "gridcolor": "rgba(255,255,255,.06)",
        },
        yaxis={"title": "P/L ($)", "gridcolor": "rgba(255,255,255,.06)", "zeroline": False, "tickformat": "+.0f"},
    )
    st.plotly_chart(figure, use_container_width=True)


def _records(history: pd.DataFrame, profit_for_result: Callable[..., float]) -> None:
    summary = calculate_record_summary(
        history,
        profit_for_result=profit_for_result,
        on_date=datetime.now(EASTERN).date(),
    )
    table = record_lines_table(summary)
    keep = {"2025-26 v1 model (pre-rebuild)", "MLB 2026 (archived)", "Combined"}
    shown = table[table["Line"].isin(keep)].copy()
    with st.expander("All-time records"):
        st.dataframe(shown, use_container_width=True, hide_index=True)


def render_today(
    *,
    value_plays_df: pd.DataFrame,
    mlb_plays: list[dict],
    mlb_meta: dict,
    ncaab_meta: dict,
    history: pd.DataFrame,
    format_american: Callable,
    profit_for_result: Callable[[Any, str, float], float],
    unresolved_stale: int = 0,
    pipeline_error: Any = None,
) -> None:
    del value_plays_df, mlb_plays, mlb_meta, ncaab_meta, format_american, unresolved_stale
    now = datetime.now(timezone.utc)
    today = now.astimezone(EASTERN).date()
    shadow = _shadow_frame(history)
    card = _decorate_card(_card_rows(history, today), _latest_lines())
    _header(now)
    if pipeline_error:
        detail = pipeline_error[0] if isinstance(pipeline_error, tuple) else pipeline_error
        st.markdown(f'<div class="pill pill--bad">Pipeline failed: {html.escape(str(detail))}</div>', unsafe_allow_html=True)
    _pending_banner(_needs_results(history, today))
    _kpis(card, shadow, today, profit_for_result)
    _today_table(card, today)
    _skipped_line(today)
    _last_night(shadow, today, profit_for_result)
    _chart(shadow, profit_for_result)
    _records(history, profit_for_result)
