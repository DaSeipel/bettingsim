"""Append-only log of every NCAAB game the slate scores, including skips."""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

DECISION_LOG_COLUMNS = (
    "game_date",
    "run_timestamp",
    "run_sequence",
    "is_latest_run",
    "event_id",
    "away_team",
    "home_team",
    "market_spread",
    "home_price",
    "away_price",
    "raw_model_margin",
    "blended_margin",
    "blended_edge",
    "pick_side",
    "is_play",
    "odds_captured_at",
    "shadow",
    "build_status",
    "is_neutral",
    "margin_source",
)


def _log_dir(root: Path | None) -> Path:
    base = root or Path(__file__).resolve().parent.parent
    return base / "data" / "cache" / "ncaab_decision_log"


def _csv_values(row: dict) -> dict[str, str]:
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


def write_ncaab_decision_log(
    decision_rows: list[dict],
    game_date: str,
    root: Path | None = None,
) -> tuple[int, Path]:
    """Append one run. Earlier runs for the same date stay in the file and are marked not latest."""
    if not decision_rows:
        raise ValueError("decision_rows cannot be empty")
    directory = _log_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "all_decisions.csv"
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
    if csv_path.is_file():
        with open(csv_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for name in reader.fieldnames or []:
                if name not in fieldnames:
                    fieldnames.append(name)
            for old in reader:
                existing.append({col: old.get(col, "") for col in fieldnames})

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
        csv_row = _csv_values(enriched)
        key = (game_date, run_timestamp, str(csv_row.get("event_id", "")).strip())
        if key not in existing_keys:
            new_rows.append({col: csv_row.get(col, "") for col in fieldnames})
            existing_keys.add(key)

    if new_rows:
        for old in existing:
            if str(old.get("game_date", "")).strip() == game_date:
                old["is_latest_run"] = (
                    "true" if str(old.get("run_timestamp", "")).strip() == run_timestamp else "false"
                )

    csv_tmp = csv_path.with_suffix(".csv.tmp")
    with open(csv_tmp, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerows(new_rows)
    os.replace(csv_tmp, csv_path)

    safe_timestamp = re.sub(r"[^0-9A-Za-z]+", "", run_timestamp)
    json_path = directory / f"{game_date}_run-{run_sequence:03d}_{safe_timestamp}.json"
    if not json_path.exists():
        json_rows = []
        for row in decision_rows:
            enriched = dict(row)
            enriched["run_sequence"] = run_sequence
            enriched["is_latest_run"] = True
            json_rows.append(enriched)
        with open(json_path, "x", encoding="utf-8") as handle:
            json.dump(json_rows, handle, indent=2)
    return run_sequence, json_path
