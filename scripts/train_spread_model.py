#!/usr/bin/env python3
"""Walk-forward NCAAB spread model on point-in-time features.

Does not fill missing features with 0. Does not change the live 3-point edge
threshold or the 70/30 blend. Reports ATS at 3, 5, and 7 points, by bucket,
for November-December, and for spreads larger than 15.
Fits cover_prob_params.json on out-of-sample edges from the chosen shrinkage k.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error

from engine.ncaab_ratings import EFFICIENCY_COLS, FEATURE_COLUMNS, shrink_value

TRAINING_PATH = APP_ROOT / "data" / "ncaab" / "training_data.csv"
HOLDOUT_PATH = APP_ROOT / "data" / "ncaab" / "backtest_2027_games.csv"
MODEL_PATH = APP_ROOT / "data" / "models" / "xgboost_spread_ncaab.pkl"
COVER_PATH = APP_ROOT / "data" / "models" / "cover_prob_params.json"
SHRINK_PATH = APP_ROOT / "data" / "models" / "ncaab_shrinkage.json"
REPORT_PATH = APP_ROOT / "data" / "cache" / "ncaab_walkforward_2026-12-15.md"
K_GRID = (0, 4, 8, 12, 16, 24)
FOLDS = (
    (2023, (2021, 2022)),
    (2024, (2021, 2022, 2023)),
    (2025, (2021, 2022, 2023, 2024)),
    (2026, (2021, 2022, 2023, 2024, 2025)),
)


def _apply_k(frame: pd.DataFrame, k: float) -> pd.DataFrame:
    out = frame.copy()
    for side in ("home", "away"):
        gp = pd.to_numeric(out[f"{side}_gp"], errors="coerce")
        for col in EFFICIENCY_COLS:
            current = pd.to_numeric(out[f"{side}_{col}_pit"], errors="coerce")
            prior = pd.to_numeric(out[f"{side}_{col}_prior"], errors="coerce")
            out[f"{side}_{col}"] = [
                shrink_value(c, p, g, k) for c, p, g in zip(current, prior, gp)
            ]
    out["ADJOE_diff"] = out["home_ADJOE"] - out["away_ADJOE"]
    out["ADJDE_diff"] = out["home_ADJDE"] - out["away_ADJDE"]
    out["BARTHAG_diff"] = out["home_BARTHAG"] - out["away_BARTHAG"]
    out["tempo_diff"] = out["home_ADJ_T"] - out["away_ADJ_T"]
    out["last5_margin_diff"] = out["home_last5_margin"] - out["away_last5_margin"]
    out["last10_margin_diff"] = out["home_last10_margin"] - out["away_last10_margin"]
    out["last5_winpct_diff"] = out["home_last5_winpct"] - out["away_last5_winpct"]
    out["is_neutral"] = pd.to_numeric(out["is_neutral"], errors="coerce")
    return out


def _matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    work = frame.dropna(subset=list(FEATURE_COLUMNS) + ["actual_margin"]).copy()
    return work, work[list(FEATURE_COLUMNS)].astype(float), work["actual_margin"].astype(float).to_numpy()


def _fit(X: pd.DataFrame, y: np.ndarray):
    import xgboost as xgb
    model = xgb.XGBRegressor(
        max_depth=4,
        n_estimators=300,
        learning_rate=0.05,
        random_state=42,
    )
    model.fit(X, y, verbose=False)
    return model


def _edge(pred: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Home edge in points. trank_line is the home T-Rank number (negative when home is favored)."""
    return pred + spread


def _ats_rows(frame: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    out = frame.copy()
    out["pred"] = pred
    out["spread"] = pd.to_numeric(out["trank_line"], errors="coerce")
    out["actual"] = pd.to_numeric(out["actual_margin"], errors="coerce")
    out = out.dropna(subset=["spread", "actual", "pred"])
    out["edge"] = _edge(out["pred"].to_numpy(), out["spread"].to_numpy())
    out["home_cover"] = out["actual"] + out["spread"]
    out = out[out["home_cover"] != 0]
    out["pick_home"] = out["edge"] > 0
    out["won"] = np.where(out["pick_home"], out["home_cover"] > 0, out["home_cover"] < 0)
    out["abs_edge"] = out["edge"].abs()
    out["abs_spread"] = out["spread"].abs()
    out["pick_favorite"] = ((out["pick_home"]) & (out["spread"] < 0)) | ((~out["pick_home"]) & (out["spread"] > 0))
    out["month"] = pd.to_datetime(out["date"]).dt.month
    return out


def _rate(part: pd.DataFrame) -> tuple[int, float]:
    if part.empty:
        return 0, float("nan")
    return int(len(part)), float(part["won"].mean())


def _bucket_line(label: str, part: pd.DataFrame) -> str:
    n, hit = _rate(part)
    hit_s = f"{hit * 100:.1f}%" if n else "—"
    return f"| {label} | {n} | {hit_s} |"


def _report_block(title: str, scored: pd.DataFrame) -> list[str]:
    lines = [f"### {title}", ""]
    if scored.empty:
        lines.append("No games with a T-Rank line.")
        lines.append("")
        return lines
    mae_actual = mean_absolute_error(scored["actual"], scored["pred"])
    mae_line = float((scored["pred"] + scored["spread"]).abs().mean())
    lines.append(f"MAE vs actual margin: {mae_actual:.2f}. MAE vs T-Rank line (-trank_line): {mae_line:.2f}. n={len(scored)}.")
    lines.append("")
    lines.append("| Slice | Bets | ATS |")
    lines.append("|---|---:|---:|")
    for label, mask in (
        ("edge >= 3", scored["abs_edge"] >= 3),
        ("edge >= 5", scored["abs_edge"] >= 5),
        ("edge >= 7", scored["abs_edge"] >= 7),
        ("edge 3-5", (scored["abs_edge"] > 3) & (scored["abs_edge"] <= 5)),
        ("edge 5-7", (scored["abs_edge"] > 5) & (scored["abs_edge"] <= 7)),
        ("edge 7+", scored["abs_edge"] > 7),
        ("Nov-Dec, edge >= 3", (scored["month"].isin([11, 12])) & (scored["abs_edge"] >= 3)),
        ("spread > 15, bet favorite, edge >= 3", (scored["abs_spread"] > 15) & scored["pick_favorite"] & (scored["abs_edge"] >= 3)),
        ("spread > 15, bet dog, edge >= 3", (scored["abs_spread"] > 15) & ~scored["pick_favorite"] & (scored["abs_edge"] >= 3)),
    ):
        lines.append(_bucket_line(label, scored[mask]))
    lines.append("")
    return lines


def _cover_params(scored: pd.DataFrame) -> dict:
    """Fit P(home covers) on pred_margin + home line. That is the model's points vs the number."""
    edge = pd.to_numeric(scored["pred"] + scored["spread"], errors="coerce")
    y = (scored["home_cover"] > 0).astype(int)
    keep = edge.notna() & np.isfinite(edge.to_numpy())
    edge = edge[keep].clip(-40, 40)
    y = y[keep]
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    model.fit(edge.to_numpy().reshape(-1, 1), y)
    k = float(model.coef_[0][0])
    intercept = float(model.intercept_[0])
    return {
        "k": k,
        "intercept": intercept,
        "edge0": float(-intercept / k) if k else None,
        "description": "P(home covers) = 1 / (1 + exp(-(k*edge + intercept))). edge = pred_margin + market_spread, market_spread is the home line (negative when home is favored).",
        "fit_on": "walk-forward out-of-sample games 2023-2026 against the T-Rank line, pushes excluded",
    }


def main() -> int:
    if not TRAINING_PATH.exists():
        print(f"Missing {TRAINING_PATH}. Run scripts/build_training_data.py first.", file=sys.stderr)
        return 1
    train = pd.read_csv(TRAINING_PATH)
    train = train.drop_duplicates(["date", "home_team", "away_team"], keep="first")
    print(f"Training rows {len(train)}")
    print("Choosing shrinkage k by mean out-of-sample MAE vs actual margin. k=0 is no shrinkage.")
    k_mae = []
    for k in K_GRID:
        fold_mae = []
        for test_season, train_seasons in FOLDS:
            tr = _apply_k(train[train["season"].isin(train_seasons)], k)
            te = _apply_k(train[train["season"] == test_season], k)
            Xtr, ytr = _matrix(tr)[1:]
            Xte, yte = _matrix(te)[1:]
            if len(ytr) < 100 or len(yte) < 50:
                continue
            model = _fit(Xtr, ytr)
            pred = model.predict(Xte)
            fold_mae.append(mean_absolute_error(yte, pred))
        mean_mae = float(np.mean(fold_mae)) if fold_mae else float("nan")
        k_mae.append((k, mean_mae, len(fold_mae)))
        print(f"  k={k}: mean OOS MAE {mean_mae:.3f} over {len(fold_mae)} folds")
    usable = [item for item in k_mae if item[1] == item[1]]
    chosen = min(usable, key=lambda item: item[1])[0] if usable else 0
    print(f"Selected k={chosen}")

    report = [
        "# NCAAB walk-forward, 2026-12-15",
        "",
        "Point-in-time efficiency ratings. Four factors and THREE_PT_RATE are not in the model.",
        f"Shrinkage k={chosen} chosen by lowest mean out-of-sample MAE. The 3-point bet threshold and 70/30 blend were not changed.",
        "",
        "| k | mean OOS MAE |",
        "|---:|---:|",
    ]
    for k, mae, _n in k_mae:
        report.append(f"| {k} | {mae:.3f} |")
    report.append("")

    oos_parts = []
    for test_season, train_seasons in FOLDS:
        tr = _apply_k(train[train["season"].isin(train_seasons)], chosen)
        te = _apply_k(train[train["season"] == test_season], chosen)
        Xtr, ytr = _matrix(tr)[1:]
        kept, Xte, yte = _matrix(te)
        model = _fit(Xtr, ytr)
        pred = model.predict(Xte)
        scored = _ats_rows(kept, pred)
        report.extend(_report_block(f"Test season {test_season} (trained on {train_seasons[0]}-{train_seasons[-1]})", scored))
        oos_parts.append(scored)
        print(f"Season {test_season}: scored {len(scored)}")

    oos = pd.concat(oos_parts, ignore_index=True) if oos_parts else pd.DataFrame()
    if not oos.empty:
        report.extend(_report_block("All out-of-sample seasons 2023-2026", oos))
        params = _cover_params(oos)
        COVER_PATH.write_text(json.dumps(params, indent=2), encoding="utf-8")
        print(f"Cover params k={params['k']:.6f} intercept={params['intercept']:.6f}")
        report.append(f"Cover probability refit on these out-of-sample games: k={params['k']:.6f}, intercept={params['intercept']:.6f}.")
        report.append("")

    if HOLDOUT_PATH.exists():
        hold = pd.read_csv(HOLDOUT_PATH).drop_duplicates(["date", "home_team", "away_team"], keep="first")
        # Train through 2026, score 2027 games played so far. This fold is not used to pick k.
        tr = _apply_k(train[train["season"].between(2021, 2026)], chosen)
        te = _apply_k(hold, chosen)
        Xtr, ytr = _matrix(tr)[1:]
        kept, Xte, yte = _matrix(te)
        if len(yte):
            model_h = _fit(Xtr, ytr)
            pred = model_h.predict(Xte)
            scored = _ats_rows(kept, pred)
            report.extend(_report_block("2026-27 games played so far (not used to choose k)", scored))
            print(f"2027 holdout scored {len(scored)}")

    final = _apply_k(train[train["season"].between(2021, 2026)], chosen)
    Xf, yf = _matrix(final)[1:]
    production = _fit(Xf, yf)
    import joblib
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": production,
            "feature_columns": list(FEATURE_COLUMNS),
            "margin_home_minus_away": True,
            "margin_calibration_shift": 0.0,
            "shrinkage_k": chosen,
            "ratings": "point_in_time",
        },
        MODEL_PATH,
    )
    SHRINK_PATH.write_text(json.dumps({"k": chosen, "features": list(EFFICIENCY_COLS)}, indent=2), encoding="utf-8")
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")
    print(f"Saved model {MODEL_PATH}")
    print(f"Report {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
