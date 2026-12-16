"""Shared NCAAB rating shrinkage and the live feature list.

Daily Barttorvik archives (2010-2027) have efficiency ratings as of each date.
They do not have four factors or 3-point rate, so those are not model inputs.
"""

from __future__ import annotations

EFFICIENCY_COLS = ("ADJOE", "ADJDE", "BARTHAG", "ADJ_T")

# Features the spread model is allowed to see. All of these can be filled on a live slate.
FEATURE_COLUMNS = (
    [f"home_{c}" for c in EFFICIENCY_COLS]
    + [f"away_{c}" for c in EFFICIENCY_COLS]
    + ["BARTHAG_diff", "ADJOE_diff", "ADJDE_diff", "tempo_diff", "home_hca", "is_neutral"]
    + [
        "home_last5_margin", "home_last10_margin", "home_last5_winpct",
        "away_last5_margin", "away_last10_margin", "away_last5_winpct",
        "last5_margin_diff", "last10_margin_diff", "last5_winpct_diff",
    ]
    + ["is_conference_tourney", "is_ncaa_tourney", "days_rest_home", "days_rest_away"]
)


def shrink_value(current: float, prior: float, games_played: float, k: float) -> float:
    """weight_current = GP / (GP + k). k=0 uses the current rating only."""
    if current != current:  # NaN
        return current
    if k <= 0 or prior != prior:
        return float(current)
    gp = 0.0 if games_played != games_played else max(0.0, float(games_played))
    weight = gp / (gp + float(k))
    return weight * float(current) + (1.0 - weight) * float(prior)
