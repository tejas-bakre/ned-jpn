"""
Loads results.csv and builds training data from all international matches

For each match in the dataset, rolling stats are computed for both teams
using only their history before that match date.
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "a_win_rate", "a_draw_rate", "a_goals_scored", "a_goals_conceded",
    "a_goal_diff", "a_clean_sheet_rate", "a_form_5", "a_form_10",
    "b_win_rate", "b_draw_rate", "b_goals_scored", "b_goals_conceded",
    "b_goal_diff", "b_clean_sheet_rate", "b_form_5", "b_form_10",
    "a_is_home",
]


def load_results(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["home_score", "away_score"])
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    return df.sort_values("date").reset_index(drop=True)


def team_perspective(df: pd.DataFrame, team: str) -> pd.DataFrame:
    home = df[df["home_team"] == team].copy()
    home["focal_goals"], home["opp_goals"], home["is_home"] = home["home_score"], home["away_score"], 1

    away = df[df["away_team"] == team].copy()
    away["focal_goals"], away["opp_goals"], away["is_home"] = away["away_score"], away["home_score"], 0

    combined = pd.concat([home, away]).sort_values("date").reset_index(drop=True)

    def _r(row):
        if row["focal_goals"] > row["opp_goals"]: return "W"
        if row["focal_goals"] < row["opp_goals"]: return "L"
        return "D"

    combined["result"] = combined.apply(_r, axis=1)
    return combined


def _stats(slice_df: pd.DataFrame) -> dict:
    if slice_df.empty:
        return {k: 0.0 for k in ["win_rate", "draw_rate", "goals_scored",
                                   "goals_conceded", "goal_diff",
                                   "clean_sheet_rate", "form_5", "form_10"]}
    n = len(slice_df)
    return {
        "win_rate":         (slice_df["result"] == "W").sum() / n,
        "draw_rate":        (slice_df["result"] == "D").sum() / n,
        "goals_scored":     slice_df["focal_goals"].mean(),
        "goals_conceded":   slice_df["opp_goals"].mean(),
        "goal_diff":        slice_df["focal_goals"].mean() - slice_df["opp_goals"].mean(),
        "clean_sheet_rate": (slice_df["opp_goals"] == 0).sum() / n,
        "form_5":           (slice_df.tail(5)["result"]  == "W").sum() / min(5,  n),
        "form_10":          (slice_df.tail(10)["result"] == "W").sum() / min(10, n),
    }


def build_training_data(df: pd.DataFrame, min_prior: int = 15):
    """
    Each row = rolling stats for both teams before that match + actual result.
    """
    all_teams     = set(df["home_team"].tolist() + df["away_team"].tolist())
    team_histories = {t: team_perspective(df, t) for t in all_teams}
    logger.info(f"Pre-computed histories for {len(all_teams)} teams")

    rows, labels = [], []
    for _, match in df.iterrows():
        home, away = match["home_team"], match["away_team"]
        date       = match["date"]

        h_prior = team_histories[home][team_histories[home]["date"] < date]
        a_prior = team_histories[away][team_histories[away]["date"] < date]

        if len(h_prior) < min_prior or len(a_prior) < min_prior:
            continue

        label = 0 if match["home_score"] > match["away_score"] else \
                2 if match["home_score"] < match["away_score"] else 1

        row = {f"a_{k}": v for k, v in _stats(h_prior).items()}
        row.update({f"b_{k}": v for k, v in _stats(a_prior).items()})
        row["a_is_home"] = 1
        rows.append(row)
        labels.append(label)

    X = pd.DataFrame(rows)[FEATURE_COLS]
    y = np.array(labels)
    logger.info(f"Training set: {len(X):,} rows | "
                f"home wins: {(y==0).sum():,}, draws: {(y==1).sum():,}, away wins: {(y==2).sum():,}")
    return X, y


def current_stats(df: pd.DataFrame, team: str) -> dict:
    return _stats(team_perspective(df, team))


def build_inference_row(ned_stats: dict, jpn_stats: dict) -> pd.DataFrame:
    """Neutral venue: a_is_home = 0."""
    row = {f"a_{k}": v for k, v in ned_stats.items()}
    row.update({f"b_{k}": v for k, v in jpn_stats.items()})
    row["a_is_home"] = 0
    return pd.DataFrame([row])[FEATURE_COLS]
