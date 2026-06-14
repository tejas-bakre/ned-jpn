"""
Usage:
  python run.py           # train + predict
  python run.py --cached  # reuse saved model
"""

import argparse
import logging
from features import load_results, build_training_data, current_stats, build_inference_row, team_perspective
import model as model_module

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

DATA_PATH = "data/results.csv"
NED, JPN  = "Netherlands", "Japan"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", action="store_true", help="Load saved model")
    args = parser.parse_args()

    print("\nLoading match data...")
    df = load_results(DATA_PATH)
    print(f"Loaded {len(df):,} international matches ({df['date'].min().year}–{df['date'].max().year})")

    # Train or load
    if args.cached and model_module.saved():
        logging.info("Loading cached model...")
        trained_model, scaler = model_module.load()
    else:
        print("\nBuilding training dataset from full match history...")
        X, y = build_training_data(df)
        print(f"Training on {len(X):,} real labeled matches...")
        trained_model, scaler = model_module.train(X, y, list(X.columns))

    # Team histories 
    ned_df = team_perspective(df, NED)
    jpn_df = team_perspective(df, JPN)
    h2h    = df[
        ((df["home_team"] == NED) & (df["away_team"] == JPN)) |
        ((df["home_team"] == JPN) & (df["away_team"] == NED))
    ]

    ned_stats = current_stats(df, NED)
    jpn_stats = current_stats(df, JPN)

    # Print stats 
    print(f"\n{'='*58}")
    print(f"  Netherlands vs Japan — FIFA 2026 Prediction")
    print(f"  Group D rivals. Trained on full international match history.")
    print(f"{'='*58}")
    print(f"\n  Netherlands : {len(ned_df)} matches in history")
    print(f"  Japan       : {len(jpn_df)} matches in history")
    print(f"  H2H meetings: {len(h2h)} (too few to train on — full dataset used instead)")

    print(f"\n  {'Metric':<22}  {'Netherlands':>14}  {'Japan':>14}")
    print(f"  {'-'*54}")
    for stat in ["win_rate", "draw_rate", "goals_scored", "goals_conceded",
                 "goal_diff", "clean_sheet_rate", "form_5", "form_10"]:
        print(f"  {stat:<22}  {ned_stats[stat]:>14.3f}  {jpn_stats[stat]:>14.3f}")

    # Predict
    row    = build_inference_row(ned_stats, jpn_stats)
    result = model_module.predict(trained_model, scaler, row)

    print(f"\n  {'='*50}")
    print(f"  PREDICTION: {result['predicted_outcome'].upper()}")
    print(f"  Confidence: {result['confidence']:.1%}")
    print(f"\n  Outcome Probabilities:")
    for outcome, prob in result["probabilities"].items():
        bar = "█" * int(prob * 35)
        print(f"    {outcome:<20}  {prob:>5.1%}  {bar}")
    print(f"  {'='*50}\n")


if __name__ == "__main__":
    main()
