"""
InjuryWatch — Prepare Current Season Players
==============================================
Maps 2024-25 FBref player stats to the model's feature format.

For features not available in FBref data (height, weight, FIFA rating, etc.),
we try to match players with the historical injury dataset first.
For unmatched players, we use training data median values.

Run this AFTER train_model.py.
"""

import pandas as pd
import numpy as np
import os
import joblib


# ============================================================
# PATHS
# ============================================================

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "backend", "model")

os.makedirs(PROCESSED_DIR, exist_ok=True)


# ============================================================
# DEFAULTS (medians from training data)
# ============================================================

DEFAULTS = {
    "height_cm": 183.0,
    "weight_kg": 76.0,
    "bmi": 23.1,
    "pace": 71.0,
    "physic": 72.3,
    "fifa_rating": 75.2,
    "work_rate_numeric": 3.5,
    "total_days_injured": 0.0,
    "cumulative_days_injured": 0.0,
    "avg_days_injured_prev_seasons": 0.0,
    "total_minutes_played": 0.0,
    "total_games_played": 0.0,
    "cumulative_minutes_played": 0.0,
    "cumulative_games_played": 0.0,
    "avg_games_per_season_prev_seasons": 0.0,
    "minutes_per_game_prev_seasons": 0.0,
    "significant_injury_prev_season": 0.0,
    "season_days_injured_prev_season": 0.0,
    "prev_season_severe": 0.0,
    "injury_burden_ratio": 0.0,
}

# Map FBref positions to numeric (matching training data encoding)
POSITION_MAP = {
    "DF": 1.0,
    "FW": 2.0,
    "MF": 3.0,
    "GK": 4.0,
}

POSITION_LABEL_MAP = {
    "DF": "Defender",
    "FW": "Forward",
    "MF": "Midfielder",
    "GK": "Goalkeeper",
}


def clean_player_id(name):
    """Convert player name to the ID format used in the injury dataset."""
    return name.lower().replace(" ", "").replace("-", "").replace("'", "").replace(".", "")


def get_primary_position(pos_str):
    """Extract primary position from FBref format like 'FW,MF'."""
    if pd.isna(pos_str):
        return "MF"
    return pos_str.split(",")[0].strip()


def main():
    print("=" * 60)
    print("Preparing 2024-25 Season Players for Prediction")
    print("=" * 60)

    # Load current season FBref data
    fbref_path = os.path.join(RAW_DIR, "2024-25_season.csv")
    if not os.path.exists(fbref_path):
        # Try alternative naming
        for alt in ["2024-25 season.csv", "2024-25_season.csv"]:
            alt_path = os.path.join(RAW_DIR, alt)
            if os.path.exists(alt_path):
                fbref_path = alt_path
                break

    fbref = pd.read_csv(fbref_path)
    print(f"Loaded {len(fbref)} players from 2024-25 FBref data")

    # Load historical injury data for matching
    injury_path = os.path.join(RAW_DIR, "Football_player_injury_data.csv")
    injury_df = pd.read_csv(injury_path)

    # Get the LATEST record for each player in injury data
    injury_latest = injury_df.sort_values("start_year", ascending=False).drop_duplicates("p_id2", keep="first")
    injury_lookup = {row["p_id2"]: row for _, row in injury_latest.iterrows()}
    print(f"Loaded {len(injury_lookup)} players from historical injury data")

    # Load feature columns list
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

    # Build the prediction dataset
    players = []
    matched = 0

    for _, row in fbref.iterrows():
        player_name = row["Player"]
        player_id = clean_player_id(player_name)
        primary_pos = get_primary_position(row.get("Pos", "MF"))
        position_label = POSITION_LABEL_MAP.get(primary_pos, "Midfielder")
        age = float(row.get("Age", 25)) if pd.notna(row.get("Age")) else 25.0

        # Try to find historical injury data for this player
        hist = injury_lookup.get(player_id, None)
        has_history = hist is not None
        if has_history:
            matched += 1

        # Build feature dictionary
        player_data = {
            # Identity (not model features, used for display)
            "p_id2": player_id,
            "player_name": player_name,
            "position": position_label,
            "squad": row.get("Squad", "Unknown"),
            "start_year": 2024,

            # === MODEL FEATURES ===

            # Physical attributes — from injury data if available, else defaults
            "age": age,
            "height_cm": float(hist["height_cm"]) if has_history else DEFAULTS["height_cm"],
            "weight_kg": float(hist["weight_kg"]) if has_history else DEFAULTS["weight_kg"],
            "bmi": float(hist["bmi"]) if has_history else DEFAULTS["bmi"],
            "age_risk": 1.0 if age >= 30 else 0.0,

            # FIFA attributes
            "pace": float(hist["pace"]) if has_history and pd.notna(hist.get("pace")) else DEFAULTS["pace"],
            "physic": float(hist["physic"]) if has_history and pd.notna(hist.get("physic")) else DEFAULTS["physic"],
            "fifa_rating": float(hist["fifa_rating"]) if has_history else DEFAULTS["fifa_rating"],

            # Position & work rate
            "position_numeric": POSITION_MAP.get(primary_pos, 3.0),
            "work_rate_numeric": float(hist["work_rate_numeric"]) if has_history else DEFAULTS["work_rate_numeric"],

            # Current season workload — from FBref
            "season_minutes_played": float(row.get("Min", 0)) if pd.notna(row.get("Min")) else 0.0,
            "season_games_played": float(row.get("MP", 0)) if pd.notna(row.get("MP")) else 0.0,
            "season_matches_in_squad": float(row.get("MP", 0)) if pd.notna(row.get("MP")) else 0.0,
            "minutes_per_game": 0.0,  # calculated below
            "squad_utilization": 0.0,  # calculated below

            # Historical injury data — from injury dataset if available
            "cumulative_days_injured": float(hist["cumulative_days_injured"]) if has_history and pd.notna(hist.get("cumulative_days_injured")) else DEFAULTS["cumulative_days_injured"],
            "cumulative_minutes_played": float(hist["cumulative_minutes_played"]) if has_history and pd.notna(hist.get("cumulative_minutes_played")) else DEFAULTS["cumulative_minutes_played"],
            "cumulative_games_played": float(hist["cumulative_games_played"]) if has_history and pd.notna(hist.get("cumulative_games_played")) else DEFAULTS["cumulative_games_played"],
            "avg_days_injured_prev_seasons": float(hist["avg_days_injured_prev_seasons"]) if has_history and pd.notna(hist.get("avg_days_injured_prev_seasons")) else DEFAULTS["avg_days_injured_prev_seasons"],
            "avg_games_per_season_prev_seasons": float(hist["avg_games_per_season_prev_seasons"]) if has_history and pd.notna(hist.get("avg_games_per_season_prev_seasons")) else DEFAULTS["avg_games_per_season_prev_seasons"],
            "minutes_per_game_prev_seasons": float(hist["minutes_per_game_prev_seasons"]) if has_history and pd.notna(hist.get("minutes_per_game_prev_seasons")) else DEFAULTS["minutes_per_game_prev_seasons"],
            "significant_injury_prev_season": float(hist["significant_injury_prev_season"]) if has_history and pd.notna(hist.get("significant_injury_prev_season")) else DEFAULTS["significant_injury_prev_season"],
            "season_days_injured_prev_season": float(hist["season_days_injured_prev_season"]) if has_history and pd.notna(hist.get("season_days_injured_prev_season")) else DEFAULTS["season_days_injured_prev_season"],
            "prev_season_severe": 0.0,
            "injury_burden_ratio": 0.0,

            # Career totals
            "total_days_injured": float(hist["total_days_injured"]) if has_history else DEFAULTS["total_days_injured"],
            "total_minutes_played": float(hist["total_minutes_played"]) if has_history else DEFAULTS["total_minutes_played"],
            "total_games_played": float(hist["total_games_played"]) if has_history else DEFAULTS["total_games_played"],
        }

        # Calculate derived features
        if player_data["season_games_played"] > 0:
            player_data["minutes_per_game"] = player_data["season_minutes_played"] / player_data["season_games_played"]

        if player_data["season_matches_in_squad"] > 0:
            player_data["squad_utilization"] = player_data["season_games_played"] / player_data["season_matches_in_squad"]

        if player_data["cumulative_games_played"] > 0:
            player_data["injury_burden_ratio"] = player_data["cumulative_days_injured"] / player_data["cumulative_games_played"]

        if has_history and pd.notna(hist.get("season_days_injured_prev_season")):
            player_data["prev_season_severe"] = 1.0 if hist["season_days_injured_prev_season"] >= 90 else 0.0

        players.append(player_data)

    print(f"Matched {matched}/{len(fbref)} players with historical injury data")

    # Create DataFrame
    df = pd.DataFrame(players)

    # Fill any remaining NaN with 0
    df = df.fillna(0)

    # Save
    output_path = os.path.join(PROCESSED_DIR, "current_season_players.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved {len(df)} players to {output_path}")

    # Quick verification — run predictions
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    model = joblib.load(os.path.join(MODEL_DIR, "injury_model.pkl"))

    X = df[feature_cols].values
    X_scaled = scaler.transform(X)
    probs = model.predict_proba(X_scaled)[:, 1]

    df["risk_probability"] = probs
    df["risk_level"] = df["risk_probability"].apply(
        lambda p: "High" if p >= 0.7 else ("Medium" if p >= 0.4 else "Low")
    )

    print(f"\nRisk distribution:")
    print(df["risk_level"].value_counts())

    print(f"\nTop 10 highest risk current players:")
    top = df.nlargest(10, "risk_probability")[["player_name", "squad", "position", "age", "risk_probability", "risk_level"]]
    for _, r in top.iterrows():
        print(f"  {r['player_name']} ({r['squad']}) — {r['position']}, Age {int(r['age'])} — Risk: {r['risk_probability']:.1%} [{r['risk_level']}]")

    print(f"\nTop 10 lowest risk current players:")
    bottom = df.nsmallest(10, "risk_probability")[["player_name", "squad", "position", "age", "risk_probability", "risk_level"]]
    for _, r in bottom.iterrows():
        print(f"  {r['player_name']} ({r['squad']}) — {r['position']}, Age {int(r['age'])} — Risk: {r['risk_probability']:.1%} [{r['risk_level']}]")


if __name__ == "__main__":
    main()