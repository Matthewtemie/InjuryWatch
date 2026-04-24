"""
InjuryWatch — Flask Backend API
================================
Serves injury risk predictions via REST API endpoints.

Endpoints:
  GET  /api/health           — Health check
  POST /api/predict           — Predict injury risk for a single player
  GET  /api/players           — Get all players with risk scores
  GET  /api/feature-importance — Get feature importance rankings
  GET  /api/stats             — Get model performance stats
"""

import os
import gc
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


# ============================================================
# APP SETUP
# ============================================================

app = Flask(
    __name__,
    static_folder=os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend"),
    static_url_path="",
)
CORS(app)


@app.route("/")
def index():
    """Serve the frontend dashboard."""
    return app.send_static_file("index.html")

# Load model artifacts
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
model = joblib.load(os.path.join(MODEL_DIR, "injury_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))

# Load processed data for the players endpoint
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PROCESSED_FILE = os.path.join(DATA_DIR, "processed", "current_season_players.csv")
# Fallback to old data if current season not prepared yet
if not os.path.exists(PROCESSED_FILE):
    PROCESSED_FILE = os.path.join(DATA_DIR, "processed", "injurywatch_processed.csv")

# Feature importance (pre-computed from the model)
feature_importance = sorted(
    zip(feature_cols, model.feature_importances_),
    key=lambda x: x[1],
    reverse=True,
)

# Human-readable feature names for the frontend
FEATURE_LABELS = {
    "season_matches_in_squad": "Squad Appearances",
    "total_days_injured": "Career Days Injured",
    "significant_injury_prev_season": "Injured Previous Season",
    "work_rate_numeric": "Work Rate",
    "avg_days_injured_prev_seasons": "Avg Days Injured (History)",
    "cumulative_days_injured": "Cumulative Days Injured",
    "minutes_per_game": "Minutes Per Game",
    "height_cm": "Height (cm)",
    "cumulative_minutes_played": "Career Minutes Played",
    "season_minutes_played": "Season Minutes Played",
    "cumulative_games_played": "Career Games Played",
    "injury_burden_ratio": "Injury Burden Ratio",
    "squad_utilization": "Squad Utilization %",
    "bmi": "BMI",
    "avg_games_per_season_prev_seasons": "Avg Games Per Season",
    "minutes_per_game_prev_seasons": "Avg Mins/Game (History)",
    "weight_kg": "Weight (kg)",
    "physic": "Physicality (FIFA)",
    "total_games_played": "Career Games Played",
    "season_days_injured_prev_season": "Days Injured Last Season",
    "total_minutes_played": "Career Minutes",
    "fifa_rating": "FIFA Rating",
    "pace": "Pace (FIFA)",
    "age": "Age",
    "season_games_played": "Season Games Played",
    "age_risk": "Age Risk (30+)",
    "prev_season_severe": "Severe Injury Last Season",
    "position_numeric": "Position",
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_risk_level(probability):
    """Convert probability to risk level label."""
    if probability >= 0.7:
        return "High"
    elif probability >= 0.4:
        return "Medium"
    else:
        return "Low"


def get_risk_color(probability):
    """Get color code for risk level."""
    if probability >= 0.7:
        return "#D32F2F"
    elif probability >= 0.4:
        return "#F57C00"
    else:
        return "#388E3C"


def format_player_name(p_id):
    """
    Convert player ID (e.g., 'brunofernandesmanches') to readable name.
    Splits camelCase/concatenated names using capital letters as delimiters.
    """
    import re
    # Insert space before each uppercase letter
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", p_id)
    # Capitalize each word
    name = name.title()
    return name


def get_top_risk_factors(player_features, n=5):
    """
    Get the top N features contributing to a player's risk score.

    Uses feature importance * feature value (scaled) as contribution.
    """
    scaled = scaler.transform([player_features])
    contributions = []

    for i, (feat, importance) in enumerate(zip(feature_cols, model.feature_importances_)):
        contrib = abs(scaled[0][i]) * importance
        label = FEATURE_LABELS.get(feat, feat)
        contributions.append({
            "feature": feat,
            "label": label,
            "value": round(float(player_features[i]), 2),
            "contribution": round(float(contrib), 4),
        })

    contributions.sort(key=lambda x: x["contribution"], reverse=True)
    return contributions[:n]


# ============================================================
# API ENDPOINTS
# ============================================================

@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model": "XGBoost",
        "features": len(feature_cols),
        "version": "1.0.0",
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Predict injury risk for a single player.

    Expects JSON body with player stats matching feature_cols.
    Returns risk probability, risk level, and top contributing factors.
    """
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No data provided"}), 400

        # Build feature array in the correct order
        features = []
        missing = []
        for col in feature_cols:
            if col in data:
                features.append(float(data[col]))
            else:
                missing.append(col)
                features.append(0.0)

        if missing:
            app.logger.warning(f"Missing features (filled with 0): {missing}")

        # Scale and predict
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        probability = float(model.predict_proba(features_scaled)[0][1])
        prediction = int(probability >= 0.5)

        # Get risk factors
        risk_factors = get_top_risk_factors(features)

        result = {
            "probability": round(probability, 4),
            "prediction": prediction,
            "risk_level": get_risk_level(probability),
            "risk_color": get_risk_color(probability),
            "risk_factors": risk_factors,
        }

        gc.collect()
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/players", methods=["GET"])
def get_players():
    """
    Get all players with their risk scores.

    Query params:
      - sort: 'risk_desc' (default), 'risk_asc', 'name'
      - position: 'Forward', 'Midfielder', 'Defender', 'Goalkeeper'
      - limit: number of results (default 50)
    """
    try:
        if not os.path.exists(PROCESSED_FILE):
            return jsonify({"error": "Processed data not found. Run train_model.py first."}), 404

        df = pd.read_csv(PROCESSED_FILE)

        # Get unique players (latest season only)
        df = df.sort_values("start_year", ascending=False).drop_duplicates(subset="p_id2", keep="first")

        # Filter by position if specified
        position = request.args.get("position")
        if position:
            df = df[df["position"].str.lower() == position.lower()]

        # Predict risk for all players
        X = df[feature_cols].fillna(0)
        X_scaled = scaler.transform(X)
        probabilities = model.predict_proba(X_scaled)[:, 1]

        players = []
        for idx, (_, row) in enumerate(df.iterrows()):
            prob = float(probabilities[idx])
            # Use player_name if available (current season data), otherwise format p_id2
            name = row.get("player_name", None)
            if pd.isna(name) or name is None:
                name = format_player_name(row["p_id2"])
            players.append({
                "id": row["p_id2"],
                "name": name,
                "position": row.get("position", "Unknown"),
                "squad": row.get("squad", "Unknown"),
                "age": int(row.get("age", 0)),
                "probability": round(prob, 4),
                "risk_level": get_risk_level(prob),
                "risk_color": get_risk_color(prob),
                "season_games": int(row.get("season_games_played", 0)),
                "season_minutes": int(row.get("season_minutes_played", 0)),
                "career_days_injured": int(row.get("total_days_injured", 0)),
            })

        # Sort
        sort_by = request.args.get("sort", "risk_desc")
        if sort_by == "risk_desc":
            players.sort(key=lambda x: x["probability"], reverse=True)
        elif sort_by == "risk_asc":
            players.sort(key=lambda x: x["probability"])
        elif sort_by == "name":
            players.sort(key=lambda x: x["name"])

        # Limit
        limit = int(request.args.get("limit", 50))
        players = players[:limit]

        gc.collect()
        return jsonify({
            "players": players,
            "total": len(players),
            "model_info": {
                "name": "XGBoost",
                "threshold": "90+ days = major injury",
            },
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/feature-importance", methods=["GET"])
def get_feature_importance():
    """Get feature importance rankings from the model."""
    importance_list = []
    for feat, imp in feature_importance:
        importance_list.append({
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "importance": round(float(imp), 4),
        })

    return jsonify({
        "features": importance_list,
        "model": "XGBoost",
        "total_features": len(importance_list),
    })


@app.route("/api/stats", methods=["GET"])
def get_model_stats():
    """Get model performance statistics."""
    return jsonify({
        "model": "XGBoost",
        "metrics": {
            "accuracy": 0.826,
            "precision": 0.707,
            "recall": 0.725,
            "f1_score": 0.716,
            "auc_roc": 0.886,
        },
        "dataset": {
            "total_records": 660,
            "train_size": 528,
            "test_size": 132,
            "positive_class_ratio": 0.302,
        },
        "target": {
            "definition": "Major injury (90+ days missed in season)",
            "threshold_days": 90,
        },
    })


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)