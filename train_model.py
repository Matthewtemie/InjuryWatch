"""
InjuryWatch — Data Preparation & Model Training
==================================================
This script handles the complete ML pipeline:
  1. Load and explore the data
  2. Clean and engineer features
  3. Train multiple models (Logistic Regression, KNN, Random Forest, XGBoost)
  4. Compare performance
  5. Save the best model for deployment

Dataset: Football_player_injury_data.csv
  - 1,301 player-season records (604 unique players, 2016-2020)
  - Pre-engineered features: BMI, work rate, cumulative stats
  - Target: season_days_injured → binarized to major_injury (90+ days)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import warnings
warnings.filterwarnings("ignore")

# Modeling imports
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

# Paths
RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "backend", "model")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "notebooks", "plots")

for d in [PROCESSED_DIR, MODEL_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)


# ============================================================
# PHASE 1: LOAD & EXPLORE
# ============================================================

def load_data():
    """Load the primary injury dataset and the impact dataset."""
    print("=" * 60)
    print("PHASE 1: LOADING DATA")
    print("=" * 60)

    injury_df = pd.read_csv(os.path.join(RAW_DIR, "Football_player_injury_data.csv"))
    print(f"Primary dataset: {injury_df.shape[0]} rows x {injury_df.shape[1]} columns")
    print(f"Unique players: {injury_df['p_id2'].nunique()}")
    print(f"Seasons: {sorted(injury_df['start_year'].unique())}")

    return injury_df


# ============================================================
# PHASE 2: CLEAN & ENGINEER FEATURES
# ============================================================

def prepare_features(df):
    """
    Clean the data and engineer additional features.

    KEY DECISIONS:
    - Use only non-first-season records (they have historical features)
    - Target variable: major_injury = 1 if injured 90+ days in the season
    - Fill remaining nulls (pace/physic) with median values
    - Encode categorical variables
    """
    print("\n" + "=" * 60)
    print("PHASE 2: FEATURE ENGINEERING")
    print("=" * 60)

    # Step 1: Filter to non-first-season records
    # First season entries have no historical data (cumulative stats are NaN)
    first_season = df.groupby("p_id2")["start_year"].transform("min")
    df = df[df["start_year"] != first_season].copy()
    print(f"After removing first-season entries: {len(df)} records")

    # Step 2: Create the target variable
    # 90+ days = major injury (gives ~30% positive class — good balance)
    df["major_injury"] = (df["season_days_injured"] >= 90).astype(int)
    print(f"Target distribution: {df['major_injury'].value_counts().to_dict()}")
    print(f"Positive class: {df['major_injury'].mean():.1%}")

    # Step 3: Engineer new features
    # Minutes per game ratio (workload intensity)
    df["minutes_per_game"] = np.where(
        df["season_games_played"] > 0,
        df["season_minutes_played"] / df["season_games_played"],
        0,
    )

    # Squad utilization (what % of squad matches did they actually play?)
    df["squad_utilization"] = np.where(
        df["season_matches_in_squad"] > 0,
        df["season_games_played"] / df["season_matches_in_squad"],
        0,
    )

    # Injury burden ratio (historical days injured vs games played)
    df["injury_burden_ratio"] = np.where(
        df["cumulative_games_played"] > 0,
        df["cumulative_days_injured"] / df["cumulative_games_played"],
        0,
    )

    # Age risk factor (injury risk increases significantly after 30)
    df["age_risk"] = (df["age"] >= 30).astype(int)

    # Previous season severity (was last season's injury really bad?)
    df["prev_season_severe"] = np.where(
        df["season_days_injured_prev_season"] >= 90, 1, 0
    )

    print(f"Engineered 5 new features")

    # Step 4: Fill remaining nulls
    # pace and physic have ~7% missing (goalkeepers in older FIFA games)
    for col in ["pace", "physic"]:
        median_val = df[col].median()
        nulls = df[col].isnull().sum()
        df[col] = df[col].fillna(median_val)
        if nulls > 0:
            print(f"Filled {nulls} nulls in '{col}' with median ({median_val:.1f})")

    # Fill any remaining nulls in cumulative columns with 0
    cumulative_cols = [
        "cumulative_minutes_played", "cumulative_games_played",
        "minutes_per_game_prev_seasons", "avg_days_injured_prev_seasons",
        "avg_games_per_season_prev_seasons", "significant_injury_prev_season",
        "cumulative_days_injured", "season_days_injured_prev_season",
    ]
    for col in cumulative_cols:
        if col in df.columns:
            nulls = df[col].isnull().sum()
            if nulls > 0:
                df[col] = df[col].fillna(0)
                print(f"Filled {nulls} nulls in '{col}' with 0")

    # Handle position nulls (only 2 records)
    df["position"] = df["position"].fillna("Midfielder")

    # Step 5: Encode categorical variables
    # Position: already has position_numeric (1=Defender, 2=Forward, 3=Midfielder, 4=GK)
    # Work rate: already has work_rate_numeric

    # Step 6: Select features for modeling
    feature_cols = [
        # Physical attributes
        "age", "height_cm", "weight_kg", "bmi", "age_risk",
        # FIFA attributes
        "pace", "physic", "fifa_rating",
        # Position & work rate (already encoded)
        "position_numeric", "work_rate_numeric",
        # Current season workload
        "season_minutes_played", "season_games_played",
        "season_matches_in_squad", "minutes_per_game", "squad_utilization",
        # Historical injury data (most predictive features)
        "cumulative_days_injured", "cumulative_minutes_played",
        "cumulative_games_played", "avg_days_injured_prev_seasons",
        "avg_games_per_season_prev_seasons", "minutes_per_game_prev_seasons",
        "significant_injury_prev_season", "season_days_injured_prev_season",
        "prev_season_severe", "injury_burden_ratio",
        # Career totals
        "total_days_injured", "total_minutes_played", "total_games_played",
    ]

    # Verify all feature columns exist
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"WARNING: Missing columns: {missing_cols}")
        feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df["major_injury"].copy()

    # Final null check
    remaining_nulls = X.isnull().sum().sum()
    if remaining_nulls > 0:
        print(f"WARNING: {remaining_nulls} nulls remaining — filling with 0")
        X = X.fillna(0)

    print(f"\nFinal dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {feature_cols}")

    # Save processed data
    processed = pd.concat([df[["p_id2", "start_year", "position"]], X, y], axis=1)
    processed.to_csv(os.path.join(PROCESSED_DIR, "injurywatch_processed.csv"), index=False)
    print(f"Saved processed data to {PROCESSED_DIR}/injurywatch_processed.csv")

    return X, y, feature_cols, df


# ============================================================
# PHASE 3: TRAIN MODELS
# ============================================================

def train_models(X, y, feature_cols):
    """
    Train and compare multiple models.

    Models:
    1. Logistic Regression (baseline)
    2. K-Nearest Neighbors
    3. Random Forest
    4. XGBoost
    5. Ensemble (Voting Classifier)
    """
    print("\n" + "=" * 60)
    print("PHASE 3: MODEL TRAINING")
    print("=" * 60)

    # Split the data: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Train positive class: {y_train.mean():.1%}")
    print(f"Test positive class: {y_test.mean():.1%}")

    # Scale features (important for Logistic Regression and KNN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE to handle class imbalance on training data only
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    print(f"\nAfter SMOTE: {len(X_train_resampled)} training samples")
    print(f"Resampled positive class: {y_train_resampled.mean():.1%}")

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_split=5,
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, eval_metric="logloss",
            use_label_encoder=False
        ),
    }

    # Train and evaluate each model
    results = {}

    for name, model in models.items():
        print(f"\n--- {name} ---")

        # Train on SMOTE-resampled data
        model.fit(X_train_resampled, y_train_resampled)

        # Predict on original (non-resampled) test set
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)

        results[name] = {
            "model": model,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
            "y_pred": y_pred,
            "y_pred_proba": y_pred_proba,
        }

        print(f"  Accuracy:  {acc:.3f}")
        print(f"  Precision: {prec:.3f}")
        print(f"  Recall:    {rec:.3f}")
        print(f"  F1 Score:  {f1:.3f}")
        print(f"  AUC-ROC:   {auc:.3f}")

    # Cross-validation on the best models
    print("\n\n--- Cross-Validation (5-fold) ---")
    for name, model in models.items():
        cv_scores = cross_val_score(model, X_train_resampled, y_train_resampled, cv=5, scoring="f1")
        print(f"{name}: F1 = {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")

    return results, models, scaler, X_train, X_test, y_train, y_test, X_test_scaled


# ============================================================
# PHASE 4: HYPERPARAMETER TUNING (best model)
# ============================================================

def tune_best_model(X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Fine-tune XGBoost with GridSearchCV (usually the best performer).
    """
    print("\n" + "=" * 60)
    print("PHASE 4: HYPERPARAMETER TUNING (XGBoost)")
    print("=" * 60)

    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)

    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1, 0.2],
        "subsample": [0.8, 1.0],
    }

    xgb = XGBClassifier(
        random_state=42, eval_metric="logloss",
        use_label_encoder=False, colsample_bytree=0.8,
    )

    grid_search = GridSearchCV(
        xgb, param_grid, cv=3, scoring="f1",
        n_jobs=-1, verbose=0
    )

    print("Running GridSearchCV (this may take a minute)...")
    grid_search.fit(X_resampled, y_resampled)

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best CV F1: {grid_search.best_score_:.3f}")

    # Evaluate tuned model on test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test_scaled)
    y_pred_proba = best_model.predict_proba(X_test_scaled)[:, 1]

    print(f"\nTuned XGBoost on test set:")
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"  Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"  F1 Score:  {f1_score(y_test, y_pred):.3f}")
    print(f"  AUC-ROC:   {roc_auc_score(y_test, y_pred_proba):.3f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Low Risk", "High Risk"]))

    return best_model, y_pred, y_pred_proba


# ============================================================
# PHASE 5: FEATURE IMPORTANCE & VISUALIZATION
# ============================================================

def generate_visualizations(results, best_model, feature_cols, X_test_scaled, y_test):
    """Generate and save key visualizations."""
    print("\n" + "=" * 60)
    print("PHASE 5: GENERATING VISUALIZATIONS")
    print("=" * 60)

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    model_names = list(results.keys())
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    x = np.arange(len(model_names))
    width = 0.15

    for i, metric in enumerate(metrics):
        values = [results[name][metric] for name in model_names]
        ax.bar(x + i * width, values, width, label=metric.upper())

    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_title("InjuryWatch — Model Comparison")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(model_names, rotation=15)
    ax.legend()
    ax.set_ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "model_comparison.png"), dpi=150)
    plt.close()
    print("  Saved: model_comparison.png")

    # 2. Feature Importance (from XGBoost)
    importances = best_model.feature_importances_
    feat_importance = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(feat_importance["feature"], feat_importance["importance"], color="#2196F3")
    ax.set_xlabel("Importance")
    ax.set_title("InjuryWatch — Feature Importance (XGBoost)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print("  Saved: feature_importance.png")

    # 3. ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_pred_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("InjuryWatch — ROC Curves")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curves.png"), dpi=150)
    plt.close()
    print("  Saved: roc_curves.png")

    # 4. Confusion Matrix (best model)
    y_pred = best_model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Low Risk", "High Risk"],
        yticklabels=["Low Risk", "High Risk"], ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("InjuryWatch — Confusion Matrix (Tuned XGBoost)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()
    print("  Saved: confusion_matrix.png")

    return feat_importance


# ============================================================
# PHASE 6: SAVE MODEL & ARTIFACTS
# ============================================================

def save_model(best_model, scaler, feature_cols):
    """Save the trained model, scaler, and feature list for deployment."""
    print("\n" + "=" * 60)
    print("PHASE 6: SAVING MODEL")
    print("=" * 60)

    joblib.dump(best_model, os.path.join(MODEL_DIR, "injury_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, "feature_cols.pkl"))

    print(f"  Model saved: {MODEL_DIR}/injury_model.pkl")
    print(f"  Scaler saved: {MODEL_DIR}/scaler.pkl")
    print(f"  Features saved: {MODEL_DIR}/feature_cols.pkl")


# ============================================================
# MAIN
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("  InjuryWatch — ML Pipeline")
    print("  Premier League Player Injury Risk Predictor")
    print("=" * 60)

    # Phase 1: Load
    injury_df = load_data()

    # Phase 2: Prepare features
    X, y, feature_cols, processed_df = prepare_features(injury_df)

    # Phase 3: Train models
    results, models, scaler, X_train, X_test, y_train, y_test, X_test_scaled = train_models(X, y, feature_cols)

    # Phase 4: Tune best model
    scaler_for_tuning = StandardScaler()
    X_train_scaled = scaler_for_tuning.fit_transform(X_train)
    X_test_scaled_tuning = scaler_for_tuning.transform(X_test)
    best_model, y_pred, y_pred_proba = tune_best_model(
        X_train_scaled, y_train, X_test_scaled_tuning, y_test
    )

    # Phase 5: Visualizations
    feat_importance = generate_visualizations(
        results, best_model, feature_cols, X_test_scaled_tuning, y_test
    )

    # Phase 6: Save
    save_model(best_model, scaler_for_tuning, feature_cols)

    # Print top features summary
    print("\n" + "=" * 60)
    print("TOP 10 INJURY RISK FACTORS")
    print("=" * 60)
    top_features = feat_importance.tail(10)
    for _, row in top_features.iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("Next steps:")
    print("  1. Check visualizations in notebooks/plots/")
    print("  2. Build the Flask backend (Phase 5 of the project)")
    print("  3. Build the frontend dashboard (Phase 6)")
    print("  4. Deploy on Render (Phase 7)")


if __name__ == "__main__":
    main()
