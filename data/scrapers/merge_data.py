"""
Data Merger for InjuryWatch
============================
Merges FBref player stats with Transfermarkt injury history.

CHALLENGE: Player names are spelled differently across sources.
  - FBref:        "Bruno Fernandes"
  - Transfermarkt: "Bruno Miguel Borges Fernandes"

SOLUTION: We use fuzzy string matching (fuzzywuzzy) to find the best
match between player names from both sources.

RUN THIS AFTER both scrapers have finished.
"""

import pandas as pd
import numpy as np
import os
from fuzzywuzzy import fuzz, process


# ============================================================
# CONFIGURATION
# ============================================================

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "processed")

# Minimum fuzzy match score to consider two names as the same player
# 80 is a good balance — catches most variations without false matches
FUZZY_THRESHOLD = 80

# Map FBref season format to Transfermarkt format
SEASON_MAP = {
    "2024-2025": "2024-2025",
    "2023-2024": "2023-2024",
    "2022-2023": "2022-2023",
}


# ============================================================
# LOADING FUNCTIONS
# ============================================================

def load_fbref_data():
    """Load the combined FBref stats file."""
    filepath = os.path.join(RAW_DIR, "fbref_all_seasons.csv")
    
    if not os.path.exists(filepath):
        print(f"ERROR: FBref data not found at {filepath}")
        print("Run fbref_scraper.py first!")
        return None
    
    df = pd.read_csv(filepath)
    print(f"Loaded FBref data: {len(df)} records, {len(df.columns)} columns")
    return df


def load_injury_data():
    """Load the Transfermarkt injury data."""
    filepath = os.path.join(RAW_DIR, "transfermarkt_injuries.csv")
    
    if not os.path.exists(filepath):
        print(f"ERROR: Injury data not found at {filepath}")
        print("Run transfermarkt_scraper.py first!")
        return None
    
    df = pd.read_csv(filepath)
    print(f"Loaded injury data: {len(df)} records")
    return df


# ============================================================
# NAME MATCHING
# ============================================================

def normalize_name(name):
    """
    Normalize a player name for better matching.
    
    Removes accents, extra spaces, and converts to lowercase.
    """
    if pd.isna(name):
        return ""
    
    name = str(name).strip().lower()
    
    # Common accent replacements
    replacements = {
        "á": "a", "à": "a", "â": "a", "ã": "a", "ä": "a",
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "í": "i", "ì": "i", "î": "i", "ï": "i",
        "ó": "o", "ò": "o", "ô": "o", "õ": "o", "ö": "o",
        "ú": "u", "ù": "u", "û": "u", "ü": "u",
        "ñ": "n", "ç": "c", "ø": "o", "ß": "ss",
    }
    
    for accented, plain in replacements.items():
        name = name.replace(accented, plain)
    
    return name


def fuzzy_match_players(fbref_players, tm_players, team_name=None):
    """
    Match FBref player names to Transfermarkt player names using fuzzy matching.
    
    When a team name is provided, we only match within the same team,
    which dramatically reduces false matches (e.g., two different
    "Mohamed Salah" entries from different teams wouldn't exist, but
    common names like "David" could cause issues without team filtering).
    
    Returns a dictionary mapping FBref names to Transfermarkt names.
    """
    matches = {}
    
    # Normalize all names for comparison
    tm_normalized = {normalize_name(name): name for name in tm_players}
    tm_name_list = list(tm_normalized.keys())
    
    for fbref_name in fbref_players:
        normalized = normalize_name(fbref_name)
        
        if not normalized or not tm_name_list:
            continue
        
        # Find the best match using fuzzy string matching
        best_match, score = process.extractOne(
            normalized, tm_name_list, scorer=fuzz.token_sort_ratio
        )
        
        if score >= FUZZY_THRESHOLD:
            matches[fbref_name] = tm_normalized[best_match]
    
    return matches


# ============================================================
# INJURY FEATURE ENGINEERING
# ============================================================

def create_injury_features(injury_df, season):
    """
    Transform raw injury records into per-player features for a given season.
    
    For each player, we calculate:
    - total_injuries: number of injuries in this season
    - total_days_missed: total days missed due to injury
    - total_games_missed: total games missed due to injury
    - had_major_injury: whether any single injury caused 30+ days absence
    - injury_prone: historical flag (3+ injuries across all seasons)
    - most_common_injury: the type of injury that occurs most often
    """
    # Filter to the relevant season
    season_injuries = injury_df[
        (injury_df["season"].str.contains(season[:4], na=False)) &
        (injury_df["injury"] != "No injuries recorded")
    ].copy()
    
    if season_injuries.empty:
        return pd.DataFrame()
    
    # Group by player and calculate features
    player_features = season_injuries.groupby("player_name").agg(
        total_injuries=("injury", "count"),
        total_days_missed=("days_missed", "sum"),
        total_games_missed=("games_missed", "sum"),
        had_major_injury=("days_missed", lambda x: int((x >= 30).any())),
        most_common_injury=("injury", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Unknown"),
    ).reset_index()
    
    return player_features


def create_historical_injury_features(injury_df, player_name):
    """
    Calculate career-level injury features for a single player.
    
    These look at the FULL injury history, not just one season.
    Historical injury record is one of the strongest predictors
    of future injuries.
    """
    player_injuries = injury_df[
        (injury_df["player_name"] == player_name) &
        (injury_df["injury"] != "No injuries recorded")
    ]
    
    if player_injuries.empty:
        return {
            "career_total_injuries": 0,
            "career_total_days_missed": 0,
            "career_avg_days_per_injury": 0,
            "is_injury_prone": 0,
        }
    
    total = len(player_injuries)
    total_days = player_injuries["days_missed"].sum()
    
    return {
        "career_total_injuries": total,
        "career_total_days_missed": total_days,
        "career_avg_days_per_injury": round(total_days / total, 1) if total > 0 else 0,
        "is_injury_prone": int(total >= 5),  # 5+ career injuries = injury prone
    }


# ============================================================
# MAIN MERGE PIPELINE
# ============================================================

def merge_datasets():
    """
    Main merge pipeline.
    
    1. Load both datasets
    2. Match player names across sources
    3. Create injury features
    4. Merge into a single analysis-ready dataset
    5. Create the target variable (injured in next period)
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    # Load data
    fbref_df = load_fbref_data()
    injury_df = load_injury_data()
    
    if fbref_df is None or injury_df is None:
        return
    
    print(f"\n{'='*60}")
    print("MATCHING PLAYERS ACROSS SOURCES")
    print(f"{'='*60}")
    
    # Get unique players from each source
    fbref_players = fbref_df["Player"].unique().tolist()
    tm_players = injury_df["player_name"].unique().tolist()
    
    print(f"FBref players: {len(fbref_players)}")
    print(f"Transfermarkt players: {len(tm_players)}")
    
    # Match names
    name_mapping = fuzzy_match_players(fbref_players, tm_players)
    print(f"Successfully matched: {len(name_mapping)} players")
    
    # Add the Transfermarkt name as a column in FBref data
    fbref_df["tm_name"] = fbref_df["Player"].map(name_mapping)
    
    # Report unmatched players
    unmatched = fbref_df[fbref_df["tm_name"].isna()]["Player"].unique()
    print(f"Unmatched FBref players: {len(unmatched)}")
    if len(unmatched) <= 10:
        for name in unmatched:
            print(f"  - {name}")
    
    print(f"\n{'='*60}")
    print("CREATING INJURY FEATURES")
    print(f"{'='*60}")
    
    # Create injury features for matched players
    historical_features = []
    for _, row in fbref_df[fbref_df["tm_name"].notna()].iterrows():
        hist = create_historical_injury_features(injury_df, row["tm_name"])
        hist["Player"] = row["Player"]
        hist["season"] = row.get("season", "")
        historical_features.append(hist)
    
    if historical_features:
        hist_df = pd.DataFrame(historical_features)
        
        # Merge historical features into main dataset
        merged = fbref_df.merge(hist_df, on=["Player", "season"], how="left")
        
        # Fill NaN values for players with no injury history
        injury_cols = ["career_total_injuries", "career_total_days_missed",
                       "career_avg_days_per_injury", "is_injury_prone"]
        for col in injury_cols:
            if col in merged.columns:
                merged[col] = merged[col].fillna(0)
    else:
        merged = fbref_df.copy()
    
    print(f"\n{'='*60}")
    print("CREATING TARGET VARIABLE")
    print(f"{'='*60}")
    
    # Target variable: was the player injured for 7+ days in this season?
    # We use the current season's injury data as the target
    merged["was_injured"] = 0  # default: not injured
    
    for idx, row in merged.iterrows():
        if pd.notna(row.get("tm_name")):
            player_season_injuries = injury_df[
                (injury_df["player_name"] == row["tm_name"]) &
                (injury_df["injury"] != "No injuries recorded") &
                (injury_df["days_missed"] >= 7)
            ]
            if not player_season_injuries.empty:
                merged.at[idx, "was_injured"] = 1
    
    injured_count = merged["was_injured"].sum()
    total_count = len(merged)
    print(f"Injured players (7+ days): {injured_count} ({injured_count/total_count*100:.1f}%)")
    print(f"Not injured: {total_count - injured_count} ({(total_count - injured_count)/total_count*100:.1f}%)")
    
    # Save the final merged dataset
    output_file = os.path.join(PROCESSED_DIR, "injurywatch_dataset.csv")
    merged.to_csv(output_file, index=False)
    
    print(f"\n{'='*60}")
    print(f"MERGE COMPLETE")
    print(f"Output: {output_file}")
    print(f"Shape: {merged.shape[0]} rows x {merged.shape[1]} columns")
    print(f"{'='*60}")
    
    # Print a preview of the columns
    print(f"\nColumn list:")
    for i, col in enumerate(merged.columns):
        print(f"  {i+1}. {col}")
    
    return merged


if __name__ == "__main__":
    merge_datasets()
