"""
FBref Scraper for InjuryWatch
==============================
Scrapes Premier League player stats from fbref.com using the 'soccerdata' library.

WHY soccerdata instead of raw requests?
FBref blocks basic HTTP requests (403 Forbidden). The soccerdata library
handles all the anti-bot measures for you:
  - Proper session management and headers
  - Built-in rate limiting (respects FBref's request limits)
  - Local caching (won't re-download data you already have)
  - Clean DataFrames with consistent column names

INSTALL:
  pip install soccerdata

IMPORTANT:
  - The first run will be slow (downloading + rate limiting)
  - Subsequent runs are fast because data is cached locally
  - FBref rate limits to ~20 requests per minute — be patient
"""

import soccerdata as sd
import pandas as pd
import os
import time


# ============================================================
# CONFIGURATION
# ============================================================

# Seasons to scrape (soccerdata uses the ENDING year)
# e.g., "2025" = the 2024-2025 season
SEASONS = ["2025", "2024", "2023"]

# Stat categories to scrape from FBref
# These are the stat_type values that soccerdata accepts
STAT_TYPES = [
    "standard",     # matches played, goals, assists, minutes, xG
    "shooting",     # shots, shots on target, shot distance
    "passing",      # pass completion, progressive passes, key passes
    "defense",      # tackles, interceptions, blocks, clearances
    "misc",         # fouls, cards, aerial duels, recoveries
]

# Where to save the scraped data
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "raw")


# ============================================================
# SCRAPING FUNCTIONS
# ============================================================

def scrape_season(season):
    """
    Scrape all stat categories for a single season using soccerdata.
    
    The soccerdata library creates an FBref scraper object that handles
    all the HTTP requests, parsing, and rate limiting for you.
    
    Returns a dictionary of DataFrames, one per stat category.
    """
    season_label = f"{int(season)-1}-{season}"
    print(f"\n{'='*60}")
    print(f"Scraping season: {season_label}")
    print(f"{'='*60}")
    
    # Create the FBref scraper for this season
    # 'ENG-Premier League' is soccerdata's identifier for the EPL
    try:
        fbref = sd.FBref("ENG-Premier League", season)
    except Exception as e:
        print(f"  ERROR creating scraper: {e}")
        return {}
    
    season_data = {}
    
    for stat_type in STAT_TYPES:
        print(f"\n--- {stat_type.upper()} stats ---")
        
        try:
            # read_player_season_stats() returns a DataFrame with
            # all players' aggregated stats for the season
            df = fbref.read_player_season_stats(stat_type=stat_type)
            
            # soccerdata returns a MultiIndex DataFrame
            # Let's flatten it for easier handling
            df = df.reset_index()
            
            # Flatten multi-level column headers if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [
                    f"{level1} - {level2}" 
                    if level1 != level2 and "Unnamed" not in str(level1) and level1 != ""
                    else str(level2)
                    for level1, level2 in df.columns
                ]
            
            season_data[stat_type] = df
            print(f"  Scraped {len(df)} players, {len(df.columns)} columns")
            
        except Exception as e:
            print(f"  ERROR scraping {stat_type}: {e}")
            print(f"  Continuing with remaining stat types...")
            continue
        
        # Small delay between stat types to be safe
        time.sleep(3)
    
    return season_data


def merge_stat_tables(season_data, season):
    """
    Merge all stat category tables for one season into a single DataFrame.
    
    The 'standard' stats table is the base — other tables are joined onto it.
    We use Player name and Squad (team) as matching keys.
    """
    if "standard" not in season_data:
        print("ERROR: No standard stats table — cannot merge")
        return None
    
    # Start with standard stats as the foundation
    merged = season_data["standard"].copy()
    
    # Find the best columns to use as merge keys
    # soccerdata column names can vary, so we check for common options
    possible_keys = ["player", "Player", "squad", "Squad", "team", "Team"]
    merge_keys = [k for k in possible_keys if k in merged.columns]
    
    if not merge_keys:
        print("WARNING: Could not find merge keys. Using index-based merge.")
        # If no common keys found, just concatenate columns
        for stat_type, df in season_data.items():
            if stat_type == "standard":
                continue
            new_cols = [c for c in df.columns if c not in merged.columns]
            if new_cols:
                merged = pd.concat([merged, df[new_cols]], axis=1)
        merged["season"] = f"{int(season)-1}-{season}"
        return merged
    
    # Merge each additional stat category
    for stat_type, df in season_data.items():
        if stat_type == "standard":
            continue
        
        # Find NEW columns (not already in merged)
        existing_cols = set(merged.columns)
        new_cols = [col for col in df.columns if col not in existing_cols]
        
        if not new_cols:
            print(f"  {stat_type}: no new columns to add, skipping")
            continue
        
        # Build the subset to merge
        cols_to_keep = [k for k in merge_keys if k in df.columns] + new_cols
        
        try:
            active_keys = [k for k in merge_keys if k in df.columns]
            merged = merged.merge(
                df[cols_to_keep],
                on=active_keys,
                how="left"
            )
            print(f"  Merged {stat_type}: added {len(new_cols)} new columns")
        except Exception as e:
            print(f"  ERROR merging {stat_type}: {e}")
    
    # Add season identifier
    merged["season"] = f"{int(season)-1}-{season}"
    
    return merged


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """
    Main function — scrapes all seasons and saves to CSV.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_seasons = []
    
    for season in SEASONS:
        season_label = f"{int(season)-1}-{season}"
        
        # Scrape all stat categories for this season
        season_data = scrape_season(season)
        
        if not season_data:
            print(f"\nNo data scraped for {season_label}, skipping...")
            continue
        
        # Merge all categories into one table
        merged = merge_stat_tables(season_data, season)
        
        if merged is not None:
            all_seasons.append(merged)
            
            # Save individual season file
            season_file = os.path.join(OUTPUT_DIR, f"fbref_players_{season_label}.csv")
            merged.to_csv(season_file, index=False)
            print(f"\nSaved: {season_file}")
            print(f"  {len(merged)} players, {len(merged.columns)} columns")
        
        # Delay between seasons
        print(f"\nWaiting 10 seconds before next season...")
        time.sleep(10)
    
    # Combine all seasons into one master file
    if all_seasons:
        master_df = pd.concat(all_seasons, ignore_index=True)
        master_file = os.path.join(OUTPUT_DIR, "fbref_all_seasons.csv")
        master_df.to_csv(master_file, index=False)
        print(f"\n{'='*60}")
        print(f"COMPLETE — Master file saved: {master_file}")
        print(f"Total: {len(master_df)} player-season records")
        print(f"Columns: {len(master_df.columns)}")
        print(f"Seasons: {master_df['season'].unique().tolist()}")
        print(f"{'='*60}")
    else:
        print("\nERROR: No data was scraped successfully.")
        print("This might mean FBref is blocking requests or soccerdata needs updating.")
        print("Try: pip install --upgrade soccerdata")


if __name__ == "__main__":
    main()
