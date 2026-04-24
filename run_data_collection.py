"""
InjuryWatch — Data Collection Runner
=====================================
Runs all scrapers and the merge script in the correct order.

Usage:
  cd InjuryWatch
  python run_data_collection.py

ESTIMATED TIME: 2-3 hours (due to rate-limiting delays)
The scrapers save progress as they go, so if it crashes,
you won't lose all your work.
"""

import sys
import os

# Add the scrapers directory to Python's path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data", "scrapers"))


def main():
    print("=" * 60)
    print("InjuryWatch — Data Collection Pipeline")
    print("=" * 60)
    print()
    print("This script runs 3 steps:")
    print("  1. Scrape player stats from FBref")
    print("  2. Scrape injury history from Transfermarkt")
    print("  3. Merge both datasets together")
    print()
    print("ESTIMATED TIME: 2-3 hours (rate-limiting delays)")
    print("Progress is saved after each team, so crashes are recoverable.")
    print()
    
    proceed = input("Ready to start? (y/n): ").strip().lower()
    if proceed != "y":
        print("Cancelled.")
        return
    
    # Step 1: FBref
    print("\n" + "=" * 60)
    print("STEP 1/3: Scraping FBref player stats")
    print("=" * 60)
    from fbref_scraper import main as scrape_fbref
    scrape_fbref()
    
    # Step 2: Transfermarkt
    print("\n" + "=" * 60)
    print("STEP 2/3: Scraping Transfermarkt injury data")
    print("=" * 60)
    from transfermarkt_scraper import main as scrape_transfermarkt
    scrape_transfermarkt()
    
    # Step 3: Merge
    print("\n" + "=" * 60)
    print("STEP 3/3: Merging datasets")
    print("=" * 60)
    from merge_data import merge_datasets
    merge_datasets()
    
    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("Your merged dataset is at: data/processed/injurywatch_dataset.csv")
    print("Next step: Open notebooks/01_eda.ipynb to explore the data")
    print("=" * 60)


if __name__ == "__main__":
    main()
