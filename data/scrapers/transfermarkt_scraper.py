"""
Transfermarkt Injury Scraper for InjuryWatch
=============================================
Scrapes Premier League player injury histories from transfermarkt.co.uk

HOW IT WORKS (3 steps):
1. Get all team URLs for the Premier League
2. For each team, get all player URLs
3. For each player, scrape their injury history page

IMPORTANT:
- Transfermarkt REQUIRES a User-Agent header or it blocks you
- Add delays between requests (they will block aggressive scrapers)
- Run this locally on your machine
- This scraper takes a while because of the delays — be patient
"""

import requests
import pandas as pd
from bs4 import BeautifulSoup
import time
import os
import re


# ============================================================
# CONFIGURATION
# ============================================================

# Premier League page on Transfermarkt
# The "GB1" is Transfermarkt's ID for the Premier League
LEAGUE_URL = "https://www.transfermarkt.co.uk/premier-league/startseite/wettbewerb/GB1/saison_id/{season_year}"

# Seasons to scrape (use the starting year of each season)
# e.g., 2024 = the 2024-2025 season
SEASON_YEARS = [2024, 2023, 2022]

# Transfermarkt blocks requests without a proper User-Agent
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# Delay between requests — Transfermarkt is stricter than FBref
REQUEST_DELAY = 6

# Output directory
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "raw")


# ============================================================
# STEP 1: GET ALL TEAM URLs FOR THE LEAGUE
# ============================================================

def get_team_urls(season_year):
    """
    Scrape the Premier League page to get URLs for all 20 teams.
    
    Returns a list of dictionaries with team name and URL.
    """
    url = LEAGUE_URL.format(season_year=season_year)
    print(f"\nFetching team list from: {url}")
    
    try:
        response = requests.get(url, headers=HEADERS)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        
        teams = []
        
        # Team names are inside the main league table
        # They appear as links with class "vereinprofil_tooltip"
        team_links = soup.find_all("a", class_="vereinprofil_tooltip")
        
        seen_teams = set()  # avoid duplicates (each team appears multiple times)
        
        for link in team_links:
            team_name = link.get("title", "").strip()
            team_href = link.get("href", "")
            
            # Skip empty or duplicate entries
            if not team_name or not team_href or team_name in seen_teams:
                continue
            
            # Build the full URL
            team_url = f"https://www.transfermarkt.co.uk{team_href}"
            teams.append({"team_name": team_name, "team_url": team_url})
            seen_teams.add(team_name)
        
        print(f"  Found {len(teams)} teams")
        return teams
        
    except requests.exceptions.RequestException as e:
        print(f"  ERROR: {e}")
        return []


# ============================================================
# STEP 2: GET ALL PLAYER URLs FOR A TEAM
# ============================================================

def get_player_urls(team_name, team_url, season_year):
    """
    Scrape a team's page to get URLs for all players in the squad.
    
    Transfermarkt team URLs look like:
    /manchester-city/startseite/verein/281/saison_id/2024
    
    We need to make sure we're getting the right season's squad.
    
    Returns a list of dictionaries with player info and URL.
    """
    # Modify URL to include season
    # Replace the current URL path to point to the detailed squad page
    team_id = re.search(r"/verein/(\d+)", team_url)
    if not team_id:
        print(f"  Could not extract team ID from {team_url}")
        return []
    
    team_id = team_id.group(1)
    team_slug = team_url.split("/")[3]  # e.g., "manchester-city"
    
    squad_url = (
        f"https://www.transfermarkt.co.uk/{team_slug}"
        f"/kader/verein/{team_id}/saison_id/{season_year}/plus/1"
    )
    
    print(f"  Fetching squad: {team_name}")
    
    try:
        time.sleep(REQUEST_DELAY)
        response = requests.get(squad_url, headers=HEADERS)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        
        players = []
        
        # Player links are inside the squad table with class "spielprofil_tooltip"
        player_links = soup.find_all("a", class_="spielprofil_tooltip")
        
        seen_players = set()
        
        for link in player_links:
            player_name = link.get("title", link.text).strip()
            player_href = link.get("href", "")
            
            if not player_name or not player_href or player_name in seen_players:
                continue
            
            # Extract player ID from the URL
            player_id_match = re.search(r"/spieler/(\d+)", player_href)
            if not player_id_match:
                continue
            
            player_id = player_id_match.group(1)
            player_slug = player_href.split("/")[1]  # e.g., "erling-haaland"
            
            players.append({
                "player_name": player_name,
                "player_id": player_id,
                "player_slug": player_slug,
                "team": team_name,
            })
            seen_players.add(player_name)
        
        print(f"    Found {len(players)} players")
        return players
        
    except requests.exceptions.RequestException as e:
        print(f"    ERROR: {e}")
        return []


# ============================================================
# STEP 3: GET INJURY HISTORY FOR A SINGLE PLAYER
# ============================================================

def get_player_injuries(player_info):
    """
    Scrape a player's injury history page from Transfermarkt.
    
    The injury page URL pattern is:
    /player-slug/verletzungen/spieler/PLAYER_ID/plus/1
    
    "verletzungen" is German for "injuries" — Transfermarkt's source
    code uses German terms throughout.
    
    Returns a list of injury records for the player.
    """
    injury_url = (
        f"https://www.transfermarkt.co.uk/"
        f"{player_info['player_slug']}/verletzungen/spieler/"
        f"{player_info['player_id']}/plus/1"
    )
    
    try:
        time.sleep(REQUEST_DELAY)
        response = requests.get(injury_url, headers=HEADERS)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, "html.parser")
        
        injuries = []
        
        # The injury table has class "grid-view"
        # Find the main content table
        injury_table = soup.find("table", class_="items")
        
        if not injury_table:
            # No injury table means the player has no recorded injuries
            return [{
                "player_name": player_info["player_name"],
                "player_id": player_info["player_id"],
                "team": player_info["team"],
                "season": "N/A",
                "injury": "No injuries recorded",
                "date_from": None,
                "date_until": None,
                "days_missed": 0,
                "games_missed": 0,
            }]
        
        # Parse each row in the injury table
        rows = injury_table.find("tbody")
        if not rows:
            return []
        
        for row in rows.find_all("tr"):
            cells = row.find_all("td")
            
            if len(cells) < 5:
                continue
            
            # Extract data from each cell
            # Column order: Season | Injury | From | Until | Days | Games missed
            season = cells[0].text.strip() if len(cells) > 0 else ""
            injury_type = cells[1].text.strip() if len(cells) > 1 else ""
            date_from = cells[2].text.strip() if len(cells) > 2 else ""
            date_until = cells[3].text.strip() if len(cells) > 3 else ""
            days_missed = cells[4].text.strip() if len(cells) > 4 else "0"
            games_missed = cells[5].text.strip() if len(cells) > 5 else "0"
            
            # Clean up the days/games values (remove non-numeric characters)
            days_missed = re.sub(r"[^\d]", "", str(days_missed)) or "0"
            games_missed = re.sub(r"[^\d]", "", str(games_missed)) or "0"
            
            injuries.append({
                "player_name": player_info["player_name"],
                "player_id": player_info["player_id"],
                "team": player_info["team"],
                "season": season,
                "injury": injury_type,
                "date_from": date_from,
                "date_until": date_until,
                "days_missed": int(days_missed),
                "games_missed": int(games_missed),
            })
        
        return injuries
        
    except requests.exceptions.RequestException as e:
        print(f"      ERROR fetching injuries for {player_info['player_name']}: {e}")
        return []


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """
    Main function — orchestrates the 3-step scraping process.
    
    Step 1: Get all team URLs
    Step 2: For each team, get all player URLs
    Step 3: For each player, scrape injury history
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_injuries = []
    all_players = []
    
    for season_year in SEASON_YEARS:
        season_label = f"{season_year}-{season_year + 1}"
        print(f"\n{'='*60}")
        print(f"SEASON: {season_label}")
        print(f"{'='*60}")
        
        # Step 1: Get team URLs
        teams = get_team_urls(season_year)
        
        if not teams:
            print(f"  No teams found for {season_label}, skipping...")
            continue
        
        # Step 2 & 3: For each team, get players and their injuries
        for team_idx, team in enumerate(teams):
            print(f"\n[{team_idx + 1}/{len(teams)}] {team['team_name']}")
            
            # Get player URLs for this team
            players = get_player_urls(
                team["team_name"], team["team_url"], season_year
            )
            
            # Track all players for the roster file
            for player in players:
                player["season"] = season_label
            all_players.extend(players)
            
            # Get injury history for each player
            for p_idx, player in enumerate(players):
                print(f"    [{p_idx + 1}/{len(players)}] {player['player_name']}...", end="")
                
                injuries = get_player_injuries(player)
                all_injuries.extend(injuries)
                
                injury_count = len([i for i in injuries if i["injury"] != "No injuries recorded"])
                print(f" {injury_count} injuries found")
            
            # Save progress after each team (in case the script crashes)
            temp_df = pd.DataFrame(all_injuries)
            temp_file = os.path.join(OUTPUT_DIR, "transfermarkt_injuries_progress.csv")
            temp_df.to_csv(temp_file, index=False)
            print(f"  Progress saved ({len(all_injuries)} total injury records)")
    
    # Save final outputs
    if all_injuries:
        injuries_df = pd.DataFrame(all_injuries)
        injuries_file = os.path.join(OUTPUT_DIR, "transfermarkt_injuries.csv")
        injuries_df.to_csv(injuries_file, index=False)
        print(f"\n{'='*60}")
        print(f"COMPLETE — Injury data saved: {injuries_file}")
        print(f"Total injury records: {len(injuries_df)}")
        print(f"Players with injuries: {injuries_df[injuries_df['injury'] != 'No injuries recorded']['player_name'].nunique()}")
        print(f"{'='*60}")
    
    if all_players:
        players_df = pd.DataFrame(all_players)
        players_file = os.path.join(OUTPUT_DIR, "transfermarkt_players.csv")
        players_df.to_csv(players_file, index=False)
        print(f"Player roster saved: {players_file}")
        print(f"Total player records: {len(players_df)}")


if __name__ == "__main__":
    main()
