import os
from typing import List, Tuple
import pandas as pd
from bs4 import BeautifulSoup
from .standings import get_html, BASE_URL


def parse_race_list(html: str, season: int) -> pd.DataFrame:
    """
    Parse the 'RACE RESULTS' page for a given season, e.g.
      https://www.formula1.com/en/results/2023/races

    Returns a DataFrame with one row per race:
      [season, round, race_name, race_date, winner_name, winner_code,
       winner_team, laps, time, race_url, race_id, race_slug]
    """
    soup = BeautifulSoup(html, "lxml")

    table = soup.find("table")
    if table is None:
        raise RuntimeError("Could not find races table on the page.")

    rows: List[dict] = []
    round_no = 0

    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue

        texts = [c.get_text(strip=True, separator=" ") for c in cells]

        # Header row starts with "Grand Prix"
        if texts[0].lower().startswith("grand"):
            continue

        # Expect: Grand Prix | Date | Winner | Team | Laps | Time
        if len(cells) < 6:
            print("Skipping race row (unexpected number of columns):", texts)
            continue

        round_no += 1

        gp_cell = cells[0]
        date_cell = cells[1]
        winner_cell = cells[2]
        team_cell = cells[3]
        laps_cell = cells[4]
        time_cell = cells[5]

        # Race link (to race-result page) is inside the Grand Prix cell
        link = gp_cell.find("a", href=True)
        if not link:
            print("No link found in race row, skipping:", texts)
            continue

        href = link["href"]
        # Make it absolute
        if href.startswith("/"):
            race_url = BASE_URL + href
        else:
            race_url = href

        # Race meta
        race_name = gp_cell.get_text(strip=True, separator=" ")
        race_date = date_cell.get_text(strip=True, separator=" ")

        winner_full = winner_cell.get_text(strip=True, separator=" ")
        winner_parts = winner_full.split(" ")
        if len(winner_parts) >= 2:
            winner_code = winner_parts[-1]
            winner_name = " ".join(winner_parts[:-1])
        else:
            winner_code = winner_full
            winner_name = winner_full

        winner_team = team_cell.get_text(strip=True, separator=" ")

        laps_text = laps_cell.get_text(strip=True)
        time_text = time_cell.get_text(strip=True)

        try:
            laps = int(laps_text)
        except ValueError:
            laps = None

        # Extract race_id and slug from URL:
        # /en/results/2023/races/1143/australia/race-result
        parts = href.strip("/").split("/")
        race_id = None
        race_slug = None
        if len(parts) >= 7:
            race_id = parts[5]
            race_slug = parts[6]

        rows.append(
            {
                "season": season,
                "round": round_no,
                "race_name": race_name,
                "race_date": race_date,
                "winner_name": winner_name,
                "winner_code": winner_code,
                "winner_team": winner_team,
                "laps": laps,
                "time": time_text,
                "race_url": race_url,
                "race_id": race_id,
                "race_slug": race_slug,
            }
        )

    if not rows:
        raise RuntimeError("Parsed 0 races from race list page. HTML may have changed.")

    df = pd.DataFrame(rows)
    return df


def scrape_race_list(season: int) -> pd.DataFrame:
    """
    High-level function: scrape the race list for a given season.
    """
    url = f"{BASE_URL}/en/results/{season}/races"
    html = get_html(url)
    return parse_race_list(html, season)


def parse_race_result(
    html: str,
    season: int,
    round_no: int,
    race_name: str,
    race_date: str,
    race_id: str | None = None,
    race_slug: str | None = None,
) -> pd.DataFrame:
    """
    Parse the 'Race Result' page into a per-driver table.

    Expected columns:
      Pos | No | Driver | Team | Laps | Time / Retired | Pts
    """
    soup = BeautifulSoup(html, "lxml")

    table = soup.find("table")
    if table is None:
        raise RuntimeError("Could not find race result table on the page.")

    rows: List[dict] = []

    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue

        texts = [c.get_text(strip=True, separator=" ") for c in cells]

        # Skip header row
        if texts[0].lower().startswith("pos"):
            continue

        # Expect 7 columns: Pos, No, Driver, Team, Laps, Time/Retired, Pts
        if len(cells) < 7:
            print("Skipping result row (unexpected number of columns):", texts)
            continue

        pos_text = cells[0].get_text(strip=True)
        car_no_text = cells[1].get_text(strip=True)
        driver_full = cells[2].get_text(strip=True, separator=" ")
        team = cells[3].get_text(strip=True, separator=" ")
        laps_text = cells[4].get_text(strip=True)
        time_retired = cells[5].get_text(strip=True, separator=" ")
        pts_text = cells[6].get_text(strip=True)

        # Driver name + code
        parts = driver_full.split(" ")
        if len(parts) >= 2:
            driver_code = parts[-1]
            driver_name = " ".join(parts[:-1])
        else:
            driver_code = driver_full
            driver_name = driver_full

        # Position + car number can be non-numeric (e.g. DQ, DNS)
        try:
            position = int(pos_text)
        except ValueError:
            position = None  # keep raw text separately

        try:
            car_number = int(car_no_text)
        except ValueError:
            car_number = None

        try:
            laps = int(laps_text)
        except ValueError:
            laps = None

        try:
            points = float(pts_text)
        except ValueError:
            points = 0.0  # often blank for non-scorers

        rows.append(
            {
                "season": season,
                "round": round_no,
                "race_name": race_name,
                "race_date": race_date,
                "race_id": race_id,
                "race_slug": race_slug,
                "position_text": pos_text,
                "position": position,
                "car_number": car_number,
                "driver_code": driver_code,
                "driver_name": driver_name,
                "team": team,
                "laps": laps,
                "time_retired": time_retired,
                "points": points,
            }
        )

    if not rows:
        raise RuntimeError("Parsed 0 rows from race result page. HTML may have changed.")

    df = pd.DataFrame(rows)
    return df


def scrape_race_results_for_season(season: int) -> pd.DataFrame:
    """
    For a given season:
      1) Scrape race list
      2) For each race, scrape full race results
      3) Concatenate to one big DataFrame and save CSV

    Returns the combined DataFrame for that season.
    """
    print(f"\n=== Scraping race list for season {season} ===")
    race_list_df = scrape_race_list(season)
    print(f"Found {len(race_list_df)} races in {season}")

    all_results = []

    for _, race in race_list_df.iterrows():
        race_name = race["race_name"]
        race_date = race["race_date"]
        round_no = int(race["round"])
        race_url = race["race_url"]
        race_id = race.get("race_id")
        race_slug = race.get("race_slug")

        print(f"  -> Scraping R{round_no:02d} {race_name} ({race_url})")

        html = get_html(race_url)
        race_df = parse_race_result(
            html,
            season=season,
            round_no=round_no,
            race_name=race_name,
            race_date=race_date,
            race_id=race_id,
            race_slug=race_slug,
        )
        all_results.append(race_df)

    season_results = pd.concat(all_results, ignore_index=True)

    # ensure directory exists
    os.makedirs("data/raw", exist_ok=True)
    out_path = f"data/raw/race_results_{season}.csv"
    season_results.to_csv(out_path, index=False)
    print(f"\n[OK] Season {season}: {len(season_results)} rows -> {out_path}")

    return season_results


def scrape_race_results_multi(start_season: int, end_season: int) -> pd.DataFrame:
    """
    Scrape race results for all seasons in [start_season, end_season].
    Saves one CSV per season and one combined CSV.
    """
    all_dfs = []

    for season in range(start_season, end_season + 1):
        try:
            df = scrape_race_results_for_season(season)
            all_dfs.append(df)
        except Exception as e:
            print(f"[ERROR] Season {season} failed: {e}")

    if not all_dfs:
        raise RuntimeError("No race results scraped successfully.")

    combined = pd.concat(all_dfs, ignore_index=True)
    out_path = f"data/raw/race_results_{start_season}_{end_season}.csv"
    combined.to_csv(out_path, index=False)
    print(
        f"\n[OK] Combined race results {start_season}-{end_season}: "
        f"{len(combined)} rows -> {out_path}"
    )
    return combined


if __name__ == "__main__":
    # Start with one season to test (less load, easier debugging).
    # You can expand this range later.
    START_SEASON = 2015
    END_SEASON = 2024

    scrape_race_results_multi(START_SEASON, END_SEASON)
