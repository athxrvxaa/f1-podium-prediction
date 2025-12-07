import requests
from bs4 import BeautifulSoup
import pandas as pd
from typing import List
import os
import re


BASE_URL = "https://www.formula1.com"

def get_html(url:str) -> str:
    headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
    }

    resp = requests.get(url,headers=headers)
    resp.raise_for_status()
    return resp.text

def parse_driver_standings(html: str, season: int) -> pd.DataFrame:
    soup = BeautifulSoup(html, "lxml")

    table = soup.find('table')
    if table is None:
        raise RuntimeError("Could not find standings table on the page.")
    
    rows: List[dict] = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th","td"])
        if not cells:
            continue

        texts = [c.get_text(strip=True) for c in cells]

        # Skip header row that starts with "Pos"
        if texts[0].lower().startswith("pos"):
            continue

        if len(texts) < 5:
            print("Skipping row (unexpected number of columns):", texts)
            continue

        pos_text = texts[0]
        driver_full = texts[1]
        nationality = texts[2]
        team = texts[3]
        points_text = texts[4]

        # --- new parsing logic for driver name + code ---
        text = driver_full.strip()
        if len(text) > 3:
            driver_code = text[-3:]
            name_raw = text[:-3]
            driver_name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name_raw)
        else:
            driver_code = text
            driver_name = text
        # ------------------------------------------------

        try:
            position = int(pos_text)
        except ValueError:
            print("Could not parse position:", pos_text)
            continue

        try:
            points = float(points_text)
        except ValueError:
            print("Could not parse points:", points_text)
            continue

        rows.append(
            {
                "season": season,
                "position": position,
                "driver_code": driver_code,
                "driver_name": driver_name,
                "nationality": nationality,
                "team": team,
                "points": points,
            }
        )

    if not rows:
        raise RuntimeError("Parsed 0 rows from standings table. HTML may have changed.")
        
    df = pd.DataFrame(rows).sort_values("position").reset_index(drop=True)
    return df

    

def scrape_driver_standings(season:int) -> pd.DataFrame:
    url = f"{BASE_URL}/en/results/{season}/drivers"
    html = get_html(url)
    df = parse_driver_standings(html, season)
    return df

def scrape_driver_standings_multi(start_season: int, end_season: int) -> pd.DataFrame:
    all_dfs = []

    for season in range(start_season, end_season + 1):
        try:
            print(f"\n=== Scraping season {season} ===")
            df = scrape_driver_standings(season)

            out_path = f"data/raw/driver_standings_{season}.csv"
            df.to_csv(out_path, index=False)
            print(f"[OK] {season}: {len(df)} rows -> {out_path}")

            all_dfs.append(df)

        except Exception as e:
            print(f"[ERROR] Failed for season {season}: {e}")

    if not all_dfs:
        raise RuntimeError("No seasons scraped successfully.")

    combined = pd.concat(all_dfs, ignore_index=True)
    combined_out = f"data/raw/driver_standings_{start_season}_{end_season}.csv"
    combined.to_csv(combined_out, index=False)
    print(
        f"\nCombined {len(all_dfs)} seasons "
        f"({start_season}-{end_season}) -> {combined_out} "
        f"with {len(combined)} total rows."
    )
    return combined




if __name__ == "__main__":
    START_SEASON = 2010
    END_SEASON = 2024

    scrape_driver_standings_multi(START_SEASON, END_SEASON)