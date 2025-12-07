import os
from pathlib import Path

import pandas as pd


RAW_DATA_DIR = Path("data/raw")
PROCESSED_DATA_DIR = Path("data/processed")


def build_driver_race_dataset(
    race_results_path: str = "data/raw/race_results_2023.csv",
    out_path: str | None = None,
) -> pd.DataFrame:
    """
    Build an ML-ready dataset at the driver-race level.

    Input:  race_results_*.csv produced by f1scraper.races
            (one row per driver per race, with actual finishing position + points)
    Output: one row per driver per race, with history-based features + label:
            - is_winner: 1 if this driver won this race, else 0
    """
    race_results_path = Path(race_results_path)
    if not race_results_path.exists():
        raise FileNotFoundError(f"Race results file not found: {race_results_path}")

    print(f"Loading race results from {race_results_path}")
    df = pd.read_csv(race_results_path)

    # Make sure race_date stays as whatever is in the CSV (string like "05-Mar")
    if "race_date" in df.columns:
        df["race_date"] = df["race_date"].astype(str).str.strip()

    # Keep only rows with a valid numeric position (drop DNS/DNF classification if needed)
    if "position" in df.columns:
        df = df[df["position"].notna()].copy()

    # Sort so cumulative stats are in the right order
    # Use season + round + position; don't rely on parsed dates here.
    sort_cols = [c for c in ["season", "round", "position"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    df["is_podium"] = (df["position"] <= 3).astype(int)


    # --- History-based features ---

    # Number of races completed before this race (per season, per driver)
    df["races_before"] = df.groupby(["season", "driver_code"]).cumcount()

    df["podiums_before"] = (
    df.groupby(["season", "driver_code"])["is_podium"]
    .cumsum()
    .shift(fill_value=0)
    )


    # Points collected before this race
    df["points_before"] = (
        df.groupby(["season", "driver_code"])["points"]
        .cumsum()
        .shift(fill_value=0)
    )

    # Team-level history: total team points before this race
    df["team_points_before"] = (
        df.groupby(["season", "team"])["points"]
        .cumsum()
        .shift(fill_value=0)
    )

    # Average finishing position over last 3 races (for this driver, in this season)
    df["avg_finish_last_3"] = (
        df.groupby(["season", "driver_code"])["position"]
        .transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    )

    # Decide output path
    if out_path is None:
        season_min = int(df["season"].min())
        season_max = int(df["season"].max())
        if season_min == season_max:
            out_name = f"driver_race_dataset_{season_min}.csv"
        else:
            out_name = f"driver_race_dataset_{season_min}_{season_max}.csv"

        out_path = PROCESSED_DATA_DIR / out_name
    else:
        out_path = Path(out_path)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved driver-race dataset with {len(df)} rows to {out_path}")

    return df


if __name__ == "__main__":
    build_driver_race_dataset(
        race_results_path="data/raw/race_results_2015_2024.csv",
    )
