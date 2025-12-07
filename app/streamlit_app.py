import joblib
import pandas as pd
import numpy as np
from pathlib import Path

import streamlit as st

# --------------------
# PATHS & CONSTANTS
# --------------------
MODEL_PATH = Path("models/f1_win_model.pkl")   # podium model, name is fine
SCALER_PATH = Path("models/scaler.pkl")
DATA_PATH = Path("data/processed/driver_race_dataset_2015_2024.csv")

FEATURES = [
    "races_before",
    "podiums_before",
    "points_before",
    "team_points_before",
    "avg_finish_last_3",
]


# --------------------
# LOAD ARTIFACTS
# --------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


@st.cache_resource
def load_model_and_scaler():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


# --------------------
# APP LAYOUT
# --------------------
st.set_page_config(
    page_title="F1 Podium Predictor",
    layout="wide",
)

st.title("🏎️ F1 Podium Prediction Dashboard")
st.caption(
    "Multi-season (2015–2024) machine learning model predicting the probability "
    "that each driver finishes on the **podium (Top 3)**."
)

df = load_data()
model, scaler = load_model_and_scaler()

# Make sure our label / helper columns exist
df["is_podium"] = (df["position"] <= 3).astype(int)

# Unique races meta
race_meta = (
    df[["season", "round", "race_name"]]
    .drop_duplicates()
    .sort_values(["season", "round"])
)

# --------------------
# SIDEBAR CONTROLS
# --------------------
st.sidebar.header("⚙️ Controls")

seasons = sorted(race_meta["season"].unique())
default_season = max(seasons)
selected_season = st.sidebar.selectbox("Season", seasons, index=seasons.index(default_season))

rounds_in_season = race_meta[race_meta["season"] == selected_season].sort_values("round")
round_labels = [
    f"Round {int(r)} — {name}"
    for r, name in zip(rounds_in_season["round"], rounds_in_season["race_name"])
]
round_values = list(rounds_in_season["round"])

selected_round_label = st.sidebar.selectbox("Race", round_labels)
selected_round = round_values[round_labels.index(selected_round_label)]

st.sidebar.markdown("---")
st.sidebar.write("Model trained on **2015–2023**, evaluated on **2024**.")


# --------------------
# FILTER DATA FOR SELECTED RACE
# --------------------
race_df = df[(df["season"] == selected_season) & (df["round"] == selected_round)].copy()

if race_df.empty:
    st.error("No data found for this race. Try another one.")
    st.stop()

race_name = race_df.iloc[0]["race_name"]

st.subheader(f"📍 {selected_season} — {race_name}")

# --------------------
# MAKE PREDICTIONS
# --------------------
X = race_df[FEATURES].fillna(0)
X_scaled = scaler.transform(X)
race_df["podium_proba"] = model.predict_proba(X_scaled)[:, 1]

# Sort by predicted probability (descending)
race_df = race_df.sort_values("podium_proba", ascending=False).reset_index(drop=True)

# Add nice display columns
race_df["podium_proba_%"] = (race_df["podium_proba"] * 100).round(1)
race_df["actual_podium"] = np.where(race_df["position"] <= 3, "✅ Yes", "")
race_df["avg_finish_last_3"] = race_df["avg_finish_last_3"].fillna("N/A")

# --------------------
# TOP SUMMARY BOX
# --------------------
top_pick = race_df.iloc[0]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Top Pick",
        f"{top_pick['driver_name']}",
        help="Driver with highest predicted podium probability",
    )
with col2:
    st.metric(
        "Top Pick Podium Chance",
        f"{top_pick['podium_proba_%']} %",
    )
with col3:
    actual_text = (
        "Finished on Podium"
        if top_pick["position"] <= 3
        else f"Finished P{int(top_pick['position'])}"
    )
    st.metric(
        "Actual Result (Historic Data)",
        actual_text,
    )

st.markdown("---")

# --------------------
# MAIN TABLE: PREDICTED PODIUM PROBABILITIES
# --------------------
st.subheader("🏁 Predicted Podium Probabilities (Per Driver)")

display_cols = [
    "driver_name",
    "team",
    "podium_proba_%",
    "position",
    "actual_podium",
    "races_before",
    "podiums_before",
    "points_before",
    "avg_finish_last_3",
]

st.dataframe(
    race_df[display_cols]
    .rename(
        columns={
            "driver_name": "Driver",
            "team": "Team",
            "podium_proba_%": "Podium Probability (%)",
            "position": "Finish Position",
            "actual_podium": "On Podium?",
            "races_before": "Races Before",
            "podiums_before": "Podiums Before",
            "points_before": "Points Before",
            "avg_finish_last_3": "Avg Finish (Last 3)",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.markdown("---")

# --------------------
# MODEL VS ACTUAL PODIUM
# --------------------
st.subheader("🔍 Model vs Actual Podium")

predicted_podium = race_df.head(3)[["driver_name", "team", "podium_proba_%", "position"]]
actual_podium = (
    race_df.sort_values("position")
    .head(3)[["driver_name", "team", "podium_proba_%", "position"]]
)

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Model Predicted Top 3**")
    st.table(
        predicted_podium.rename(
            columns={
                "driver_name": "Driver",
                "team": "Team",
                "podium_proba_%": "Predicted Podium Probability (%)",
                "position": "Actual Position",
            }
        )
    )

with col_right:
    st.markdown("**Actual Top 3 Finishers**")
    st.table(
        actual_podium.rename(
            columns={
                "driver_name": "Driver",
                "team": "Team",
                "podium_proba_%": "Predicted Podium Probability (%)",
                "position": "Actual Position",
            }
        )
    )

st.caption(
    "Note: This app uses historical data; for past races, 'Actual Position' is known. "
    "For future races, the same model can be used to forecast podium chances."
)
