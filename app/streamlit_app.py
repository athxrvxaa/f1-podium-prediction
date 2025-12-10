# app/streamlit_app.py

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import streamlit as st

# --------------------
# CONFIG & PATHS
# --------------------
MODEL_PATH = Path("models/f1_win_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")
DATA_PATH = Path("data/processed/driver_race_dataset_2015_2024.csv")

# Use either a local image (recommended) or a remote URL
HEADER_IMAGE_PATH = Path("app/static/header.jpg")  # put a 4K F1 image here
HEADER_IMAGE_URL = ""  # or paste an online F1 image URL here

FEATURES = [
    "races_before",
    "podiums_before",
    "points_before",
    "team_points_before",
    "avg_finish_last_3",
]


# --------------------
# CUSTOM CSS / THEME
# --------------------
def inject_css():
    st.markdown(
        """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background: radial-gradient(circle at top, #1c2540 0, #050816 55%, #020310 100%);
        color: #E6EEF3;
    }

    /* Hero container */
    .hero-container {
        border-radius: 18px;
        overflow: hidden;
        position: relative;
        box-shadow: 0 18px 40px rgba(0, 0, 0, 0.7);
        margin-bottom: 1rem;
    }

    .hero-overlay {
        position: absolute;
        inset: 0;
        background: linear-gradient(120deg, rgba(3,7,18,0.75), rgba(3,7,18,0.25));
        display:flex;
        flex-direction:column;
        justify-content:flex-end;
        padding: 22px 28px;
    }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0;
        color: #FFFFFF;
        letter-spacing: -0.03em;
    }

    .hero-subtitle {
        margin-top: 4px;
        font-size: 0.9rem;
        color: #C7D5E5;
    }

    .metric-card {
        background: linear-gradient(145deg, rgba(255,255,255,0.03), rgba(9,12,28,0.9));
        border-radius: 16px;
        padding: 14px 16px;
        border: 1px solid rgba(148,163,184,0.3);
        box-shadow: 0 10px 30px rgba(0,0,0,0.35);
    }

    .metric-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9CAAC3;
        margin-bottom: 4px;
    }

    .metric-value-main {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F9FAFB;
    }

    .metric-subtext {
        font-size: 0.8rem;
        color: #AEB9D3;
        margin-top: 3px;
    }

    .driver-row {
        font-size: 0.88rem;
        margin-bottom: 6px;
    }

    .driver-name {
        font-weight: 600;
        color: #E5EDF7;
    }

    .driver-team {
        font-size: 0.72rem;
        color: #9CAAC3;
    }

    .prob-bar-outer {
        width: 52%;
        height: 16px;
        background: rgba(15,23,42,0.9);
        border-radius: 999px;
        overflow: hidden;
        border: 1px solid rgba(148,163,184,0.35);
    }

    .prob-bar-inner {
        height: 100%;
        background: linear-gradient(90deg,#f97373,#fb923c,#fde047);
    }

    .prob-label {
        min-width: 55px;
        text-align: right;
        font-size: 0.8rem;
        color: #E5EDF7;
    }

    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }

    .stDataFrame table {
        background-color: rgba(15,23,42,0.7) !important;
        color: #E5EDF7 !important;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )


# --------------------
# LOADERS (CACHED)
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
# MAIN APP
# --------------------
def main():
    st.set_page_config(
        page_title="F1 Podium Prediction Dashboard",
        layout="wide",
    )
    inject_css()

    df = load_data()
    model, scaler = load_model_and_scaler()

    # Ensure target exists
    df["is_podium"] = (df["position"] <= 3).astype(int)

    # ---------------- HERO / HEADER ----------------
    if HEADER_IMAGE_PATH.exists() or HEADER_IMAGE_URL:
        # Build HTML hero with image
        if HEADER_IMAGE_PATH.exists():
            img_src = f"static/{HEADER_IMAGE_PATH.name}"
            # Note: for local dev, Streamlit serves from same dir; for cloud this works if file is tracked
        else:
            img_src = HEADER_IMAGE_URL

        st.markdown(
            f"""
            <div class="hero-container">
              <img src="{img_src}" style="width:100%; height:260px; object-fit:cover;" />
              <div class="hero-overlay">
                <div>
                    <div class="hero-title">F1 Podium Prediction Dashboard</div>
                    <div class="hero-subtitle">
                        Multi-season (2015–2024) ML model estimating podium probabilities (Top 3 finishers)
                    </div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown("## 🏁 F1 Podium Prediction Dashboard")
        st.caption("Multi-season (2015–2024) ML model estimating podium probabilities (Top 3 finishers).")

    # ---------------- SIDEBAR CONTROLS ----------------
    st.sidebar.header("⚙️ Controls")

    race_meta = (
        df[["season", "round", "race_name"]]
        .drop_duplicates()
        .sort_values(["season", "round"])
    )

    seasons = sorted(race_meta["season"].unique())
    default_season = max(seasons)

    selected_season = st.sidebar.selectbox(
        "Season",
        seasons,
        index=seasons.index(default_season),
    )

    rounds_in_season = race_meta[race_meta["season"] == selected_season].sort_values(
        "round"
    )
    round_labels = [
        f"Round {int(r)} — {name}"
        for r, name in zip(rounds_in_season["round"], rounds_in_season["race_name"])
    ]
    round_values = list(rounds_in_season["round"])

    selected_round_label = st.sidebar.selectbox("Race", round_labels)
    selected_round = round_values[round_labels.index(selected_round_label)]

    st.sidebar.markdown("---")
    st.sidebar.write("**Training:** 2015–2023  \n**Evaluation:** 2024")

    # Quick static metrics (or recompute if you want to be fancy)
    st.sidebar.write("**Model Performance (2024)**")
    st.sidebar.write("• ROC-AUC ≈ `0.86`")
    st.sidebar.write("• Precision@1 ≈ `0.50`")

    # ---------------- FILTER RACE DATA ----------------
    race_df = df[
        (df["season"] == selected_season) & (df["round"] == selected_round)
    ].copy()

    if race_df.empty:
        st.error("No data found for this race. Try a different selection.")
        return

    race_name = race_df.iloc[0]["race_name"]
    st.markdown(
        f"### {selected_season} — {race_name}",
    )

    # Create a separate display column for avg_finish_last_3 (do NOT break numeric feature!)
    race_df["avg_finish_last_3_display"] = race_df["avg_finish_last_3"].round(2)
    race_df["avg_finish_last_3_display"] = race_df["avg_finish_last_3_display"].astype(
        "Float64"
    )
    race_df["avg_finish_last_3_display"] = race_df["avg_finish_last_3_display"].astype(
        str
    )
    race_df.loc[
        race_df["avg_finish_last_3"].isna(), "avg_finish_last_3_display"
    ] = "N/A"

    # ---------------- PREDICTIONS ----------------
    X = race_df[FEATURES].fillna(0)
    X_scaled = scaler.transform(X)
    race_df["podium_proba"] = model.predict_proba(X_scaled)[:, 1]
    race_df = race_df.sort_values("podium_proba", ascending=False).reset_index(
        drop=True
    )
    race_df["podium_proba_%"] = (race_df["podium_proba"] * 100).round(1)
    race_df["actual_podium_flag"] = np.where(
        race_df["position"] <= 3, "✅ Yes", ""
    )

    # ---------------- TOP METRICS ROW ----------------
    top_pick = race_df.iloc[0]

    col1, col2, col3 = st.columns([3, 2, 2])
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Model Top Pick</div>
              <div class="metric-value-main">{top_pick['driver_name']}</div>
              <div class="metric-subtext">{top_pick['team']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Top Pick Podium Chance</div>
              <div class="metric-value-main">{top_pick['podium_proba_%']}%</div>
              <div class="metric-subtext">Estimated probability of finishing in the Top 3</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        if top_pick["position"] <= 3:
            actual_text = "Finished on the podium"
        else:
            actual_text = f"Finished P{int(top_pick['position'])}"
        st.markdown(
            f"""
            <div class="metric-card">
              <div class="metric-label">Historic Outcome</div>
              <div class="metric-value-main">{actual_text}</div>
              <div class="metric-subtext">Model evaluated on past races for this view</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ---------------- PROBABILITY BARS + MINI CHART ----------------
    left_col, right_col = st.columns([3, 1])

    with left_col:
        st.markdown('<div class="section-header">🏁 Predicted Podium Probabilities</div>', unsafe_allow_html=True)
        for i, row in race_df.iterrows():
            name = row["driver_name"]
            team = row["team"]
            prob = float(row["podium_proba"])
            pct = row["podium_proba_%"]

            st.markdown(
                f"""
                <div class="driver-row">
                  <div style="display:flex; align-items:center; justify-content:space-between;">
                    <div style="min-width:210px;">
                      <span class="driver-name">{i+1}. {name}</span><br/>
                      <span class="driver-team">{team}</span>
                    </div>
                    <div class="prob-bar-outer">
                      <div class="prob-bar-inner" style="width:{prob*100:.1f}%;"></div>
                    </div>
                    <div class="prob-label">{pct:.1f}%</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        st.markdown('<div class="section-header">Top Drivers</div>', unsafe_allow_html=True)
        top8 = race_df.head(8)[["driver_name", "podium_proba_%"]].set_index("driver_name")
        st.bar_chart(top8)

    st.markdown("---")

    # ---------------- DETAILED TABLE & MODEL VS ACTUAL ----------------
    st.markdown('<div class="section-header">🔍 Detailed View</div>', unsafe_allow_html=True)

    display_cols = [
        "driver_name",
        "team",
        "podium_proba_%",
        "position",
        "actual_podium_flag",
        "races_before",
        "podiums_before",
        "points_before",
        "avg_finish_last_3_display",
    ]

    st.dataframe(
        race_df[display_cols].rename(
            columns={
                "driver_name": "Driver",
                "team": "Team",
                "podium_proba_%": "Podium Probability (%)",
                "position": "Finish Position",
                "actual_podium_flag": "On Podium?",
                "races_before": "Races Before",
                "podiums_before": "Podiums Before",
                "points_before": "Points Before",
                "avg_finish_last_3_display": "Avg Finish (Last 3)",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Model vs Actual Podium (Top 3)")

    predicted_top3 = race_df.head(3)[
        ["driver_name", "team", "podium_proba_%", "position"]
    ]
    actual_top3 = (
        race_df.sort_values("position")
        .head(3)[["driver_name", "team", "podium_proba_%", "position"]]
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Model Predicted Top 3**")
        st.table(
            predicted_top3.rename(
                columns={
                    "driver_name": "Driver",
                    "team": "Team",
                    "podium_proba_%": "Predicted Podium (%)",
                    "position": "Actual Position",
                }
            )
        )

    with c2:
        st.markdown("**Actual Top 3 Finishers**")
        st.table(
            actual_top3.rename(
                columns={
                    "driver_name": "Driver",
                    "team": "Team",
                    "podium_proba_%": "Model Podium (%)",
                    "position": "Actual Position",
                }
            )
        )

    st.caption(
        "Note: For unseen future races, the same model can be used to forecast podium chances based on up-to-date feature values."
    )


if __name__ == "__main__":
    main()
