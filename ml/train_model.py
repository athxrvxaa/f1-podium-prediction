import pandas as pd
from pathlib import Path
import joblib
from sklearn.metrics import roc_auc_score
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


DATA_PATH = Path("data/processed/driver_race_dataset_2015_2024.csv")
MODEL_OUT = Path("models")
MODEL_OUT.mkdir(exist_ok=True)


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    return df


def prepare_features(df: pd.DataFrame):
    """
    Select feature columns and target.
    """
    feature_cols = [
        "races_before",
        "podiums_before",
        "points_before",
        "team_points_before",
        "avg_finish_last_3",
    ]

    X = df[feature_cols].copy()

    # Handle missing values in features (e.g. first races with no history yet)
    # Here we just fill with 0; you could also use mean/median imputation.
    X = X.fillna(0)

    y = df["is_podium"]

    return X, y, feature_cols



def time_based_split(df, X, y):
    """
    Train on seasons 2015–2023
    Test on season 2024 (true future hold-out)
    """
    train_idx = df["season"] <= 2023
    test_idx = df["season"] == 2024

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    df_test = df[test_idx]

    return X_train, X_test, y_train, y_test, df_test


def train_model(X_train, y_train):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # ✅ SAVE MODEL & SCALER
    joblib.dump(model, MODEL_OUT / "f1_win_model.pkl")
    joblib.dump(scaler, MODEL_OUT / "scaler.pkl")

    print("✅ Model saved to models/f1_win_model.pkl")
    print("✅ Scaler saved to models/scaler.pkl")

    return model, scaler


def evaluate(model, scaler, X_test, y_test, df_test):
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_probs = model.predict_proba(X_test_scaled)[:, 1]

    print("\n====== MODEL PERFORMANCE (PODIUM PREDICTION) ======")

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_probs))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # ---------- Precision@1 (Top pick on podium?) ----------
    df_test = df_test.copy()
    df_test["podium_proba"] = y_probs

    hits = 0
    total = 0

    for rnd in sorted(df_test["round"].unique()):
        race_df = df_test[df_test["round"] == rnd]
        top_pick = race_df.sort_values("podium_proba", ascending=False).iloc[0]

        if top_pick["position"] <= 3:
            hits += 1
        total += 1

    precision_at_1 = hits / total

    print("\nPrecision@1 (Top Pick on Podium):", round(precision_at_1, 4))

    # ---------- Show sample race predictions ----------
    print("\n====== SAMPLE PODIUM PREDICTIONS ======")

    for rnd in sorted(df_test["round"].unique())[:3]:
        race_df = df_test[df_test["round"] == rnd].sort_values(
            "podium_proba", ascending=False
        )

        print(f"\nRound {rnd} — {race_df.iloc[0]['race_name']}")
        print(
            race_df[
                ["driver_name", "podium_proba", "position"]
            ].head(5)
        )



def main():
    print("Loading dataset...")
    df = load_data()

    print("Preparing features...")
    X, y, feature_cols = prepare_features(df)

    print("Splitting train/test by time...")
    X_train, X_test, y_train, y_test, df_test = time_based_split(df, X, y)

    print("Training model...")
    model, scaler = train_model(X_train, y_train)

    print("Evaluating model...")
    evaluate(model, scaler, X_test, y_test, df_test)


if __name__ == "__main__":
    main()
