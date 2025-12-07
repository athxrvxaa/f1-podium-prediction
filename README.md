# 🏎️ F1 Podium Prediction System (2015–2024)

A full **end-to-end machine learning project** that predicts the probability of each Formula 1 driver finishing on the **podium (Top 3)** using multi-season historical race data.  
The system includes **web scraping, data engineering, ML modeling, proper evaluation, and a professional Streamlit frontend dashboard**.

---

## 🚀 Project Highlights

- ✅ Scraped **10 seasons of Formula 1 race data (2015–2024)** directly from *formula1.com*
- ✅ Built a **driver–race level machine learning dataset**
- ✅ Engineered **history-based performance features**
- ✅ Trained a **Podium Prediction Model**
- ✅ Evaluated using:
  - **ROC-AUC**
  - **Precision@1 (Top Pick Podium Hit Rate)**
- ✅ Deployed a **professional Streamlit dashboard**
- ✅ Interactive UI with:
  - Season & race selector
  - Driver podium probabilities
  - Model vs actual race results

---

## 🧠 Problem Statement

Predicting Formula 1 race outcomes is challenging due to:

- Complex driver–team interactions  
- High variance across tracks  
- Strategy, weather, and reliability factors  

This project focuses on a **realistic and stable ML task**:

> 🎯 **Predict whether a driver will finish on the podium (Top 3)** using only *past performance data*.

---

## 🏗️ System Architecture


---

## 📊 Dataset Overview

Each row represents:

> **One driver in one race**

### Key Columns:

- `season`
- `round`
- `race_name`
- `driver_name`
- `team`
- `position`
- `is_podium` (Target)
- `races_before`
- `podiums_before`
- `points_before`
- `team_points_before`
- `avg_finish_last_3`

✅ All features are generated using **past-only data (no leakage)**.

---

## 🧮 Machine Learning Model

- **Model Type:** Logistic Regression  
- **Target:** `is_podium` (1 if driver finishes Top 3)  
- **Train Set:** 2015–2023  
- **Test Set:** 2024 (true future hold-out)  

### 📈 Model Performance on 2024

- **Accuracy:** ~0.84  
- **ROC-AUC:** ~0.86  
- **Precision@1:** ~0.50  

> This means the model’s **top predicted driver finished on the podium in ~50% of the 2024 races**, which is strong for a highly competitive sport like F1.

---

## 🖥️ Streamlit Dashboard Features

- 🎛️ **Season & race selector**
- 🏆 **Model Top Pick with probability**
- ✅ **Actual race result comparison**
- 📋 **Full driver table with podium probabilities**
- 🔍 **Model vs Actual Top 3 comparison**

---

## 🧑‍💻 Tech Stack

- **Python**
- **Pandas & NumPy**
- **BeautifulSoup & Requests (Web Scraping)**
- **Scikit-learn (Machine Learning)**
- **Streamlit (Frontend Dashboard)**
- **Joblib (Model Serialization)**

---

## ▶️ How to Run This Project Locally

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/f1-podium-prediction.git
cd f1-podium-prediction

pip install -r requirements.txt

python -m f1scraper.races
python -m f1scraper.dataset

python -m ml.train_model
streamlit run app/streamlit_app.py


FORMULA 1/
├── app/                 # Streamlit frontend
├── data/
│   ├── raw/             # Scraped raw CSVs
│   └── processed/       # ML-ready datasets
├── f1scraper/           # Scrapers & dataset builder
├── ml/                  # Model training code
├── models/              # Saved ML model & scaler
├── notebooks/           # (Optional) EDA
├── requirements.txt
└── README.md
