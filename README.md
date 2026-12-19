# AI-Powered Hotel Booking Cancellation Analytics & Prediction System

A complete Python, Machine Learning, Plotly, and Streamlit web application built on your actual `hotel_bookings.csv` dataset (`119,390` rows × `32` columns). The original CSV file is never modified.

## Features

1. **Home Dashboard** — Real-time KPIs, interactive sidebar filters (hotel, year, market segment, customer type), monthly volume & cancellation rate combo chart, hotel comparison, deposit/segment breakdowns, and live ML model snapshot.
2. **Visual Analytics** — Interactive Plotly charts across 4 tabs:
   - Trends & Lead Time
   - Guests, Channels & Geography (including ISO-3 choropleth map)
   - Pricing & Behavior (ADR, special requests, repeated guests, room types)
   - Data Quality & Interactive Explorer (missing values, duplicates, anomalies, downloadable filtered sample)
3. **Predict Cancellation** — Real-time inference form powered by a saved Scikit-learn `Pipeline`, returning cancellation probability percentage, Plotly gauge chart, risk level badge, and data-grounded contextual observations.
4. **Model Performance** — Side-by-side comparison of **Logistic Regression**, **Random Forest**, and **HistGradientBoostingClassifier**, ROC curves, confusion matrix, permutation feature importances, leakage-prevention audit, and `required_car_parking_spaces` ablation check.
5. **Prediction History** — Persistent CSV log (`data/prediction_history.csv`) with filtering, probability trend chart, CSV download, and clear option.

## Leakage Prevention & Data Hygiene

- **Deduplication before split:** `31,994` exact duplicate rows are removed *before* train/test splitting so identical bookings never leak across folds.
- **Excluded post-outcome leakage columns:** `reservation_status`, `reservation_status_date`, and `assigned_room_type`.
- **Excluded ID / drift columns:** `agent` and `company` (replaced with binary `has_agent` and `has_company`), and `arrival_date_year`.
- **Pipeline encapsulation:** Imputation, scaling, and `OneHotEncoder(min_frequency=100, handle_unknown="ignore")` are fit strictly on training data.
- **Ablation transparency:** Reports metrics both with and without `required_car_parking_spaces` because 0 canceled bookings in the raw dataset requested parking.

## Project Structure

```text
├── hotel_bookings.csv            # Original dataset (read-only)
├── src/
│   ├── __init__.py
│   ├── data_utils.py             # Read-only loader, cleaning, feature engineering
│   ├── train_model.py            # Leakage-free training, evaluation & artifact export
│   └── history_utils.py          # Persistent CSV prediction history
├── artifacts/                    # Created by train_model.py
│   ├── model_pipeline.joblib     # Best fitted scikit-learn Pipeline
│   └── model_metrics.json        # Real metrics, curves, importances & UI metadata
├── data/
│   └── prediction_history.csv    # Saved user predictions
├── app.py                        # Multi-page Streamlit + Plotly web app
├── requirements.txt
└── README.md
```

## Quick Start

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and save the ML model (generates artifacts/)
python src/train_model.py

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

Open the local URL displayed in your terminal (usually `http://localhost:8501`).
