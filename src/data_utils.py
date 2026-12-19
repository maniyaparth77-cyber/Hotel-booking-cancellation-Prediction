"""Read-only data loading, cleaning, and feature engineering utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "hotel_bookings.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
HISTORY_PATH = PROJECT_ROOT / "data" / "prediction_history.csv"

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Columns strictly excluded from ML training to prevent leakage or drift.
LEAKAGE_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
]
EXCLUDED_ID_OR_TIME_COLUMNS = [
    "agent",
    "company",
    "arrival_date_year",
]

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "total_guests",
    "total_nights",
    "has_agent",
    "has_company",
    "is_family",
    "adr_per_person",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

TARGET_COL = "is_canceled"


def load_raw_data(csv_path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load the original hotel_bookings.csv in read-only mode."""
    df = pd.read_csv(
        csv_path,
        keep_default_na=True,
        na_values=["NULL", "NA", ""],
    )
    return df


def get_data_quality_summary(df: pd.DataFrame) -> dict:
    """Compute exact data quality metrics directly from the raw dataframe."""
    missing = df.isna().sum()
    missing_dict = {col: int(cnt) for col, cnt in missing.items() if cnt > 0}
    total_guests = (
        df["adults"].fillna(0)
        + df["children"].fillna(0)
        + df["babies"].fillna(0)
    )
    total_nights = (
        df["stays_in_weekend_nights"].fillna(0)
        + df["stays_in_week_nights"].fillna(0)
    )
    return {
        "total_rows": int(len(df)),
        "total_columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "unique_rows": int(len(df.drop_duplicates())),
        "missing_values": missing_dict,
        "negative_adr_rows": int((df["adr"] < 0).sum()),
        "extreme_adr_rows": int((df["adr"] > 1000).sum()),
        "zero_adr_rows": int((df["adr"] == 0).sum()),
        "zero_guest_rows": int((total_guests == 0).sum()),
        "zero_night_rows": int((total_nights == 0).sum()),
        "canceled_count": int((df[TARGET_COL] == 1).sum()),
        "not_canceled_count": int((df[TARGET_COL] == 0).sum()),
        "cancellation_rate": float(df[TARGET_COL].mean() * 100.0),
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create consistent pre-arrival features for both training and inference."""
    out = df.copy()

    # Fill minimal missing values safely
    if "children" in out.columns:
        out["children"] = pd.to_numeric(out["children"], errors="coerce").fillna(0)
    else:
        out["children"] = 0

    for col in ("adults", "babies", "stays_in_weekend_nights", "stays_in_week_nights"):
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    out["adr"] = pd.to_numeric(out["adr"], errors="coerce").fillna(0.0)

    if "country" in out.columns:
        out["country"] = out["country"].fillna("Unknown").astype(str).str.strip()
    else:
        out["country"] = "Unknown"

    if "has_agent" not in out.columns:
        if "agent" in out.columns:
            out["has_agent"] = out["agent"].notna().astype(int)
        else:
            out["has_agent"] = 0

    if "has_company" not in out.columns:
        if "company" in out.columns:
            out["has_company"] = out["company"].notna().astype(int)
        else:
            out["has_company"] = 0

    out["total_guests"] = out["adults"] + out["children"] + out["babies"]
    out["total_nights"] = out["stays_in_weekend_nights"] + out["stays_in_week_nights"]
    out["is_family"] = ((out["children"] + out["babies"]) > 0).astype(int)
    out["adr_per_person"] = out["adr"] / np.maximum(out["total_guests"], 1)

    return out


def prepare_training_dataset(
    df_raw: pd.DataFrame,
    include_parking: bool = True,
) -> Tuple[pd.DataFrame, pd.Series, list[str], list[str], dict]:
    """
    Deduplicate, remove corrupt records, and return clean X, y plus feature lists.
    Never modifies df_raw in place.
    """
    df = df_raw.drop_duplicates().copy()
    dedup_rows = len(df)

    # Remove corrupt / extreme outlier rows before training
    df["children"] = pd.to_numeric(df["children"], errors="coerce").fillna(0)
    total_guests = df["adults"].fillna(0) + df["children"] + df["babies"].fillna(0)
    valid_mask = (
        (total_guests > 0)
        & (df["adr"] >= 0)
        & (df["adr"] <= 1000)
    )
    df = df.loc[valid_mask].copy()
    cleaned_rows = len(df)

    df = engineer_features(df)

    num_features = list(NUMERIC_FEATURES)
    if not include_parking and "required_car_parking_spaces" in num_features:
        num_features.remove("required_car_parking_spaces")
    cat_features = list(CATEGORICAL_FEATURES)

    X = df[num_features + cat_features].copy()
    y = df[TARGET_COL].astype(int).copy()

    stats = {
        "raw_rows": int(len(df_raw)),
        "after_dedup_rows": int(dedup_rows),
        "duplicates_removed": int(len(df_raw) - dedup_rows),
        "after_cleaning_rows": int(cleaned_rows),
        "anomalies_removed": int(dedup_rows - cleaned_rows),
        "class_0_count": int((y == 0).sum()),
        "class_1_count": int((y == 1).sum()),
        "cancellation_rate": float(y.mean() * 100.0),
    }
    return X, y, num_features, cat_features, stats


def prepare_analytics_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Add helper columns used by Plotly analytics charts without altering raw values."""
    df = df_raw.copy()
    df["children"] = pd.to_numeric(df["children"], errors="coerce").fillna(0)
    df["country"] = df["country"].fillna("Unknown").astype(str)
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["estimated_revenue"] = np.where(
        (df[TARGET_COL] == 0) & (df["adr"] > 0),
        df["adr"] * df["total_nights"],
        0.0,
    )
    df["cancellation_label"] = df[TARGET_COL].map({0: "Not Canceled", 1: "Canceled"})
    df["arrival_date_month"] = pd.Categorical(
        df["arrival_date_month"], categories=MONTH_ORDER, ordered=True
    )
    return df
