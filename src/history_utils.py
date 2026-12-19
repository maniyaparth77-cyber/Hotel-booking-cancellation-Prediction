"""Persistent CSV storage for booking cancellation prediction history."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_utils import HISTORY_PATH

HISTORY_COLUMNS = [
    "timestamp",
    "hotel",
    "arrival_date_month",
    "lead_time",
    "total_nights",
    "total_guests",
    "adr",
    "deposit_type",
    "market_segment",
    "customer_type",
    "previous_cancellations",
    "total_of_special_requests",
    "required_car_parking_spaces",
    "prediction",
    "cancellation_probability_pct",
    "risk_level",
]


def load_history(path: Path = HISTORY_PATH) -> pd.DataFrame:
    """Load prediction history from CSV, returning an empty typed frame if absent."""
    if not path.exists():
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        df = pd.read_csv(path)
        for col in HISTORY_COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df[HISTORY_COLUMNS]
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def append_prediction(record: dict[str, Any], path: Path = HISTORY_PATH) -> pd.DataFrame:
    """Append a single prediction record and persist to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **{col: record.get(col) for col in HISTORY_COLUMNS if col != "timestamp"},
    }
    df_existing = load_history(path)
    df_new = pd.concat([pd.DataFrame([row]), df_existing], ignore_index=True)
    df_new.to_csv(path, index=False)
    return df_new


def clear_history(path: Path = HISTORY_PATH) -> None:
    """Remove all saved prediction records."""
    if path.exists():
        path.unlink()
