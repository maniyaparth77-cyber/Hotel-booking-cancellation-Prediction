"""Leakage-free ML training, evaluation, ablation, and model persistence script."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Ensure project root is importable when invoked as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_utils import (
    ARTIFACTS_DIR,
    DATA_PATH,
    EXCLUDED_ID_OR_TIME_COLUMNS,
    LEAKAGE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_COL,
    get_data_quality_summary,
    load_raw_data,
    prepare_training_dataset,
)


def build_preprocessor(
    num_features: list[str],
    cat_features: list[str],
    scale_numeric: bool = False,
) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer fit strictly on training data."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=100,
                sparse_output=False,
            ),
        ),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_features),
            ("cat", Pipeline(cat_steps), cat_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def evaluate_predictions(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict:
    """Compute comprehensive binary classification metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
        "confusion_matrix": cm.tolist(),
    }


def downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 150) -> tuple[list[float], list[float]]:
    """Evenly downsample curve coordinates so JSON artifacts stay compact."""
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def train_and_save() -> dict:
    t_start = time.perf_counter()
    print(f"Loading dataset from: {DATA_PATH}")
    df_raw = load_raw_data(DATA_PATH)
    dq_summary = get_data_quality_summary(df_raw)

    print(
        f"Raw shape: {df_raw.shape[0]:,} rows x {df_raw.shape[1]} cols | "
        f"Duplicates: {dq_summary['duplicate_rows']:,} | "
        f"Cancel rate: {dq_summary['cancellation_rate']:.2f}%"
    )

    # Primary training dataset (deduplicated + anomaly-filtered, leakage-free)
    X, y, num_features, cat_features, prep_stats = prepare_training_dataset(
        df_raw, include_parking=True
    )
    print(
        f"Modeling dataset: {len(X):,} rows | "
        f"Class 0: {prep_stats['class_0_count']:,} | Class 1: {prep_stats['class_1_count']:,} "
        f"({prep_stats['cancellation_rate']:.2f}% canceled)"
    )

    # Stratified train/test split BEFORE fitting any preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Split -> Train: {len(X_train):,} | Test: {len(X_test):,}")

    candidates = {
        "Logistic Regression": Pipeline([
            ("preprocess", build_preprocessor(num_features, cat_features, scale_numeric=True)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("preprocess", build_preprocessor(num_features, cat_features, scale_numeric=False)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=18,
                    min_samples_leaf=4,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]),
        "HistGradientBoosting": Pipeline([
            ("preprocess", build_preprocessor(num_features, cat_features, scale_numeric=False)),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=250,
                    learning_rate=0.06,
                    max_leaf_nodes=63,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]),
    }

    results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}
    curves: dict[str, dict] = {}

    for name, pipe in candidates.items():
        t0 = time.perf_counter()
        print(f"\nTraining {name}...")
        pipe.fit(X_train, y_train)
        fit_secs = time.perf_counter() - t0

        y_proba = pipe.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test.to_numpy(), y_proba)
        metrics["training_seconds"] = round(fit_secs, 2)
        results[name] = metrics
        fitted_models[name] = pipe

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        fpr_ds, tpr_ds = downsample_curve(fpr, tpr)
        rec_ds, prec_ds = downsample_curve(rec, prec)
        curves[name] = {
            "fpr": fpr_ds,
            "tpr": tpr_ds,
            "recall": rec_ds,
            "precision": prec_ds,
        }

        print(
            f"  {name}: Acc={metrics['accuracy']:.4f} | Prec={metrics['precision']:.4f} | "
            f"Rec={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | Brier={metrics['brier_score']:.4f} "
            f"({fit_secs:.1f}s)"
        )

    # Select best model by held-out ROC-AUC
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_pipeline = fitted_models[best_name]
    print(f"\nBest model selected: {best_name} (ROC-AUC={results[best_name]['roc_auc']:.4f})")

    # Compute permutation importance on original input columns (interpretable!)
    print("Computing permutation feature importances (5 repeats on 6,000 test sample)...")
    sample_idx = np.random.default_rng(42).choice(
        len(X_test), size=min(6000, len(X_test)), replace=False
    )
    X_sample = X_test.iloc[sample_idx]
    y_sample = y_test.iloc[sample_idx]
    perm = permutation_importance(
        best_pipeline,
        X_sample,
        y_sample,
        scoring="roc_auc",
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    importance_list = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(perm.importances_mean[i]), 5),
                "importance_std": round(float(perm.importances_std[i]), 5),
            }
            for i, col in enumerate(X_sample.columns)
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    # Ablation check: same best algorithm WITHOUT required_car_parking_spaces
    # (important because 0 canceled bookings in this dataset requested parking)
    print("\nRunning ablation: HistGradientBoosting WITHOUT required_car_parking_spaces...")
    X_nopk, y_nopk, num_nopk, cat_nopk, _ = prepare_training_dataset(
        df_raw, include_parking=False
    )
    X_tr_np, X_te_np, y_tr_np, y_te_np = train_test_split(
        X_nopk, y_nopk, test_size=0.20, random_state=42, stratify=y_nopk
    )
    ablation_pipe = Pipeline([
        ("preprocess", build_preprocessor(num_nopk, cat_nopk, scale_numeric=False)),
        (
            "model",
            HistGradientBoostingClassifier(
                max_iter=250,
                learning_rate=0.06,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ])
    ablation_pipe.fit(X_tr_np, y_tr_np)
    ablation_metrics = evaluate_predictions(
        y_te_np.to_numpy(), ablation_pipe.predict_proba(X_te_np)[:, 1]
    )
    print(
        f"  Without parking: Acc={ablation_metrics['accuracy']:.4f} | "
        f"F1={ablation_metrics['f1_score']:.4f} | ROC-AUC={ablation_metrics['roc_auc']:.4f}"
    )

    # Capture UI metadata from TRAINING split only
    top_countries = X_train["country"].value_counts().head(20).index.tolist()
    category_options = {
        col: sorted(X_train[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES_NO_COUNTRY(cat_features)
    }
    numeric_defaults = {
        col: round(float(X_train[col].median()), 2)
        for col in num_features
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    payload = {
        "best_model_name": best_name,
        "target_column": TARGET_COL,
        "leakage_columns_dropped": LEAKAGE_COLUMNS,
        "excluded_id_or_time_columns": EXCLUDED_ID_OR_TIME_COLUMNS,
        "numeric_features": num_features,
        "categorical_features": cat_features,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "data_quality": dq_summary,
        "preprocessing_stats": prep_stats,
        "models": results,
        "curves": curves,
        "feature_importances": importance_list,
        "ablation_without_parking": {
            "model_name": "HistGradientBoosting (no parking feature)",
            **ablation_metrics,
        },
        "ui_metadata": {
            "top_countries": top_countries,
            "category_options": category_options,
            "numeric_defaults": numeric_defaults,
        },
        "total_training_seconds": round(time.perf_counter() - t_start, 2),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved model pipeline -> {MODEL_PATH}")
    print(f"Saved metrics report -> {METRICS_PATH}")
    print(f"Total pipeline runtime: {payload['total_training_seconds']:.1f}s")
    return payload


def CATEGORICAL_FEATURES_NO_COUNTRY(cat_features: list[str]) -> list[str]:
    return [c for c in cat_features if c != "country"]


if __name__ == "__main__":
    train_and_save()
