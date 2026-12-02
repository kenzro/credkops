"""Training model klasifikasi Credit Scoring (Layak / Ditolak)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocess import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    clean_credit_data,
    load_raw_dataset,
    prepare_credit_features_target,
)

MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "model_kredit.pkl"


def build_preprocessor() -> ColumnTransformer:
    """Bangun ColumnTransformer untuk fitur numerik dan kategorikal."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def evaluate_classifier(pipeline: Pipeline, X_test, y_test) -> dict[str, float]:
    """Evaluasi model dengan metrik ketidakseimbangan kelas (F1, Precision, Recall, ROC-AUC)."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    return {
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    }


def train_credit_model(output_path: Path = MODEL_OUTPUT_PATH) -> dict:
    """Latih dan pilih model klasifikasi kredit terbaik dengan class_weight='balanced'."""
    raw_df = load_raw_dataset()
    cleaned_df = clean_credit_data(raw_df)
    X, y = prepare_credit_features_target(cleaned_df)

    print(
        f"Data mentah: {len(raw_df):,} baris -> Setelah pembersihan (usia<=80 & pinjaman>0): {len(cleaned_df):,} baris"
    )
    print(f"Distribusi target: {y.value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.06,
            max_depth=8,
            class_weight="balanced",
            random_state=42,
        ),
    }

    best_name = ""
    best_pipeline = None
    best_metrics: dict[str, float] = {}
    all_results: dict[str, dict[str, float]] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        metrics = evaluate_classifier(pipe, X_test, y_test)
        all_results[name] = metrics
        print(f"\n[{name}] Metrik Test: {json.dumps(metrics)}")

        if not best_metrics or (
            metrics["f1_score"],
            metrics["roc_auc"],
        ) > (
            best_metrics["f1_score"],
            best_metrics["roc_auc"],
        ):
            best_name = name
            best_pipeline = pipe
            best_metrics = metrics

    assert best_pipeline is not None
    y_pred_best = best_pipeline.predict(X_test)
    print(f"\nModel terbaik: {best_name}")
    print(
        classification_report(
            y_test, y_pred_best, target_names=["Ditolak (0)", "Layak (1)"]
        )
    )

    artifact = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": best_metrics,
        "all_candidates": all_results,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path, compress=3)
    print(f"Model kredit disimpan ke: {output_path}")
    return artifact


if __name__ == "__main__":
    train_credit_model()

