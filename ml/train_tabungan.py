"""Training model regresi prediksi saldo tabungan 3-6 bulan ke depan (data sintetis)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.preprocess import build_savings_training_table, load_raw_dataset

MODEL_OUTPUT_PATH = PROJECT_ROOT / "models" / "model_tabungan.pkl"

SAVINGS_FEATURE_COLUMNS = [
    "ratio_lag_2",
    "ratio_lag_3",
    "ratio_lag_6",
    "ratio_mean_3m",
    "ratio_mean_6m",
    "volatility_6m",
    "avg_growth_2m",
    "avg_growth_5m",
    "income_to_savings",
    "usia",
    "horizon",
]


def build_savings_features_from_history(
    balances: list[float] | np.ndarray,
    monthly_income: float,
    age: float,
    horizon: int,
) -> dict[str, float]:
    """Ekstrak fitur prediksi saldo dari riwayat saldo >= 6 bulan terakhir."""
    arr = np.asarray(balances, dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("Riwayat saldo tidak boleh kosong.")
    if len(arr) < 6:
        pad = np.full(6 - len(arr), arr[0], dtype=np.float64)
        arr = np.concatenate([pad, arr])
    window = arr[-6:]

    s_t = float(window[-1])
    s_t1 = float(window[-2])
    s_t2 = float(window[-3])
    s_t5 = float(window[0])
    mean_6m = float(np.mean(window))
    std_6m = float(np.std(window))
    mean_3m = float(np.mean(window[-3:]))

    return {
        "ratio_lag_2": s_t1 / max(s_t, 1.0),
        "ratio_lag_3": s_t2 / max(s_t, 1.0),
        "ratio_lag_6": s_t5 / max(s_t, 1.0),
        "ratio_mean_3m": mean_3m / max(s_t, 1.0),
        "ratio_mean_6m": mean_6m / max(s_t, 1.0),
        "volatility_6m": std_6m / max(mean_6m, 1.0),
        "avg_growth_2m": (s_t - s_t2) / (2.0 * max(s_t, 1.0)),
        "avg_growth_5m": (s_t - s_t5) / (5.0 * max(s_t, 1.0)),
        "income_to_savings": float(monthly_income) / max(s_t, 1.0),
        "usia": float(age),
        "horizon": float(horizon),
    }


def train_savings_model(output_path: Path = MODEL_OUTPUT_PATH) -> dict:
    """Latih model regresi prediksi pertumbuhan saldo tabungan untuk horizon 1-6 bulan."""
    raw_df = load_raw_dataset()
    savings_df = build_savings_training_table(
        raw_df,
        history_months=12,
        lookback=6,
        max_horizon=6,
        sample_members=6000,
        seed=42,
    )

    X = savings_df[SAVINGS_FEATURE_COLUMNS].copy()
    y_ratio = savings_df["target_ratio"].copy()
    y_saldo = savings_df["target_saldo"].copy()
    groups = savings_df["id_anggota"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y_ratio, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y_ratio.iloc[train_idx], y_ratio.iloc[test_idx]
    saldo_base_test = savings_df.iloc[test_idx]["saldo_sekarang"].to_numpy()
    saldo_true_test = y_saldo.iloc[test_idx].to_numpy()

    candidates = {
        "Ridge": Pipeline(
            steps=[("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_depth=6,
            random_state=42,
        ),
    }

    best_name = ""
    best_model = None
    best_metrics: dict[str, float] = {}
    all_results: dict[str, dict[str, float]] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        pred_ratio = np.clip(model.predict(X_test), 0.5, 3.0)
        pred_saldo = saldo_base_test * pred_ratio

        metrics = {
            "mae_csv_scale": round(float(mean_absolute_error(saldo_true_test, pred_saldo)), 2),
            "rmse_csv_scale": round(float(root_mean_squared_error(saldo_true_test, pred_saldo)), 2),
            "r2_score": round(float(r2_score(saldo_true_test, pred_saldo)), 4),
            "r2_ratio": round(float(r2_score(y_test, pred_ratio)), 4),
        }
        all_results[name] = metrics
        print(f"\n[{name}] Metrik Test Tabungan (Simulasi): {json.dumps(metrics)}")

        if not best_metrics or metrics["rmse_csv_scale"] < best_metrics["rmse_csv_scale"]:
            best_name = name
            best_model = model
            best_metrics = metrics

    assert best_model is not None
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": SAVINGS_FEATURE_COLUMNS,
        "metrics": best_metrics,
        "all_candidates": all_results,
        "is_synthetic_history": True,
        "note": "Dilatih menggunakan riwayat tabungan 12 bulan sintetis (simulasi mundur).",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path, compress=3)
    print(f"\nModel terbaik ({best_name}) disimpan ke: {output_path}")
    return artifact


if __name__ == "__main__":
    train_savings_model()

