"""Preprocessing data kredit dan pembangkitan riwayat tabungan sintetis (simulasi)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "data_kredit_koperasi_clean.csv"
FALLBACK_DATASET_PATH = PROJECT_ROOT / "data_kredit_koperasi_clean.csv"

NUMERIC_FEATURES = [
    "usia",
    "penghasilan_bulanan",
    "jumlah_pinjaman",
    "skor_kredit_internal",
    "saldo_tabungan",
    "nilai_agunan",
    "rasio_pinjaman_ke_tabungan",
    "rasio_cicilan_ke_penghasilan",
]

CATEGORICAL_FEATURES = [
    "gender",
    "pendidikan",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "target_layak"


def resolve_dataset_path(dataset_path: str | Path | None = None) -> Path:
    """Cari lokasi file CSV dataset."""
    if dataset_path is not None:
        p = Path(dataset_path)
        if p.exists():
            return p
    if DEFAULT_DATASET_PATH.exists():
        return DEFAULT_DATASET_PATH
    if FALLBACK_DATASET_PATH.exists():
        return FALLBACK_DATASET_PATH
    raise FileNotFoundError(
        f"Dataset tidak ditemukan di {DEFAULT_DATASET_PATH} maupun {FALLBACK_DATASET_PATH}."
    )


def load_raw_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Muat dataset mentah dari CSV."""
    path = resolve_dataset_path(dataset_path)
    return pd.read_csv(path)


def clean_credit_data(df: pd.DataFrame) -> pd.DataFrame:
    """Terapkan aturan pembersihan dataset sesuai spesifikasi teknis:
    1. Filter usia <= 80 (menghapus outlier usia ekstrem).
    2. Filter jumlah_pinjaman > 0 (menghapus baris pinjaman bernilai 0).
    3. Buang kolom konstan `tenor_bulan` dari fitur model.
    """
    cleaned = df.copy()
    cleaned = cleaned[(cleaned["usia"] <= 80) & (cleaned["jumlah_pinjaman"] > 0)].copy()

    if "tenor_bulan" in cleaned.columns:
        cleaned = cleaned.drop(columns=["tenor_bulan"])

    cleaned = cleaned.reset_index(drop=True)
    return cleaned


def prepare_credit_features_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Pisahkan fitur X dan target y dari dataframe yang sudah dibersihkan."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def generate_member_savings_series(
    current_balance: float,
    monthly_income: float,
    months: int = 12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Buat simulasi riwayat saldo tabungan 12 bulan secara mundur (sintetis).

    Catatan: Dataset asli hanya memuat satu titik saldo per anggota. Fungsi ini
    mensimulasikan mutasi mundur dengan variasi acak berbasis penghasilan bulanan
    dan pertumbuhan saldo koperasi.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    balances = np.zeros(months, dtype=np.float64)
    balances[-1] = max(float(current_balance), 1000.0)

    # Tingkat tabungan bersih rata-rata sekitar 3%-7% dari penghasilan bulanan + bunga kecil
    base_saving_rate = float(rng.uniform(0.025, 0.065))

    for idx in range(months - 2, -1, -1):
        next_balance = balances[idx + 1]
        expected_deposit = max(monthly_income * base_saving_rate, next_balance * 0.008)
        noise = rng.normal(loc=0.0, scale=max(monthly_income * 0.025, next_balance * 0.012))
        monthly_delta = expected_deposit + noise

        # Batasi agar fluktuasi bulanan tetap realistis (-8% s.d. +18% saldo)
        monthly_delta = float(
            np.clip(monthly_delta, -0.08 * next_balance, 0.18 * next_balance)
        )
        prev_balance = max(1000.0, round(next_balance - monthly_delta))
        balances[idx] = prev_balance

    return balances


def build_savings_training_table(
    df: pd.DataFrame,
    history_months: int = 12,
    lookback: int = 6,
    max_horizon: int = 6,
    sample_members: int = 8000,
    seed: int = 42,
) -> pd.DataFrame:
    """Bangun dataset tabular lag-horizon dari riwayat tabungan sintetis anggota.

    Untuk melatih model prediksi 1..6 bulan ke depan, tiap anggota disimulasikan
    memiliki riwayat `history_months + max_horizon` bulan secara mundur, lalu
    jendela 6 bulan terakhir sebelum titik potong dipakai untuk memprediksi
    saldo pada horizon 1..6 bulan ke depan.
    """
    rng = np.random.default_rng(seed)
    cleaned = df[(df["usia"] <= 80) & (df["saldo_tabungan"] > 0)].copy()

    if len(cleaned) > sample_members:
        cleaned = cleaned.sample(n=sample_members, random_state=seed).reset_index(drop=True)
    else:
        cleaned = cleaned.reset_index(drop=True)

    total_months = history_months + max_horizon
    rows: list[dict] = []

    for row in cleaned.itertuples(index=False):
        series = generate_member_savings_series(
            current_balance=float(row.saldo_tabungan),
            monthly_income=float(row.penghasilan_bulanan),
            months=total_months,
            rng=rng,
        )
        # Ambil titik observasi t di antara lookback-1 dan total_months - max_horizon - 1
        for t in range(lookback - 1, total_months - max_horizon):
            window = series[t - lookback + 1 : t + 1]  # panjang 6: [S_{t-5}, ..., S_t]
            s_t = float(window[-1])
            s_t1 = float(window[-2])
            s_t2 = float(window[-3])
            s_t5 = float(window[0])

            mean_6m = float(np.mean(window))
            std_6m = float(np.std(window))
            mean_3m = float(np.mean(window[-3:]))
            avg_growth_5m = (s_t - s_t5) / (5.0 * max(s_t, 1.0))
            avg_growth_2m = (s_t - s_t2) / (2.0 * max(s_t, 1.0))

            for horizon in range(1, max_horizon + 1):
                target_balance = float(series[t + horizon])
                rows.append(
                    {
                        "id_anggota": row.id_anggota,
                        "saldo_sekarang": s_t,
                        "lag_1": s_t,
                        "lag_2": s_t1,
                        "lag_3": s_t2,
                        "ratio_lag_2": s_t1 / max(s_t, 1.0),
                        "ratio_lag_3": s_t2 / max(s_t, 1.0),
                        "ratio_lag_6": s_t5 / max(s_t, 1.0),
                        "ratio_mean_3m": mean_3m / max(s_t, 1.0),
                        "ratio_mean_6m": mean_6m / max(s_t, 1.0),
                        "volatility_6m": std_6m / max(mean_6m, 1.0),
                        "avg_growth_2m": avg_growth_2m,
                        "avg_growth_5m": avg_growth_5m,
                        "income_to_savings": float(row.penghasilan_bulanan) / max(s_t, 1.0),
                        "penghasilan_bulanan": float(row.penghasilan_bulanan),
                        "usia": float(row.usia),
                        "horizon": horizon,
                        "target_saldo": target_balance,
                        "target_ratio": target_balance / max(s_t, 1.0),
                    }
                )

    return pd.DataFrame(rows)

