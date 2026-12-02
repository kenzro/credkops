"""Layanan inferensi ML untuk Credit Scoring, batas pinjaman akun, dan Savings Forecasting."""

from __future__ import annotations

import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from app.auth import format_month_label
from app.schemas import KreditPengajuanSchema
from ml.preprocess import FEATURE_COLUMNS
from ml.train_tabungan import (
    SAVINGS_FEATURE_COLUMNS,
    build_savings_features_from_history,
)

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUPIAH_SCALE_FACTOR = 100
MAX_LOAN_CSV_SCALE = 350_000


def _resolve_path(env_key: str, default_rel: str) -> Path:
    raw = os.getenv(env_key, default_rel)
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


@lru_cache(maxsize=1)
def load_credit_model() -> dict[str, Any]:
    """Muat artefak model_kredit.pkl sekali ke memori."""
    path = _resolve_path("MODEL_KREDIT_PATH", "models/model_kredit.pkl")
    if not path.exists():
        raise FileNotFoundError(
            f"Model kredit tidak ditemukan di {path}. Jalankan `python ml/train_kredit.py` terlebih dahulu."
        )
    return joblib.load(path)


@lru_cache(maxsize=1)
def load_savings_model() -> dict[str, Any]:
    """Muat artefak model_tabungan.pkl sekali ke memori."""
    path = _resolve_path("MODEL_TABUNGAN_PATH", "models/model_tabungan.pkl")
    if not path.exists():
        raise FileNotFoundError(
            f"Model tabungan tidak ditemukan di {path}. Jalankan `python ml/train_tabungan.py` terlebih dahulu."
        )
    return joblib.load(path)


def format_rupiah(csv_value: float | int) -> str:
    """Konversi nilai skala CSV ke tampilan Rupiah (dikalikan 100 sesuai aturan teknis)."""
    amount_rp = int(round(float(csv_value) * RUPIAH_SCALE_FACTOR))
    formatted = f"{amount_rp:,}".replace(",", ".")
    return f"Rp{formatted}"


def add_months(ref_date: date, months_ahead: int) -> date:
    """Hitung tanggal awal bulan `months_ahead` bulan setelah `ref_date`."""
    total_months = ref_date.year * 12 + (ref_date.month - 1) + months_ahead
    year = total_months // 12
    month = (total_months % 12) + 1
    return date(year, month, 1)


def calculate_member_credit_limit(
    user_profile: dict[str, Any],
    kredit_belum_lunas_csv: int = 0,
) -> dict[str, Any]:
    """Hitung batas peminjaman sesuai profil akun (tabungan, penghasilan, skor, & kredit aktif).

    Mengacu pada batasan rasio dataset:
    - Maksimal rasio pinjaman terhadap tabungan = 3.0x
    - Maksimal rasio cicilan terhadap penghasilan = 0.25 (basis acuan 36 bulan -> 9x penghasilan)
    - Disesuaikan dengan faktor skor kredit internal & dikurangi kredit yang belum lunas.
    """
    saldo = int(user_profile.get("saldo_tabungan", 0))
    penghasilan = int(user_profile.get("penghasilan_bulanan", 0))
    skor = int(user_profile.get("skor_kredit_internal", 600))

    kapasitas_tabungan = saldo * 3
    kapasitas_penghasilan = penghasilan * 9  # 25% * 36 bulan
    kapasitas_dasar = min(kapasitas_tabungan, kapasitas_penghasilan)

    if skor >= 680:
        faktor_skor = 1.0
    elif skor >= 600:
        faktor_skor = 0.85
    else:
        faktor_skor = 0.65

    plafon_maks_csv = min(
        MAX_LOAN_CSV_SCALE,
        int(round(kapasitas_dasar * faktor_skor)),
    )
    plafon_maks_csv = max(0, plafon_maks_csv)
    unpaid = max(0, int(kredit_belum_lunas_csv))
    sisa_limit_csv = max(0, plafon_maks_csv - unpaid)

    return {
        "plafon_maks_csv": plafon_maks_csv,
        "plafon_maks_rp": format_rupiah(plafon_maks_csv),
        "kredit_belum_lunas_csv": unpaid,
        "kredit_belum_lunas_rp": format_rupiah(unpaid),
        "sisa_limit_csv": sisa_limit_csv,
        "sisa_limit_rp": format_rupiah(sisa_limit_csv),
        "faktor_skor_persen": int(round(faktor_skor * 100)),
    }


def predict_credit_eligibility(
    user_profile: dict[str, Any],
    payload: KreditPengajuanSchema,
    *,
    kredit_belum_lunas_csv: int = 0,
    cicilan_aktif_bulanan_csv: float = 0.0,
) -> dict[str, Any]:
    """Jalankan inferensi Credit Scoring memakai profil akun dari DB + jumlah/tenor pengajuan.

    Catatan teknis:
    - Profil (`usia`, `gender`, `pendidikan`, `penghasilan_bulanan`, `skor_kredit_internal`,
      `saldo_tabungan`, `nilai_agunan`) diambil dari DB agar tidak dapat dimanipulasi.
    - Kredit sebelumnya yang belum lunas ikut diperhitungkan dalam rasio pinjaman & cicilan.
    - `tenor_bulan` digunakan untuk menghitung `rasio_cicilan_ke_penghasilan`, lalu dibuang
      dari fitur model sesuai aturan teknis.
    """
    artifact = load_credit_model()
    pipeline = artifact["pipeline"]

    saldo_tabungan = int(user_profile["saldo_tabungan"])
    penghasilan_bulanan = int(user_profile["penghasilan_bulanan"])
    nilai_agunan = int(user_profile.get("nilai_agunan", 100000))

    total_eksposur_pinjaman = payload.jumlah_pinjaman + max(0, int(kredit_belum_lunas_csv))
    rasio_pinjaman_ke_tabungan = round(
        total_eksposur_pinjaman / max(saldo_tabungan, 1), 4
    )

    cicilan_baru_per_bulan = payload.jumlah_pinjaman / max(payload.tenor_bulan, 1)
    total_cicilan_bulanan = cicilan_baru_per_bulan + max(0.0, float(cicilan_aktif_bulanan_csv))
    rasio_cicilan_ke_penghasilan = round(
        total_cicilan_bulanan / max(penghasilan_bulanan, 1), 4
    )

    row = {
        "usia": int(user_profile["usia"]),
        "penghasilan_bulanan": penghasilan_bulanan,
        "jumlah_pinjaman": payload.jumlah_pinjaman,
        "skor_kredit_internal": int(user_profile["skor_kredit_internal"]),
        "saldo_tabungan": saldo_tabungan,
        "nilai_agunan": nilai_agunan,
        "rasio_pinjaman_ke_tabungan": rasio_pinjaman_ke_tabungan,
        "rasio_cicilan_ke_penghasilan": rasio_cicilan_ke_penghasilan,
        "gender": str(user_profile["gender"]),
        "pendidikan": str(user_profile["pendidikan"]),
    }
    X_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

    prob_layak = float(pipeline.predict_proba(X_df)[0][1])
    target_pred = int(pipeline.predict(X_df)[0])
    hasil_teks = "Layak" if target_pred == 1 else "Ditolak"

    return {
        "hasil_prediksi": hasil_teks,
        "target_prediksi": target_pred,
        "probabilitas_layak": round(prob_layak, 4),
        "probabilitas_persen": round(prob_layak * 100, 2),
        "rasio_pinjaman_ke_tabungan": rasio_pinjaman_ke_tabungan,
        "rasio_cicilan_ke_penghasilan": rasio_cicilan_ke_penghasilan,
        "cicilan_bulanan_csv": round(cicilan_baru_per_bulan, 2),
        "cicilan_bulanan_rp": format_rupiah(cicilan_baru_per_bulan),
        "model_name": artifact.get("model_name", "Unknown"),
        "model_metrics": artifact.get("metrics", {}),
    }


def predict_savings_trajectory(
    balances: list[float],
    monthly_income: float,
    age: int,
    horizon: int = 6,
    last_period: date | None = None,
) -> list[dict[str, Any]]:
    """Prediksi saldo tabungan 3-6 bulan ke depan dari riwayat saldo anggota."""
    artifact = load_savings_model()
    model = artifact["model"]

    horizon = max(3, min(6, int(horizon)))
    base_date = (last_period or date.today()).replace(day=1)
    current_balance = float(balances[-1]) if balances else 30000.0

    feature_rows = [
        build_savings_features_from_history(
            balances=balances,
            monthly_income=monthly_income,
            age=age,
            horizon=h,
        )
        for h in range(1, horizon + 1)
    ]
    X_df = pd.DataFrame(feature_rows, columns=SAVINGS_FEATURE_COLUMNS)
    pred_ratios = np.clip(model.predict(X_df), 0.5, 3.0)

    forecasts: list[dict[str, Any]] = []
    for idx, ratio in enumerate(pred_ratios, start=1):
        target_date = add_months(base_date, idx)
        pred_csv = int(max(1000, round(current_balance * float(ratio))))
        forecasts.append(
            {
                "bulan_ke": idx,
                "periode": target_date.isoformat(),
                "bulan_label": format_month_label(target_date),
                "saldo_csv": pred_csv,
                "saldo_rupiah_angka": pred_csv * RUPIAH_SCALE_FACTOR,
                "saldo_rupiah": format_rupiah(pred_csv),
            }
        )
    return forecasts
