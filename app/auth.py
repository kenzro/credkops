"""Manajemen autentikasi, sesi pengguna, skor kredit awal otomatis, dan inisialisasi tabungan."""

from __future__ import annotations

from datetime import date
import secrets
from typing import Any

import numpy as np
from fastapi import Depends, Request

from app.database import get_db
from app.security import (
    SESSION_COOKIE_NAME,
    decode_session_token,
    hash_password,
    verify_password,
)
from ml.preprocess import generate_member_savings_series

MONTH_NAMES_ID = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Mei",
    "Jun",
    "Jul",
    "Agu",
    "Sep",
    "Okt",
    "Nov",
    "Des",
]

EDUCATION_SCORE_BONUS = {
    "High School": 0,
    "Associate": 15,
    "Bachelor": 30,
    "Master": 45,
    "Doctorate": 55,
}


class AuthenticationRequired(Exception):
    """Exception khusus ketika endpoint membutuhkan login."""


def subtract_months(ref_date: date, months_back: int) -> date:
    """Hitung tanggal awal bulan `months_back` bulan sebelum `ref_date`."""
    total_months = ref_date.year * 12 + (ref_date.month - 1) - months_back
    year = total_months // 12
    month = (total_months % 12) + 1
    return date(year, month, 1)


def format_month_label(d: date) -> str:
    """Format tanggal menjadi label bulan Indonesia singkat, mis. 'Des 2026'."""
    return f"{MONTH_NAMES_ID[d.month - 1]} {d.year}"


def compute_initial_credit_score(
    *,
    usia: int,
    pendidikan: str,
    penghasilan_bulanan: int,
    saldo_tabungan: int,
    nilai_agunan: int,
) -> int:
    """Hitung skor kredit internal awal (390-850) secara objektif dari profil registrasi."""
    base_score = 555
    savings_ratio = saldo_tabungan / max(penghasilan_bulanan, 1)
    savings_bonus = min(85, int(round(savings_ratio * 22)))
    collateral_bonus = min(45, int(round((nilai_agunan / max(penghasilan_bulanan, 1)) * 12)))
    edu_bonus = EDUCATION_SCORE_BONUS.get(pendidikan, 15)
    age_bonus = min(25, max(0, (usia - 20) * 2))

    score = base_score + savings_bonus + collateral_bonus + edu_bonus + age_bonus
    return int(max(390, min(850, score)))


def ensure_schema_upgrades(db) -> None:
    """Pastikan kolom terbaru tersedia pada database MySQL yang sudah ada sebelumnya."""
    try:
        with db.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = DATABASE()
                  AND TABLE_NAME = 'anggota'
                  AND COLUMN_NAME = 'nilai_agunan'
                """
            )
            if int((cur.fetchone() or {}).get("cnt", 0)) == 0:
                cur.execute(
                    "ALTER TABLE anggota ADD COLUMN nilai_agunan BIGINT UNSIGNED NOT NULL DEFAULT 100000 AFTER saldo_tabungan"
                )

            cur.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM INFORMATION_SCHEMA.COLUMNS
                WHERE TABLE_SCHEMA = DATABASE()
                  AND TABLE_NAME = 'pengajuan_kredit'
                  AND COLUMN_NAME = 'status_pinjaman'
                """
            )
            if int((cur.fetchone() or {}).get("cnt", 0)) == 0:
                cur.execute(
                    "ALTER TABLE pengajuan_kredit ADD COLUMN status_pinjaman ENUM('belum_lunas', 'lunas', 'ditolak') NOT NULL DEFAULT 'ditolak' AFTER probabilitas_layak"
                )
        db.commit()
    except Exception:
        # Di lingkungan non-MySQL (mis. SQLite test in-memory) kolom sudah dibuat langsung oleh skema test
        pass


def get_current_user(request: Request, db=Depends(get_db)) -> dict[str, Any] | None:
    """Ambil profil anggota yang sedang login dari cookie sesi HttpOnly."""
    ensure_schema_upgrades(db)
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        return None
    session_data = decode_session_token(token)
    if not session_data or "user_id" not in session_data:
        return None

    user_id = session_data["user_id"]
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, id_anggota, username, role, nama_lengkap, usia, gender,
                   pendidikan, penghasilan_bulanan, skor_kredit_internal,
                   saldo_tabungan, nilai_agunan, created_at
            FROM anggota
            WHERE id = %s
            LIMIT 1
            """,
            (user_id,),
        )
        user = cur.fetchone()
    return user


def require_user(user: dict[str, Any] | None = Depends(get_current_user)) -> dict[str, Any]:
    """Pastikan request berasal dari pengguna yang sudah terautentikasi."""
    if user is None:
        raise AuthenticationRequired()
    return user


def authenticate_user(db, username: str, password: str) -> dict[str, Any] | None:
    """Verifikasi username dan password terhadap database menggunakan Argon2."""
    ensure_schema_upgrades(db)
    clean_username = username.strip().lower()
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, id_anggota, username, password_hash, role, nama_lengkap,
                   usia, gender, pendidikan, penghasilan_bulanan,
                   skor_kredit_internal, saldo_tabungan, nilai_agunan
            FROM anggota
            WHERE username = %s
            LIMIT 1
            """,
            (clean_username,),
        )
        row = cur.fetchone()

    if not row:
        # Lakukan verifikasi dummy agar waktu respons seragam (mitigasi timing side-channel)
        verify_password(
            password,
            "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHRmb3J0aW1pbmc$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        )
        return None

    if not verify_password(password, row["password_hash"]):
        return None

    row.pop("password_hash", None)
    return row


def seed_member_savings_history(
    db,
    anggota_id: int,
    saldo_tabungan: int,
    penghasilan_bulanan: int,
    seed: int = 42,
) -> None:
    """Buat 12 bulan riwayat tabungan sintetis (simulasi mundur) ke tabel transaksi_tabungan."""
    rng = np.random.default_rng(seed)
    series = generate_member_savings_series(
        current_balance=float(saldo_tabungan),
        monthly_income=float(penghasilan_bulanan),
        months=12,
        rng=rng,
    )
    today = date.today().replace(day=1)

    rows_to_insert = []
    for idx in range(12):
        months_back = 11 - idx
        periode = subtract_months(today, months_back)
        label = format_month_label(periode)
        saldo_akhir = int(round(series[idx]))
        if idx == 0:
            mutasi = saldo_akhir
            jenis = "saldo_awal"
            ket = "Saldo awal periode simulasi 12 bulan"
        else:
            prev = int(round(series[idx - 1]))
            mutasi = saldo_akhir - prev
            jenis = "setoran" if mutasi >= 0 else "penarikan"
            ket = "Mutasi bulanan sintetis (simulasi mundur)"

        rows_to_insert.append(
            (anggota_id, periode, label, jenis, mutasi, saldo_akhir, ket, 1)
        )

    with db.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO transaksi_tabungan
                (anggota_id, periode_bulan, bulan_label, jenis_transaksi,
                 nominal_mutasi, saldo_akhir, keterangan, is_simulasi)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE
                saldo_akhir = VALUES(saldo_akhir),
                nominal_mutasi = VALUES(nominal_mutasi)
            """,
            rows_to_insert,
        )


def register_new_member(
    db,
    *,
    username: str,
    password: str,
    nama_lengkap: str,
    usia: int,
    gender: str,
    pendidikan: str,
    penghasilan_bulanan: int,
    saldo_tabungan: int,
    nilai_agunan: int = 100000,
) -> dict[str, Any]:
    """Daftarkan anggota baru dengan skor kredit awal otomatis dan riwayat tabungan simulasi."""
    ensure_schema_upgrades(db)
    clean_username = username.strip().lower()
    with db.cursor() as cur:
        cur.execute(
            "SELECT id FROM anggota WHERE username = %s LIMIT 1",
            (clean_username,),
        )
        if cur.fetchone():
            raise ValueError("Username sudah digunakan. Silakan pilih username lain.")

    password_hash = hash_password(password)
    unique_code = f"ANG-{secrets.token_hex(4).upper()}"
    skor_awal = compute_initial_credit_score(
        usia=usia,
        pendidikan=pendidikan,
        penghasilan_bulanan=penghasilan_bulanan,
        saldo_tabungan=saldo_tabungan,
        nilai_agunan=nilai_agunan,
    )

    with db.cursor() as cur:
        cur.execute(
            """
            INSERT INTO anggota
                (id_anggota, username, password_hash, role, nama_lengkap,
                 usia, gender, pendidikan, penghasilan_bulanan,
                 skor_kredit_internal, saldo_tabungan, nilai_agunan)
            VALUES (%s, %s, %s, 'anggota', %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                unique_code,
                clean_username,
                password_hash,
                nama_lengkap,
                usia,
                gender,
                pendidikan,
                penghasilan_bulanan,
                skor_awal,
                saldo_tabungan,
                nilai_agunan,
            ),
        )
        new_id = cur.lastrowid

    seed_member_savings_history(
        db=db,
        anggota_id=new_id,
        saldo_tabungan=saldo_tabungan,
        penghasilan_bulanan=penghasilan_bulanan,
        seed=new_id + 100,
    )

    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, id_anggota, username, role, nama_lengkap, usia, gender,
                   pendidikan, penghasilan_bulanan, skor_kredit_internal,
                   saldo_tabungan, nilai_agunan, created_at
            FROM anggota
            WHERE id = %s
            LIMIT 1
            """,
            (new_id,),
        )
        created = cur.fetchone()
    return created
