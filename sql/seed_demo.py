"""Inisialisasi skema MySQL dan seed data akun demo beserta riwayat tabungan & kredit."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pymysql
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.auth import ensure_schema_upgrades, seed_member_savings_history
from app.ml_service import predict_credit_eligibility
from app.schemas import KreditPengajuanSchema
from app.security import hash_password
from ml.preprocess import clean_credit_data, load_raw_dataset

load_dotenv()

SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"

DEMO_ACCOUNTS = [
    ("budi", "anggota123", "Budi Santoso", "anggota"),
    ("siti", "anggota123", "Siti Rahmawati", "anggota"),
    ("admin", "admin12345", "Pengurus Koperasi", "admin"),
]


def _seed_sample_credit_for_member(conn, anggota_id: int, user_profile: dict) -> None:
    """Isi contoh riwayat kredit (1 lunas & 1 kredit aktif kecil) untuk akun demo."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) AS cnt FROM pengajuan_kredit WHERE anggota_id = %s",
            (anggota_id,),
        )
        if int((cur.fetchone() or {}).get("cnt", 0)) > 0:
            return

    sample_loans = [
        # Pinjaman lama yang sudah lunas
        (max(15000, int(user_profile["penghasilan_bulanan"]) // 2), 24, "lunas"),
        # Pinjaman aktif kecil yang belum lunas (tetap menyisakan batas pinjaman)
        (max(10000, int(user_profile["saldo_tabungan"]) // 4), 36, "belum_lunas"),
    ]
    for jumlah_pinjaman, tenor, default_active_status in sample_loans:
        payload = KreditPengajuanSchema(
            jumlah_pinjaman=min(350000, jumlah_pinjaman),
            tenor_bulan=tenor,
        )
        pred = predict_credit_eligibility(user_profile, payload)
        status_pinjaman = (
            default_active_status if pred["target_prediksi"] == 1 else "ditolak"
        )
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO pengajuan_kredit
                    (anggota_id, usia, gender, pendidikan, penghasilan_bulanan,
                     jumlah_pinjaman, tenor_bulan, skor_kredit_internal,
                     saldo_tabungan, nilai_agunan, rasio_pinjaman_ke_tabungan,
                     rasio_cicilan_ke_penghasilan, hasil_prediksi,
                     target_prediksi, probabilitas_layak, status_pinjaman)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    anggota_id,
                    int(user_profile["usia"]),
                    str(user_profile["gender"]),
                    str(user_profile["pendidikan"]),
                    int(user_profile["penghasilan_bulanan"]),
                    payload.jumlah_pinjaman,
                    payload.tenor_bulan,
                    int(user_profile["skor_kredit_internal"]),
                    int(user_profile["saldo_tabungan"]),
                    int(user_profile["nilai_agunan"]),
                    pred["rasio_pinjaman_ke_tabungan"],
                    pred["rasio_cicilan_ke_penghasilan"],
                    pred["hasil_prediksi"],
                    pred["target_prediksi"],
                    pred["probabilitas_layak"],
                    status_pinjaman,
                ),
            )


def apply_schema_and_seed(reset_demo: bool = False) -> None:
    """Buat database & tabel dari sql/schema.sql lalu isi akun demo dari dataset."""
    host = os.getenv("DB_HOST", "127.0.0.1")
    port = int(os.getenv("DB_PORT", "3306"))
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASSWORD", "")
    db_name = os.getenv("DB_NAME", "koperasi_kredit")

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")

    conn = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
        autocommit=False,
    )
    try:
        with conn.cursor() as cur:
            for stmt in schema_sql.split(";"):
                cleaned_stmt = "\n".join(
                    line for line in stmt.splitlines() if not line.strip().startswith("--")
                ).strip()
                if cleaned_stmt:
                    cur.execute(cleaned_stmt)
        conn.commit()

        conn.select_db(db_name)
        ensure_schema_upgrades(conn)

        df = clean_credit_data(load_raw_dataset()).head(5)

        for idx, (username, plain_pw, nama, role) in enumerate(DEMO_ACCOUNTS):
            row = df.iloc[idx]
            user_profile = {
                "usia": int(row["usia"]),
                "gender": str(row["gender"]),
                "pendidikan": str(row["pendidikan"]),
                "penghasilan_bulanan": int(row["penghasilan_bulanan"]),
                "skor_kredit_internal": max(650, int(row["skor_kredit_internal"])),
                "saldo_tabungan": int(row["saldo_tabungan"]),
                "nilai_agunan": int(row["nilai_agunan"]),
            }
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM anggota WHERE username = %s LIMIT 1", (username,)
                )
                existing = cur.fetchone()
                if existing and not reset_demo:
                    anggota_id = existing["id"]
                    _seed_sample_credit_for_member(conn, anggota_id, user_profile)
                    continue

                if existing and reset_demo:
                    cur.execute("DELETE FROM anggota WHERE id = %s", (existing["id"],))

                pw_hash = hash_password(plain_pw)
                cur.execute(
                    """
                    INSERT INTO anggota
                        (id_anggota, username, password_hash, role, nama_lengkap,
                         usia, gender, pendidikan, penghasilan_bulanan,
                         skor_kredit_internal, saldo_tabungan, nilai_agunan)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        str(row["id_anggota"]),
                        username,
                        pw_hash,
                        role,
                        nama,
                        user_profile["usia"],
                        user_profile["gender"],
                        user_profile["pendidikan"],
                        user_profile["penghasilan_bulanan"],
                        user_profile["skor_kredit_internal"],
                        user_profile["saldo_tabungan"],
                        user_profile["nilai_agunan"],
                    ),
                )
                anggota_id = cur.lastrowid

            seed_member_savings_history(
                db=conn,
                anggota_id=anggota_id,
                saldo_tabungan=user_profile["saldo_tabungan"],
                penghasilan_bulanan=user_profile["penghasilan_bulanan"],
                seed=idx + 100,
            )
            _seed_sample_credit_for_member(conn, anggota_id, user_profile)

        conn.commit()
        print(f"Database '{db_name}' siap dan akun demo (budi, siti, admin) berhasil di-seed.")
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed skema dan akun demo CredKops.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset ulang akun demo (budi, siti, admin) ke data awal.",
    )
    args = parser.parse_args()
    apply_schema_and_seed(reset_demo=args.reset)
