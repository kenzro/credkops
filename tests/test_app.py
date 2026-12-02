"""Pengujian otomatis untuk ML pipeline, keamanan, autentikasi, dan isolasi data akun."""

from __future__ import annotations

import re
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.database import get_db
from app.main import app
from app.ml_service import (
    format_rupiah,
    predict_credit_eligibility,
    predict_savings_trajectory,
)
from app.schemas import KreditPengajuanSchema
from app.security import hash_password, login_rate_limiter, verify_password
from ml.preprocess import clean_credit_data, load_raw_dataset


class _FakeDictCursor:
    """Adapter cursor SQLite yang meniru antarmuka PyMySQL DictCursor untuk pengujian."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._cur = conn.cursor()
        self.lastrowid = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._cur.close()

    @staticmethod
    def _translate_sql(sql: str) -> str:
        # Konversi placeholder %s ke ? untuk SQLite
        translated = sql.replace("%s", "?")
        # Konversi ON DUPLICATE KEY UPDATE MySQL -> ON CONFLICT SQLite untuk transaksi_tabungan
        if "ON DUPLICATE KEY UPDATE" in translated:
            base, _ = translated.split("ON DUPLICATE KEY UPDATE", 1)
            if "transaksi_tabungan" in base:
                if "nominal_mutasi + VALUES(nominal_mutasi)" in sql:
                    translated = (
                        base
                        + """ON CONFLICT(anggota_id, periode_bulan) DO UPDATE SET
                        jenis_transaksi = excluded.jenis_transaksi,
                        nominal_mutasi = transaksi_tabungan.nominal_mutasi + excluded.nominal_mutasi,
                        saldo_akhir = excluded.saldo_akhir,
                        keterangan = excluded.keterangan,
                        is_simulasi = excluded.is_simulasi"""
                    )
                else:
                    translated = (
                        base
                        + """ON CONFLICT(anggota_id, periode_bulan) DO UPDATE SET
                        saldo_akhir = excluded.saldo_akhir,
                        nominal_mutasi = excluded.nominal_mutasi"""
                    )
        return translated

    @staticmethod
    def _normalize_params(params):
        if params is None:
            return ()
        return tuple(
            p.isoformat() if isinstance(p, (date, datetime)) else p for p in params
        )

    def execute(self, sql: str, params=None):
        q = self._translate_sql(sql)
        p = self._normalize_params(params)
        self._cur.execute(q, p)
        self.lastrowid = self._cur.lastrowid
        return self._cur.rowcount

    def executemany(self, sql: str, seq_params):
        q = self._translate_sql(sql)
        norm = [self._normalize_params(p) for p in seq_params]
        self._cur.executemany(q, norm)
        return self._cur.rowcount

    @staticmethod
    def _coerce_row(row: sqlite3.Row | None) -> dict | None:
        if row is None:
            return None
        d = dict(row)
        if "periode_bulan" in d and isinstance(d["periode_bulan"], str):
            d["periode_bulan"] = date.fromisoformat(d["periode_bulan"])
        if "created_at" in d and isinstance(d["created_at"], str):
            d["created_at"] = datetime.fromisoformat(d["created_at"])
        return d

    def fetchone(self) -> dict | None:
        return self._coerce_row(self._cur.fetchone())

    def fetchall(self) -> list[dict]:
        return [self._coerce_row(r) for r in self._cur.fetchall()]


class _FakeMySQLConnection:
    def __init__(self, sqlite_conn: sqlite3.Connection) -> None:
        self._conn = sqlite_conn

    def cursor(self) -> _FakeDictCursor:
        return _FakeDictCursor(self._conn)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        pass


def _create_test_sqlite_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE anggota (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            id_anggota TEXT NOT NULL UNIQUE,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'anggota',
            nama_lengkap TEXT NOT NULL,
            usia INTEGER NOT NULL,
            gender TEXT NOT NULL,
            pendidikan TEXT NOT NULL,
            penghasilan_bulanan INTEGER NOT NULL,
            skor_kredit_internal INTEGER NOT NULL DEFAULT 630,
            saldo_tabungan INTEGER NOT NULL DEFAULT 30000,
            nilai_agunan INTEGER NOT NULL DEFAULT 100000,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE transaksi_tabungan (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            anggota_id INTEGER NOT NULL,
            periode_bulan TEXT NOT NULL,
            bulan_label TEXT NOT NULL,
            jenis_transaksi TEXT NOT NULL DEFAULT 'setoran',
            nominal_mutasi INTEGER NOT NULL,
            saldo_akhir INTEGER NOT NULL,
            keterangan TEXT,
            is_simulasi INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(anggota_id, periode_bulan)
        );
        CREATE TABLE pengajuan_kredit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            anggota_id INTEGER NOT NULL,
            usia INTEGER NOT NULL,
            gender TEXT NOT NULL,
            pendidikan TEXT NOT NULL,
            penghasilan_bulanan INTEGER NOT NULL,
            jumlah_pinjaman INTEGER NOT NULL,
            tenor_bulan INTEGER NOT NULL DEFAULT 36,
            skor_kredit_internal INTEGER NOT NULL,
            saldo_tabungan INTEGER NOT NULL,
            nilai_agunan INTEGER NOT NULL,
            rasio_pinjaman_ke_tabungan REAL NOT NULL,
            rasio_cicilan_ke_penghasilan REAL NOT NULL,
            hasil_prediksi TEXT NOT NULL,
            target_prediksi INTEGER NOT NULL,
            probabilitas_layak REAL NOT NULL,
            status_pinjaman TEXT NOT NULL DEFAULT 'ditolak',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    return conn


@pytest.fixture()
def client():
    sqlite_conn = _create_test_sqlite_db()
    fake_db = _FakeMySQLConnection(sqlite_conn)

    def override_get_db():
        try:
            yield fake_db
            fake_db.commit()
        except Exception:
            fake_db.rollback()
            raise

    app.dependency_overrides[get_db] = override_get_db
    login_rate_limiter._attempts.clear()
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()
    sqlite_conn.close()


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert match, "Token CSRF tidak ditemukan pada HTML."
    return match.group(1)


def test_ml_cleaning_and_scale():
    raw_df = load_raw_dataset()
    cleaned = clean_credit_data(raw_df)
    assert len(raw_df) == 45000
    assert (cleaned["usia"] <= 80).all()
    assert (cleaned["jumlah_pinjaman"] > 0).all()
    assert "tenor_bulan" not in cleaned.columns
    assert format_rupiah(95847) == "Rp9.584.700"


def test_ml_inference_credit_and_savings():
    user_profile = {
        "usia": 28,
        "gender": "female",
        "pendidikan": "Bachelor",
        "penghasilan_bulanan": 80000,
        "skor_kredit_internal": 710,
        "saldo_tabungan": 240000,
        "nilai_agunan": 200000,
    }
    payload = KreditPengajuanSchema(
        jumlah_pinjaman=120000,
        tenor_bulan=24,
    )
    res = predict_credit_eligibility(user_profile, payload)
    assert res["hasil_prediksi"] in ("Layak", "Ditolak")
    assert 0.0 <= res["probabilitas_layak"] <= 1.0
    assert res["rasio_cicilan_ke_penghasilan"] == round((120000 / 24) / 80000, 4)

    balances = [150000 + i * 5000 for i in range(12)]
    forecast = predict_savings_trajectory(
        balances=balances, monthly_income=80000, age=28, horizon=6
    )
    assert len(forecast) == 6
    assert all(f["saldo_csv"] >= 1000 for f in forecast)


def test_password_hashing_argon2():
    pw_hash = hash_password("RahasiaKoperasi2026!")
    assert pw_hash.startswith("$argon2")
    assert "RahasiaKoperasi2026!" not in pw_hash
    assert verify_password("RahasiaKoperasi2026!", pw_hash)
    assert not verify_password("salah", pw_hash)


def test_csrf_protection_rejects_missing_token(client: TestClient):
    res = client.post(
        "/login",
        data={"username": "budi", "password": "password123"},
        follow_redirects=False,
    )
    assert res.status_code == 403


def test_auth_isolation_and_rate_limit(client: TestClient):
    # 1. Registrasi User A
    reg_page_a = client.get("/register")
    assert reg_page_a.status_code == 200
    csrf_a = _extract_csrf(reg_page_a.text)

    reg_res_a = client.post(
        "/register",
        data={
            "csrf_token": csrf_a,
            "username": "anggota_satu",
            "password": "PasswordKuat123",
            "confirm_password": "PasswordKuat123",
            "nama_lengkap": "Anggota Satu",
            "usia": 27,
            "gender": "male",
            "pendidikan": "Bachelor",
            "penghasilan_bulanan": 90000,
            "saldo_tabungan": 300000,
        },
        follow_redirects=False,
    )
    assert reg_res_a.status_code == 303
    assert "credkops_session" in reg_res_a.cookies
    set_cookie_hdr = reg_res_a.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie_hdr
    assert "samesite=lax" in set_cookie_hdr

    # 2. User A mengajukan kredit
    pengajuan_page = client.get("/pengajuan")
    assert pengajuan_page.status_code == 200
    csrf_peng = _extract_csrf(pengajuan_page.text)

    submit_res = client.post(
        "/pengajuan",
        data={
            "csrf_token": csrf_peng,
            "jumlah_pinjaman": 150000,
            "tenor_bulan": 48,
        },
    )
    assert submit_res.status_code == 200
    assert "Rp15.000.000" in submit_res.text

    # 3. User A cek dashboard tabungan & API prediksi 4 bulan
    dash_a = client.get("/dashboard?horizon=4")
    assert dash_a.status_code == 200
    assert "Rp30.000.000" in dash_a.text

    api_tab = client.get("/api/tabungan/prediksi?horizon=5")
    assert api_tab.status_code == 200
    assert len(api_tab.json()["forecast"]) == 5

    # 4. Logout User A & Registrasi User B
    csrf_logout = _extract_csrf(dash_a.text)
    client.post("/logout", data={"csrf_token": csrf_logout}, follow_redirects=False)

    reg_page_b = client.get("/register")
    csrf_b = _extract_csrf(reg_page_b.text)
    reg_res_b = client.post(
        "/register",
        data={
            "csrf_token": csrf_b,
            "username": "anggota_dua",
            "password": "PasswordKuat456",
            "confirm_password": "PasswordKuat456",
            "nama_lengkap": "Anggota Dua",
            "usia": 32,
            "gender": "female",
            "pendidikan": "Master",
            "penghasilan_bulanan": 50000,
            "saldo_tabungan": 100000,
        },
        follow_redirects=False,
    )
    assert reg_res_b.status_code == 303

    # Pastikan User B tidak melihat pengajuan kredit User A
    riwayat_b = client.get("/api/kredit/riwayat")
    assert riwayat_b.status_code == 200
    assert riwayat_b.json()["items"] == []

    # 5. Logout & Uji Rate Limit + Pesan Error Generik pada Login
    dash_b = client.get("/dashboard")
    client.post("/logout", data={"csrf_token": _extract_csrf(dash_b.text)})

    login_page = client.get("/login")
    csrf_login = _extract_csrf(login_page.text)

    # Username valid tapi password salah vs username tidak ada -> pesan error harus identik
    bad_existing = client.post(
        "/login",
        data={
            "csrf_token": csrf_login,
            "username": "anggota_satu",
            "password": "salah",
        },
    )
    bad_unknown = client.post(
        "/login",
        data={
            "csrf_token": csrf_login,
            "username": "tidak_ada_user",
            "password": "salah",
        },
    )
    assert bad_existing.status_code == 401
    assert bad_unknown.status_code == 401
    assert "Username atau password tidak valid." in bad_existing.text
    assert "Username atau password tidak valid." in bad_unknown.text

    # 3 percobaan gagal lagi (total 5 gagal dari IP yang sama) -> percobaan ke-6 kena 429
    for _ in range(3):
        client.post(
            "/login",
            data={
                "csrf_token": csrf_login,
                "username": "anggota_satu",
                "password": "salah",
            },
        )
    blocked = client.post(
        "/login",
        data={
            "csrf_token": csrf_login,
            "username": "anggota_satu",
            "password": "PasswordKuat123",
        },
    )
    assert blocked.status_code == 429

