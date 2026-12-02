"""Lapisan koneksi & query MySQL dengan parameter binding (anti SQL injection)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Generator

import pymysql
from dotenv import load_dotenv
from pymysql.cursors import DictCursor

load_dotenv()


def get_db_config() -> dict:
    """Ambil konfigurasi koneksi MySQL dari environment (.env)."""
    return {
        "host": os.getenv("DB_HOST", "127.0.0.1"),
        "port": int(os.getenv("DB_PORT", "3306")),
        "user": os.getenv("DB_USER", "root"),
        "password": os.getenv("DB_PASSWORD", ""),
        "database": os.getenv("DB_NAME", "koperasi_kredit"),
        "charset": "utf8mb4",
        "cursorclass": DictCursor,
        "autocommit": False,
    }


def create_connection() -> pymysql.connections.Connection:
    """Buat koneksi MySQL baru."""
    return pymysql.connect(**get_db_config())


@contextmanager
def db_session() -> Generator[pymysql.connections.Connection, None, None]:
    """Context manager transaksi MySQL dengan commit/rollback otomatis."""
    conn = create_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_db() -> Generator[pymysql.connections.Connection, None, None]:
    """Dependency FastAPI untuk menyediakan koneksi MySQL per-request."""
    conn = create_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

