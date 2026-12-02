"""Titik masuk utama aplikasi FastAPI Koperasi Simpan Pinjam (CredKops)."""

from __future__ import annotations

import html
import os
import threading
from pathlib import Path

import pymysql
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.auth import AuthenticationRequired, get_current_user
from app.routers import auth_routes, kredit_routes, tabungan_routes
from sql.seed_demo import apply_schema_and_seed

_db_init_lock = threading.Lock()

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title=os.getenv("APP_NAME", "Koperasi Simpan Pinjam - CredKops"),
    description="Aplikasi Web Pengajuan Kredit & Prediksi Tabungan Koperasi berbasis ML",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

app.include_router(auth_routes.router)
app.include_router(kredit_routes.router)
app.include_router(tabungan_routes.router)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """Tambahkan header keamanan dasar pada setiap respons HTTP."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.exception_handler(AuthenticationRequired)
async def auth_required_handler(request: Request, _exc: AuthenticationRequired):
    """Arahkan ke halaman login untuk browser, atau kembalikan 401 JSON untuk API."""
    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={"detail": "Autentikasi diperlukan."},
        )
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


@app.exception_handler(pymysql.MySQLError)
async def mysql_error_handler(request: Request, exc: pymysql.MySQLError):
    """Inisialisasi otomatis jika database belum dibuat (1049), atau tampilkan panduan perbaikan."""
    err_code = exc.args[0] if exc.args else None
    if err_code == 1049:
        try:
            with _db_init_lock:
                apply_schema_and_seed()
            if not request.url.path.startswith("/api/"):
                return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
        except Exception as init_exc:
            exc = init_exc  # tampilkan detail error inisialisasi di halaman panduan

    if request.url.path.startswith("/api/"):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "detail": "Koneksi database MySQL gagal. Pastikan MySQL aktif, .env sesuai, dan schema.sql sudah dijalankan."
            },
        )
    safe_err = html.escape(str(exc))
    body = f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="UTF-8"><title>Database Belum Siap - CredKops</title>
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css" rel="stylesheet">
</head><body class="bg-light py-5"><div class="container" style="max-width:720px;">
<div class="card border-danger shadow-sm"><div class="card-header bg-danger text-white fw-bold">
Koneksi Database MySQL Belum Siap</div><div class="card-body">
<p class="mb-2">Aplikasi gagal terhubung ke database MySQL dengan detail:</p>
<pre class="bg-light border rounded p-2 text-danger small">{safe_err}</pre>
<h6 class="fw-bold mt-3">Langkah Perbaikan:</h6>
<ol class="small mb-0">
<li>Pastikan layanan <strong>MySQL Server / Laragon / XAMPP</strong> sedang berjalan (port <code>3306</code>).</li>
<li>Periksa file <code>.env</code> (<code>DB_HOST</code>, <code>DB_PORT</code>, <code>DB_USER</code>, <code>DB_PASSWORD</code>, <code>DB_NAME</code>).</li>
<li>Jalankan inisialisasi database dan akun demo:<br>
<code>.venv\\Scripts\\python.exe sql\\seed_demo.py</code></li>
</ol></div></div></div></body></html>"""
    return HTMLResponse(content=body, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


@app.get("/")
def root_redirect(user=Depends(get_current_user)):
    """Arahkan halaman utama ke dashboard jika sudah login, atau ke login."""
    if user is not None:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


@app.get("/health")
def health_check():
    """Endpoint pemeriksaan status aplikasi."""
    return {"status": "ok", "app": "credkops"}

