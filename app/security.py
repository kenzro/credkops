"""Modul keamanan: hashing password Argon2, session cookie bertanda tangan, CSRF, dan rate limiting."""

from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from dotenv import load_dotenv
from fastapi import HTTPException, Request, Response, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

load_dotenv()

APP_ENV = os.getenv("APP_ENV", "development").lower()
_RAW_SECRET = os.getenv("SECRET_KEY", "")
if not _RAW_SECRET or _RAW_SECRET.startswith("ganti-dengan-secret-key"):
    if APP_ENV == "production":
        raise RuntimeError(
            "SECRET_KEY wajib diatur pada file .env untuk lingkungan produksi."
        )
    # Di mode development, gunakan secret sementara jika .env belum disalin
    _RAW_SECRET = "dev-fallback-secret-credkops-ubah-di-env-segera"

SECRET_KEY = _RAW_SECRET
SESSION_COOKIE_NAME = "credkops_session"
CSRF_COOKIE_NAME = "credkops_csrf"
SESSION_MAX_AGE = 60 * 60 * 8  # 8 jam
CSRF_MAX_AGE = 60 * 60 * 8
SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"

LOGIN_MAX_ATTEMPTS = int(os.getenv("LOGIN_MAX_ATTEMPTS", "5"))
LOGIN_WINDOW_SECONDS = int(os.getenv("LOGIN_WINDOW_SECONDS", "300"))

_password_hasher = PasswordHasher()
_session_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="credkops-session-v1")
_csrf_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="credkops-csrf-v1")


def hash_password(plain_password: str) -> str:
    """Hash password menggunakan Argon2id."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verifikasi password terhadap hash Argon2 secara aman."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def create_session_token(payload: dict[str, Any]) -> str:
    """Buat token sesi bertanda tangan."""
    return _session_serializer.dumps(payload)


def decode_session_token(token: str) -> dict[str, Any] | None:
    """Validasi dan dekode token sesi. Mengembalikan None jika tidak valid/kedaluwarsa."""
    try:
        data = _session_serializer.loads(token, max_age=SESSION_MAX_AGE)
        return data if isinstance(data, dict) else None
    except (BadSignature, SignatureExpired):
        return None


def set_session_cookie(response: Response, payload: dict[str, Any]) -> None:
    """Pasang cookie sesi HttpOnly + SameSite."""
    token = create_session_token(payload)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=SESSION_COOKIE_SECURE,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    """Hapus cookie sesi saat logout."""
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")


def get_or_create_csrf_binding(request: Request) -> tuple[str, bool]:
    """Ambil ID pengikat CSRF dari cookie, atau buat baru jika belum ada."""
    raw = request.cookies.get(CSRF_COOKIE_NAME)
    if raw:
        try:
            data = _csrf_serializer.loads(raw, max_age=CSRF_MAX_AGE)
            if isinstance(data, dict) and isinstance(data.get("cid"), str):
                return data["cid"], False
        except (BadSignature, SignatureExpired):
            pass
    return secrets.token_urlsafe(24), True


def generate_csrf_token(request: Request) -> tuple[str, str, bool]:
    """Hasilkan token CSRF bertanda tangan yang terikat pada cookie browser."""
    cid, is_new = get_or_create_csrf_binding(request)
    token = _csrf_serializer.dumps({"cid": cid, "nonce": secrets.token_hex(8)})
    cookie_value = _csrf_serializer.dumps({"cid": cid})
    return token, cookie_value, is_new


def attach_csrf_cookie(response: Response, cookie_value: str) -> None:
    """Simpan cookie pengikat CSRF dengan HttpOnly & SameSite."""
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=cookie_value,
        max_age=CSRF_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=SESSION_COOKIE_SECURE,
        path="/",
    )


def verify_csrf_token(request: Request, submitted_token: str | None) -> None:
    """Validasi token CSRF dari form atau header X-CSRF-Token."""
    raw_cookie = request.cookies.get(CSRF_COOKIE_NAME)
    if not raw_cookie or not submitted_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token CSRF tidak valid atau hilang. Muat ulang halaman dan coba lagi.",
        )
    try:
        cookie_data = _csrf_serializer.loads(raw_cookie, max_age=CSRF_MAX_AGE)
        token_data = _csrf_serializer.loads(submitted_token, max_age=CSRF_MAX_AGE)
    except (BadSignature, SignatureExpired):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Token CSRF kedaluwarsa atau tidak valid.",
        )

    cid_cookie = str(cookie_data.get("cid", ""))
    cid_token = str(token_data.get("cid", ""))
    if not cid_cookie or not hmac.compare_digest(cid_cookie, cid_token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Verifikasi CSRF gagal.",
        )


class LoginRateLimiter:
    """Rate limiter sliding-window in-memory untuk mencegah brute-force login."""

    def __init__(
        self,
        max_attempts: int = LOGIN_MAX_ATTEMPTS,
        window_seconds: int = LOGIN_WINDOW_SECONDS,
    ) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._attempts: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._attempts[key]
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def check(self, client_ip: str, username: str) -> tuple[bool, int]:
        """Periksa apakah percobaan login diperbolehkan. Return (allowed, retry_after_sec)."""
        now = time.monotonic()
        keys = [f"ip:{client_ip}", f"acct:{client_ip}:{username.strip().lower()}"]
        with self._lock:
            for key in keys:
                q = self._prune(key, now)
                if len(q) >= self.max_attempts:
                    retry_after = int(max(1, self.window_seconds - (now - q[0])))
                    return False, retry_after
        return True, 0

    def record_failure(self, client_ip: str, username: str) -> None:
        """Catat kegagalan login."""
        now = time.monotonic()
        keys = [f"ip:{client_ip}", f"acct:{client_ip}:{username.strip().lower()}"]
        with self._lock:
            for key in keys:
                q = self._prune(key, now)
                q.append(now)

    def reset(self, client_ip: str, username: str) -> None:
        """Hapus catatan kegagalan untuk kombinasi IP + username saat berhasil."""
        with self._lock:
            self._attempts.pop(f"acct:{client_ip}:{username.strip().lower()}", None)
            self._attempts.pop(f"ip:{client_ip}", None)


login_rate_limiter = LoginRateLimiter()


def get_client_ip(request: Request) -> str:
    """Ambil alamat IP klien secara aman."""
    if request.client and request.client.host:
        return request.client.host
    return "unknown"

