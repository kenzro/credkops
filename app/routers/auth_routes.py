"""Router autentikasi: login, registrasi akun baru, dan logout."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.auth import (
    authenticate_user,
    get_current_user,
    register_new_member,
    require_user,
    seed_member_savings_history,
)
from app.database import get_db
from app.ml_service import format_rupiah
from app.schemas import (
    LoginSchema,
    PasswordChangeSchema,
    ProfileUpdateSchema,
    RegisterSchema,
)
from app.security import (
    APP_ENV,
    attach_csrf_cookie,
    clear_session_cookie,
    generate_csrf_token,
    get_client_ip,
    hash_password,
    login_rate_limiter,
    set_session_cookie,
    verify_csrf_token,
    verify_password,
)

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters["rupiah"] = format_rupiah

router = APIRouter(tags=["auth"])


def _render_with_csrf(
    request: Request,
    template_name: str,
    context: dict,
    status_code: int = status.HTTP_200_OK,
) -> HTMLResponse:
    csrf_token, csrf_cookie, is_new = generate_csrf_token(request)
    ctx = {
        "request": request,
        "csrf_token": csrf_token,
        "is_dev": APP_ENV != "production",
        **context,
    }
    response = templates.TemplateResponse(request, template_name, ctx, status_code=status_code)
    if is_new or not request.cookies.get("credkops_csrf"):
        attach_csrf_cookie(response, csrf_cookie)
    return response


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, user=Depends(get_current_user)):
    if user is not None:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    return _render_with_csrf(request, "login.html", {"error": None, "username_val": ""})


@router.post("/login")
def login_submit(
    request: Request,
    username: str = Form(default=""),
    password: str = Form(default=""),
    csrf_token: str = Form(default=""),
    db=Depends(get_db),
):
    verify_csrf_token(request, csrf_token)
    client_ip = get_client_ip(request)

    allowed, retry_after = login_rate_limiter.check(client_ip, username)
    if not allowed:
        return _render_with_csrf(
            request,
            "login.html",
            {
                "error": f"Terlalu banyak percobaan login gagal. Coba lagi dalam {retry_after} detik.",
                "username_val": username,
            },
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        )

    try:
        creds = LoginSchema(username=username, password=password)
    except ValidationError:
        login_rate_limiter.record_failure(client_ip, username)
        return _render_with_csrf(
            request,
            "login.html",
            {"error": "Username atau password tidak valid.", "username_val": username},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    user = authenticate_user(db, creds.username, creds.password)
    if user is None:
        login_rate_limiter.record_failure(client_ip, creds.username)
        # Pesan error generik: tidak membocorkan apakah username terdaftar atau tidak
        return _render_with_csrf(
            request,
            "login.html",
            {"error": "Username atau password tidak valid.", "username_val": ""},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    login_rate_limiter.reset(client_ip, creds.username)
    response = RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookie(
        response,
        {"user_id": user["id"], "username": user["username"], "role": user["role"]},
    )
    return response


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request, user=Depends(get_current_user)):
    if user is not None:
        return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    return _render_with_csrf(request, "register.html", {"error": None, "form_data": {}})


@router.post("/register")
def register_submit(
    request: Request,
    username: str = Form(default=""),
    password: str = Form(default=""),
    confirm_password: str = Form(default=""),
    nama_lengkap: str = Form(default=""),
    usia: int = Form(default=25),
    gender: str = Form(default="male"),
    pendidikan: str = Form(default="Bachelor"),
    penghasilan_bulanan: int = Form(default=60000),
    saldo_tabungan: int = Form(default=180000),
    nilai_agunan: int = Form(default=100000),
    csrf_token: str = Form(default=""),
    db=Depends(get_db),
):
    verify_csrf_token(request, csrf_token)
    form_data = {
        "username": username,
        "nama_lengkap": nama_lengkap,
        "usia": usia,
        "gender": gender,
        "pendidikan": pendidikan,
        "penghasilan_bulanan": penghasilan_bulanan,
        "saldo_tabungan": saldo_tabungan,
        "nilai_agunan": nilai_agunan,
    }

    if password != confirm_password:
        return _render_with_csrf(
            request,
            "register.html",
            {"error": "Konfirmasi password tidak cocok.", "form_data": form_data},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        validated = RegisterSchema(
            username=username,
            password=password,
            nama_lengkap=nama_lengkap,
            usia=usia,
            gender=gender,
            pendidikan=pendidikan,
            penghasilan_bulanan=penghasilan_bulanan,
            saldo_tabungan=saldo_tabungan,
            nilai_agunan=nilai_agunan,
        )
    except ValidationError as exc:
        msg = "; ".join(err["msg"] for err in exc.errors())
        return _render_with_csrf(
            request,
            "register.html",
            {"error": f"Validasi gagal: {msg}", "form_data": form_data},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        created = register_new_member(
            db,
            username=validated.username,
            password=validated.password,
            nama_lengkap=validated.nama_lengkap,
            usia=validated.usia,
            gender=validated.gender,
            pendidikan=validated.pendidikan,
            penghasilan_bulanan=validated.penghasilan_bulanan,
            saldo_tabungan=validated.saldo_tabungan,
            nilai_agunan=validated.nilai_agunan,
        )
    except ValueError as exc:
        return _render_with_csrf(
            request,
            "register.html",
            {"error": str(exc), "form_data": form_data},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    response = RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookie(
        response,
        {
            "user_id": created["id"],
            "username": created["username"],
            "role": created["role"],
        },
    )
    return response


@router.post("/logout")
def logout_submit(request: Request, csrf_token: str = Form(default="")):
    verify_csrf_token(request, csrf_token)
    response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    clear_session_cookie(response)
    return response


@router.get("/profil", response_class=HTMLResponse)
def profil_page(request: Request, user=Depends(require_user)):
    return _render_with_csrf(
        request,
        "profil.html",
        {
            "user": user,
            "active_page": "profil",
            "success": None,
            "error": None,
        },
    )


@router.post("/profil", response_class=HTMLResponse)
def profil_update_submit(
    request: Request,
    nama_lengkap: str = Form(...),
    usia: int = Form(...),
    gender: str = Form(...),
    pendidikan: str = Form(...),
    penghasilan_bulanan: int = Form(...),
    nilai_agunan: int = Form(default=100000),
    reset_simulasi_tabungan: str | None = Form(default=None),
    csrf_token: str = Form(default=""),
    user=Depends(require_user),
    db=Depends(get_db),
):
    verify_csrf_token(request, csrf_token)
    try:
        validated = ProfileUpdateSchema(
            nama_lengkap=nama_lengkap,
            usia=usia,
            gender=gender,
            pendidikan=pendidikan,
            penghasilan_bulanan=penghasilan_bulanan,
            nilai_agunan=nilai_agunan,
        )
    except ValidationError as exc:
        msg = "; ".join(err["msg"] for err in exc.errors())
        return _render_with_csrf(
            request,
            "profil.html",
            {
                "user": user,
                "active_page": "profil",
                "success": None,
                "error": f"Validasi gagal: {msg}",
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    with db.cursor() as cur:
        cur.execute(
            """
            UPDATE anggota
            SET nama_lengkap = %s,
                usia = %s,
                gender = %s,
                pendidikan = %s,
                penghasilan_bulanan = %s,
                nilai_agunan = %s
            WHERE id = %s
            """,
            (
                validated.nama_lengkap,
                validated.usia,
                validated.gender,
                validated.pendidikan,
                validated.penghasilan_bulanan,
                validated.nilai_agunan,
                user["id"],
            ),
        )

    if reset_simulasi_tabungan == "1":
        with db.cursor() as cur:
            cur.execute(
                "DELETE FROM transaksi_tabungan WHERE anggota_id = %s",
                (user["id"],),
            )
        seed_member_savings_history(
            db=db,
            anggota_id=user["id"],
            saldo_tabungan=int(user["saldo_tabungan"]),
            penghasilan_bulanan=validated.penghasilan_bulanan,
            seed=int(user["id"]) + validated.usia + 100,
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
            (user["id"],),
        )
        updated_user = cur.fetchone()

    return _render_with_csrf(
        request,
        "profil.html",
        {
            "user": updated_user,
            "active_page": "profil",
            "success": "Pengaturan profil anggota berhasil diperbarui.",
            "error": None,
        },
    )


@router.post("/profil/password", response_class=HTMLResponse)
def profil_password_submit(
    request: Request,
    current_password: str = Form(default=""),
    new_password: str = Form(default=""),
    confirm_new_password: str = Form(default=""),
    csrf_token: str = Form(default=""),
    user=Depends(require_user),
    db=Depends(get_db),
):
    verify_csrf_token(request, csrf_token)
    if new_password != confirm_new_password:
        return _render_with_csrf(
            request,
            "profil.html",
            {
                "user": user,
                "active_page": "profil",
                "success": None,
                "error": "Konfirmasi password baru tidak cocok.",
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    try:
        pw_data = PasswordChangeSchema(
            current_password=current_password,
            new_password=new_password,
        )
    except ValidationError as exc:
        msg = "; ".join(err["msg"] for err in exc.errors())
        return _render_with_csrf(
            request,
            "profil.html",
            {
                "user": user,
                "active_page": "profil",
                "success": None,
                "error": f"Validasi gagal: {msg}",
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    with db.cursor() as cur:
        cur.execute(
            "SELECT password_hash FROM anggota WHERE id = %s LIMIT 1",
            (user["id"],),
        )
        row = cur.fetchone()

    if not row or not verify_password(pw_data.current_password, row["password_hash"]):
        return _render_with_csrf(
            request,
            "profil.html",
            {
                "user": user,
                "active_page": "profil",
                "success": None,
                "error": "Password saat ini tidak sesuai.",
            },
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    new_hash = hash_password(pw_data.new_password)
    with db.cursor() as cur:
        cur.execute(
            "UPDATE anggota SET password_hash = %s WHERE id = %s",
            (new_hash, user["id"]),
        )

    return _render_with_csrf(
        request,
        "profil.html",
        {
            "user": user,
            "active_page": "profil",
            "success": "Password akun berhasil diperbarui dengan hash Argon2.",
            "error": None,
        },
    )

