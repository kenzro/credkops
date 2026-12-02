"""Router pengajuan kredit: profil & batas pinjaman otomatis dari data akun + riwayat belum lunas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Form, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.auth import require_user
from app.database import get_db
from app.ml_service import (
    calculate_member_credit_limit,
    format_rupiah,
    predict_credit_eligibility,
)
from app.schemas import KreditPengajuanSchema
from app.security import attach_csrf_cookie, generate_csrf_token, verify_csrf_token

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters["rupiah"] = format_rupiah

router = APIRouter(tags=["kredit"])


def _fetch_user_credit_history(db, anggota_id: int, limit: int = 20) -> list[dict[str, Any]]:
    """Ambil riwayat pengajuan kredit hanya milik akun yang sedang login."""
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, usia, gender, pendidikan, penghasilan_bulanan,
                   jumlah_pinjaman, tenor_bulan, skor_kredit_internal,
                   saldo_tabungan, nilai_agunan, rasio_pinjaman_ke_tabungan,
                   rasio_cicilan_ke_penghasilan, hasil_prediksi,
                   target_prediksi, probabilitas_layak, status_pinjaman, created_at
            FROM pengajuan_kredit
            WHERE anggota_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT %s
            """,
            (anggota_id, limit),
        )
        return list(cur.fetchall())


def _fetch_active_unpaid_summary(db, anggota_id: int) -> dict[str, Any]:
    """Hitung total kredit sebelumnya yang masih belum lunas milik akun ini."""
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*) AS jumlah_aktif,
                   COALESCE(SUM(jumlah_pinjaman), 0) AS total_belum_lunas,
                   COALESCE(SUM(jumlah_pinjaman / CASE WHEN tenor_bulan > 0 THEN tenor_bulan ELSE 1 END), 0) AS cicilan_aktif_bulanan
            FROM pengajuan_kredit
            WHERE anggota_id = %s AND status_pinjaman = 'belum_lunas'
            """,
            (anggota_id,),
        )
        row = cur.fetchone() or {}
    return {
        "jumlah_aktif": int(row.get("jumlah_aktif", 0)),
        "total_belum_lunas_csv": int(row.get("total_belum_lunas", 0) or 0),
        "cicilan_aktif_bulanan_csv": float(row.get("cicilan_aktif_bulanan", 0.0) or 0.0),
    }


def _save_credit_submission(
    db,
    user: dict[str, Any],
    payload: KreditPengajuanSchema,
    result: dict[str, Any],
) -> int:
    """Simpan hasil pengajuan kredit memakai data akun terverifikasi (anti-manipulasi)."""
    status_pinjaman = "belum_lunas" if result["target_prediksi"] == 1 else "ditolak"
    with db.cursor() as cur:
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
                user["id"],
                int(user["usia"]),
                str(user["gender"]),
                str(user["pendidikan"]),
                int(user["penghasilan_bulanan"]),
                payload.jumlah_pinjaman,
                payload.tenor_bulan,
                int(user["skor_kredit_internal"]),
                int(user["saldo_tabungan"]),
                int(user.get("nilai_agunan", 100000)),
                result["rasio_pinjaman_ke_tabungan"],
                result["rasio_cicilan_ke_penghasilan"],
                result["hasil_prediksi"],
                result["target_prediksi"],
                result["probabilitas_layak"],
                status_pinjaman,
            ),
        )
        return int(cur.lastrowid)


def _render_pengajuan(
    request: Request,
    user: dict[str, Any],
    db,
    *,
    form_values: dict[str, Any] | None = None,
    prediction: dict[str, Any] | None = None,
    error: str | None = None,
    success: str | None = None,
    status_code: int = status.HTTP_200_OK,
) -> HTMLResponse:
    csrf_token, csrf_cookie, is_new = generate_csrf_token(request)
    history = _fetch_user_credit_history(db, user["id"])
    unpaid = _fetch_active_unpaid_summary(db, user["id"])
    limit_info = calculate_member_credit_limit(user, unpaid["total_belum_lunas_csv"])

    suggested_amount = min(80000, max(1000, limit_info["sisa_limit_csv"])) if limit_info["sisa_limit_csv"] >= 1000 else 0
    defaults = {
        "jumlah_pinjaman": suggested_amount,
        "tenor_bulan": 36,
    }
    if form_values:
        defaults.update(form_values)

    response = templates.TemplateResponse(
        request,
        "pengajuan.html",
        {
            "request": request,
            "user": user,
            "csrf_token": csrf_token,
            "form_values": defaults,
            "prediction": prediction,
            "history": history,
            "unpaid_summary": unpaid,
            "limit_info": limit_info,
            "error": error,
            "success": success,
            "active_page": "pengajuan",
        },
        status_code=status_code,
    )
    if is_new or not request.cookies.get("credkops_csrf"):
        attach_csrf_cookie(response, csrf_cookie)
    return response


@router.get("/pengajuan", response_class=HTMLResponse)
def pengajuan_page(
    request: Request,
    msg: str | None = None,
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    return _render_pengajuan(request, user, db, success=msg)


@router.post("/pengajuan", response_class=HTMLResponse)
def pengajuan_submit(
    request: Request,
    jumlah_pinjaman: int = Form(...),
    tenor_bulan: int = Form(default=36),
    csrf_token: str = Form(default=""),
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    verify_csrf_token(request, csrf_token)
    raw_values = {
        "jumlah_pinjaman": jumlah_pinjaman,
        "tenor_bulan": tenor_bulan,
    }

    try:
        payload = KreditPengajuanSchema(**raw_values)
    except ValidationError as exc:
        msg = "; ".join(err["msg"] for err in exc.errors())
        return _render_pengajuan(
            request,
            user,
            db,
            form_values=raw_values,
            error=f"Input pengajuan tidak valid: {msg}",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    unpaid = _fetch_active_unpaid_summary(db, user["id"])
    limit_info = calculate_member_credit_limit(user, unpaid["total_belum_lunas_csv"])

    if limit_info["sisa_limit_csv"] < 1000:
        return _render_pengajuan(
            request,
            user,
            db,
            form_values=raw_values,
            error=(
                "Sisa batas peminjaman akun Anda saat ini adalah Rp0 karena telah mencapai plafon "
                "atau masih memiliki kredit aktif yang belum lunas. Lunasi kredit aktif terlebih dahulu."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if payload.jumlah_pinjaman > limit_info["sisa_limit_csv"]:
        return _render_pengajuan(
            request,
            user,
            db,
            form_values=raw_values,
            error=(
                f"Jumlah pinjaman melebihi sisa batas peminjaman akun Anda "
                f"({limit_info['sisa_limit_rp']} / {limit_info['sisa_limit_csv']:,} skala CSV)."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    result = predict_credit_eligibility(
        user,
        payload,
        kredit_belum_lunas_csv=unpaid["total_belum_lunas_csv"],
        cicilan_aktif_bulanan_csv=unpaid["cicilan_aktif_bulanan_csv"],
    )
    submission_id = _save_credit_submission(db, user, payload, result)
    result["submission_id"] = submission_id
    result["jumlah_pinjaman_csv"] = payload.jumlah_pinjaman
    result["jumlah_pinjaman_rp"] = format_rupiah(payload.jumlah_pinjaman)
    result["tenor_bulan"] = payload.tenor_bulan

    return _render_pengajuan(
        request,
        user,
        db,
        form_values=raw_values,
        prediction=result,
    )


@router.post("/pengajuan/{pengajuan_id}/lunasi")
def lunasi_kredit_submit(
    pengajuan_id: int,
    request: Request,
    csrf_token: str = Form(default=""),
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    """Tandai kredit aktif milik akun sendiri sebagai lunas dan tingkatkan skor kredit."""
    verify_csrf_token(request, csrf_token)
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, status_pinjaman
            FROM pengajuan_kredit
            WHERE id = %s AND anggota_id = %s
            LIMIT 1
            """,
            (pengajuan_id, user["id"]),
        )
        row = cur.fetchone()
        if row and row["status_pinjaman"] == "belum_lunas":
            cur.execute(
                """
                UPDATE pengajuan_kredit
                SET status_pinjaman = 'lunas'
                WHERE id = %s AND anggota_id = %s
                """,
                (pengajuan_id, user["id"]),
            )
            new_score = min(850, int(user["skor_kredit_internal"]) + 10)
            cur.execute(
                "UPDATE anggota SET skor_kredit_internal = %s WHERE id = %s",
                (new_score, user["id"]),
            )
    return RedirectResponse(
        url="/pengajuan?msg=Pinjaman+berhasil+dilunasi.+Batas+peminjaman+dan+skor+kredit+Anda+telah+diperbarui.",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.post("/api/kredit/prediksi")
def api_predict_credit(
    request: Request,
    payload: KreditPengajuanSchema,
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    csrf_header = request.headers.get("X-CSRF-Token")
    verify_csrf_token(request, csrf_header)

    unpaid = _fetch_active_unpaid_summary(db, user["id"])
    limit_info = calculate_member_credit_limit(user, unpaid["total_belum_lunas_csv"])
    if payload.jumlah_pinjaman > limit_info["sisa_limit_csv"]:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "detail": f"Jumlah pinjaman melebihi sisa batas akun ({limit_info['sisa_limit_rp']}).",
                "limit_info": limit_info,
            },
        )

    result = predict_credit_eligibility(
        user,
        payload,
        kredit_belum_lunas_csv=unpaid["total_belum_lunas_csv"],
        cicilan_aktif_bulanan_csv=unpaid["cicilan_aktif_bulanan_csv"],
    )
    submission_id = _save_credit_submission(db, user, payload, result)
    return JSONResponse(
        {
            "submission_id": submission_id,
            "anggota_id": user["id"],
            **result,
            "jumlah_pinjaman_rp": format_rupiah(payload.jumlah_pinjaman),
            "limit_info": limit_info,
        }
    )


@router.get("/api/kredit/riwayat")
def api_credit_history(
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    rows = _fetch_user_credit_history(db, user["id"], limit=50)
    serialized = []
    for r in rows:
        serialized.append(
            {
                "id": r["id"],
                "jumlah_pinjaman_csv": r["jumlah_pinjaman"],
                "jumlah_pinjaman_rp": format_rupiah(r["jumlah_pinjaman"]),
                "tenor_bulan": r["tenor_bulan"],
                "hasil_prediksi": r["hasil_prediksi"],
                "status_pinjaman": r.get("status_pinjaman", "ditolak"),
                "probabilitas_layak": float(r["probabilitas_layak"]),
                "created_at": r["created_at"].isoformat() if r["created_at"] else None,
            }
        )
    return {"items": serialized}
