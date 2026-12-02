"""Router dashboard tabungan, mutasi saldo, dan prediksi regresi 3-6 bulan."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Form, Query, Request, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.auth import format_month_label, require_user, seed_member_savings_history
from app.database import get_db
from app.ml_service import (
    RUPIAH_SCALE_FACTOR,
    format_rupiah,
    load_savings_model,
    predict_savings_trajectory,
)
from app.schemas import TabunganMutasiSchema
from app.security import attach_csrf_cookie, generate_csrf_token, verify_csrf_token

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
templates.env.filters["rupiah"] = format_rupiah

router = APIRouter(tags=["tabungan"])


def _get_user_savings_history(db, user: dict[str, Any]) -> list[dict[str, Any]]:
    """Ambil riwayat 12 bulan tabungan hanya milik akun yang login."""
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT id, periode_bulan, bulan_label, jenis_transaksi,
                   nominal_mutasi, saldo_akhir, keterangan, is_simulasi
            FROM transaksi_tabungan
            WHERE anggota_id = %s
            ORDER BY periode_bulan ASC
            """,
            (user["id"],),
        )
        rows = list(cur.fetchall())

    if not rows:
        seed_member_savings_history(
            db=db,
            anggota_id=user["id"],
            saldo_tabungan=user["saldo_tabungan"],
            penghasilan_bulanan=user["penghasilan_bulanan"],
            seed=user["id"] + 100,
        )
        with db.cursor() as cur:
            cur.execute(
                """
                SELECT id, periode_bulan, bulan_label, jenis_transaksi,
                       nominal_mutasi, saldo_akhir, keterangan, is_simulasi
                FROM transaksi_tabungan
                WHERE anggota_id = %s
                ORDER BY periode_bulan ASC
                """,
                (user["id"],),
            )
            rows = list(cur.fetchall())
    return rows


def _get_user_credit_summary(db, anggota_id: int) -> dict[str, Any]:
    """Ambil ringkasan pengajuan kredit terakhir milik akun ini untuk grafik perbandingan."""
    with db.cursor() as cur:
        cur.execute(
            """
            SELECT COUNT(*) AS total_pengajuan,
                   COALESCE(SUM(CASE WHEN target_prediksi = 1 THEN 1 ELSE 0 END), 0) AS total_layak,
                   COALESCE(MAX(jumlah_pinjaman), 0) AS pinjaman_maks,
                   COALESCE(AVG(jumlah_pinjaman), 0) AS rata_pinjaman
            FROM pengajuan_kredit
            WHERE anggota_id = %s
            """,
            (anggota_id,),
        )
        agg = cur.fetchone() or {}

        cur.execute(
            """
            SELECT id, jumlah_pinjaman, tenor_bulan, hasil_prediksi,
                   probabilitas_layak, created_at
            FROM pengajuan_kredit
            WHERE anggota_id = %s
            ORDER BY created_at DESC, id DESC
            LIMIT 5
            """,
            (anggota_id,),
        )
        recent = list(cur.fetchall())

    latest_loan = recent[0]["jumlah_pinjaman"] if recent else 0
    return {
        "total_pengajuan": int(agg.get("total_pengajuan", 0)),
        "total_layak": int(agg.get("total_layak", 0)),
        "pinjaman_terakhir_csv": int(latest_loan),
        "rata_pinjaman_csv": int(round(float(agg.get("rata_pinjaman", 0)))),
        "recent": recent,
    }


def _build_dashboard_payload(
    db, user: dict[str, Any], horizon: int = 6
) -> dict[str, Any]:
    rows = _get_user_savings_history(db, user)
    recent_12 = rows[-12:]
    balances = [float(r["saldo_akhir"]) for r in recent_12]
    last_period = recent_12[-1]["periode_bulan"] if recent_12 else date.today().replace(day=1)

    forecast = predict_savings_trajectory(
        balances=balances,
        monthly_income=float(user["penghasilan_bulanan"]),
        age=int(user["usia"]),
        horizon=horizon,
        last_period=last_period,
    )
    credit_summary = _get_user_credit_summary(db, user["id"])
    savings_artifact = load_savings_model()

    history_chart = [
        {
            "bulan_label": r["bulan_label"],
            "saldo_csv": int(r["saldo_akhir"]),
            "saldo_rupiah_angka": int(r["saldo_akhir"]) * RUPIAH_SCALE_FACTOR,
            "is_simulasi": bool(r["is_simulasi"]),
        }
        for r in recent_12
    ]

    latest_saldo_csv = int(recent_12[-1]["saldo_akhir"]) if recent_12 else int(user["saldo_tabungan"])
    # Jika anggota belum pernah mengajukan pinjaman, tampilkan referensi simulasi 0 pada pinjaman
    loan_compare_csv = credit_summary["pinjaman_terakhir_csv"]

    return {
        "history_rows": recent_12,
        "history_chart": history_chart,
        "forecast": forecast,
        "horizon": horizon,
        "latest_saldo_csv": latest_saldo_csv,
        "credit_summary": credit_summary,
        "comparison": {
            "saldo_tabungan_csv": latest_saldo_csv,
            "saldo_tabungan_rp_angka": latest_saldo_csv * RUPIAH_SCALE_FACTOR,
            "jumlah_pinjaman_csv": loan_compare_csv,
            "jumlah_pinjaman_rp_angka": loan_compare_csv * RUPIAH_SCALE_FACTOR,
            "proyeksi_akhir_csv": forecast[-1]["saldo_csv"] if forecast else latest_saldo_csv,
            "proyeksi_akhir_rp_angka": (
                forecast[-1]["saldo_rupiah_angka"]
                if forecast
                else latest_saldo_csv * RUPIAH_SCALE_FACTOR
            ),
        },
        "savings_model_info": {
            "model_name": savings_artifact.get("model_name", "Regressor"),
            "metrics": savings_artifact.get("metrics", {}),
            "is_synthetic_history": True,
        },
    }


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(
    request: Request,
    horizon: int = Query(default=6, ge=3, le=6),
    error: str | None = Query(default=None),
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    csrf_token, csrf_cookie, is_new = generate_csrf_token(request)
    payload = _build_dashboard_payload(db, user, horizon=horizon)

    response = templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "request": request,
            "user": user,
            "csrf_token": csrf_token,
            "active_page": "dashboard",
            "error": error,
            **payload,
        },
    )
    if is_new or not request.cookies.get("credkops_csrf"):
        attach_csrf_cookie(response, csrf_cookie)
    return response


@router.get("/api/tabungan/prediksi")
def api_tabungan_forecast(
    horizon: int = Query(default=6, ge=3, le=6),
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    payload = _build_dashboard_payload(db, user, horizon=horizon)
    return JSONResponse(
        {
            "horizon": payload["horizon"],
            "history": payload["history_chart"],
            "forecast": payload["forecast"],
            "comparison": payload["comparison"],
            "model_info": payload["savings_model_info"],
        }
    )


@router.post("/tabungan/mutasi")
def add_savings_mutation(
    request: Request,
    jenis_transaksi: str = Form(...),
    nominal: int = Form(...),
    keterangan: str = Form(default=""),
    csrf_token: str = Form(default=""),
    user: dict[str, Any] = Depends(require_user),
    db=Depends(get_db),
):
    verify_csrf_token(request, csrf_token)
    try:
        mutasi = TabunganMutasiSchema(
            jenis_transaksi=jenis_transaksi,
            nominal=nominal,
            keterangan=keterangan,
        )
    except ValidationError as exc:
        msg = "; ".join(err["msg"] for err in exc.errors())
        return RedirectResponse(
            url=f"/dashboard?error={msg}",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    current_balance = int(user["saldo_tabungan"])
    delta = mutasi.nominal if mutasi.jenis_transaksi == "setoran" else -mutasi.nominal
    new_balance = current_balance + delta
    if new_balance < 1000:
        return RedirectResponse(
            url="/dashboard?error=Saldo+tidak+mencukupi+untuk+penarikan+tersebut.",
            status_code=status.HTTP_303_SEE_OTHER,
        )

    periode = date.today().replace(day=1)
    label = format_month_label(periode)
    ket_text = mutasi.keterangan.strip() or (
        "Setoran tabungan anggota"
        if mutasi.jenis_transaksi == "setoran"
        else "Penarikan tabungan anggota"
    )

    with db.cursor() as cur:
        cur.execute(
            "UPDATE anggota SET saldo_tabungan = %s WHERE id = %s",
            (new_balance, user["id"]),
        )
        cur.execute(
            """
            INSERT INTO transaksi_tabungan
                (anggota_id, periode_bulan, bulan_label, jenis_transaksi,
                 nominal_mutasi, saldo_akhir, keterangan, is_simulasi)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 0)
            ON DUPLICATE KEY UPDATE
                jenis_transaksi = VALUES(jenis_transaksi),
                nominal_mutasi = nominal_mutasi + VALUES(nominal_mutasi),
                saldo_akhir = VALUES(saldo_akhir),
                keterangan = VALUES(keterangan),
                is_simulasi = 0
            """,
            (
                user["id"],
                periode,
                label,
                mutasi.jenis_transaksi,
                delta,
                new_balance,
                ket_text,
            ),
        )

    return RedirectResponse(url="/dashboard", status_code=status.HTTP_303_SEE_OTHER)

