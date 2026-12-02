"""Skema validasi Pydantic (server-side) untuk request API & form."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

GenderType = Literal["female", "male"]
PendidikanType = Literal[
    "High School", "Associate", "Bachelor", "Master", "Doctorate"
]

USERNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_.-]{3,50}$")


class RegisterSchema(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=8, max_length=128)
    nama_lengkap: str = Field(min_length=2, max_length=100)
    usia: int = Field(ge=18, le=80)
    gender: GenderType
    pendidikan: PendidikanType
    penghasilan_bulanan: int = Field(ge=1000, le=10_000_000)
    saldo_tabungan: int = Field(ge=1000, le=50_000_000)
    nilai_agunan: int = Field(default=100000, ge=0, le=10_000_000)

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        cleaned = v.strip()
        if not USERNAME_PATTERN.match(cleaned):
            raise ValueError(
                "Username hanya boleh berisi huruf, angka, titik, garis bawah, atau tanda hubung (3-50 karakter)."
            )
        return cleaned.lower()

    @field_validator("nama_lengkap")
    @classmethod
    def validate_nama(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 2:
            raise ValueError("Nama lengkap minimal 2 karakter.")
        return cleaned


class LoginSchema(BaseModel):
    username: str = Field(min_length=1, max_length=50)
    password: str = Field(min_length=1, max_length=128)


class KreditPengajuanSchema(BaseModel):
    """Input form pengajuan kredit: hanya jumlah pinjaman dan tenor (data akun diambil dari DB)."""

    jumlah_pinjaman: int = Field(ge=1000, le=350_000)
    tenor_bulan: int = Field(default=36, ge=6, le=120)


class TabunganForecastRequest(BaseModel):
    horizon: int = Field(default=6, ge=3, le=6)


class TabunganMutasiSchema(BaseModel):
    jenis_transaksi: Literal["setoran", "penarikan"]
    nominal: int = Field(ge=100, le=10_000_000)
    keterangan: str = Field(default="", max_length=200)


class ProfileUpdateSchema(BaseModel):
    nama_lengkap: str = Field(min_length=2, max_length=100)
    usia: int = Field(ge=18, le=80)
    gender: GenderType
    pendidikan: PendidikanType
    penghasilan_bulanan: int = Field(ge=1000, le=10_000_000)
    nilai_agunan: int = Field(default=100000, ge=0, le=10_000_000)

    @field_validator("nama_lengkap")
    @classmethod
    def validate_nama_profil(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if len(cleaned) < 2:
            raise ValueError("Nama lengkap minimal 2 karakter.")
        return cleaned


class PasswordChangeSchema(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)
