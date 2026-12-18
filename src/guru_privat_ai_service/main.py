import hmac
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from any_llm import AnyLLM
from fastapi import Depends, FastAPI, HTTPException, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent.parent
MODEL_CANDIDATE_PATHS = (
    PACKAGE_DIR / "model" / "model_tarif.pkl",
    PACKAGE_DIR / "model_tarif.pkl",
    ROOT_DIR / "model_tarif.pkl",
    ROOT_DIR / "model" / "model_tarif.pkl",
    ROOT_DIR / "src" / "model_tarif.pkl",
    ROOT_DIR / "src" / "model" / "model_tarif.pkl",
)
FEATURE_COLUMNS = ["jenis_les", "lokasi_les", "durasi_menit", "jarak_km"]
DEFAULT_LLM_TIMEOUT_SECONDS = 15.0

BULAN_ID = {
    "01": "Januari",
    "02": "Februari",
    "03": "Maret",
    "04": "April",
    "05": "Mei",
    "06": "Juni",
    "07": "Juli",
    "08": "Agustus",
    "09": "September",
    "10": "Oktober",
    "11": "November",
    "12": "Desember",
}

app = FastAPI(
    title="Guru Privat AI Service API",
    description="REST API Estimasi Tarif Les & Ringkasan Bisnis AI",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate X-API-Key header against AI_API_SECRET using constant-time comparison."""
    expected_secret = os.getenv("AI_API_SECRET", "")
    if not expected_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server API secret is not configured.",
        )
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: X-API-Key header is missing.",
        )
    if not hmac.compare_digest(api_key, expected_secret):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: X-API-Key is invalid.",
        )
    return api_key


class FeeRequest(BaseModel):
    """Validated input schema for tutoring fee prediction."""

    model_config = ConfigDict(extra="ignore")

    jenis_les: Literal["Calistung", "Mapel"] = Field(..., examples=["Mapel"])
    lokasi_les: Literal["Tempat", "Rumah"] = Field(..., examples=["Rumah"])
    durasi_menit: int = Field(..., ge=30, le=90, examples=[60])
    jarak_km: float = Field(..., ge=0.0, le=20.0, examples=[5.5])

    @field_validator("jenis_les", "lokasi_les", mode="before")
    @classmethod
    def normalize_title(cls, value: Any) -> str:
        return str(value).strip().title()

    @model_validator(mode="after")
    def validate_combination(self) -> "FeeRequest":
        if self.lokasi_les == "Tempat" and self.jarak_km != 0.0:
            raise ValueError("Untuk lokasi 'Tempat', jarak_km wajib 0.0.")
        if self.lokasi_les == "Rumah" and self.jarak_km <= 0.0:
            raise ValueError("Untuk lokasi 'Rumah', jarak_km wajib lebih dari 0.0.")
        if self.jenis_les == "Calistung" and self.durasi_menit not in (30, 45):
            raise ValueError("Untuk 'Calistung', durasi_menit hanya boleh 30 atau 45.")
        if self.jenis_les == "Mapel" and self.durasi_menit not in (45, 60, 90):
            raise ValueError("Untuk 'Mapel', durasi_menit hanya boleh 45, 60, atau 90.")
        return self


class FeeResponse(BaseModel):
    """Structured tutoring fee recommendation response."""

    status: Literal["success"] = "success"
    recommended_fee: int
    range_min: int
    range_max: int
    paket_8x: int
    paket_12x: int
    currency: str = "IDR"
    explanation: str


class SummaryRequest(BaseModel):
    """Input payload for AI executive business summary."""

    model_config = ConfigDict(extra="ignore")

    total_pemasukan: int = Field(..., ge=0, examples=[32615000])
    sesi_hadir: int = Field(..., ge=0, examples=[1519])
    murid_aktif: int = Field(default=0, ge=0, examples=[152])
    top_kategori: str | None = Field(default=None, examples=["Calistung"])
    tagihan_pending: int = Field(default=0, ge=0, examples=[7])
    estimasi_pemasukan: int | None = Field(default=None, ge=0, examples=[32300000])
    pemasukan_bulan_lalu: int | None = Field(default=None, ge=0, examples=[31365000])
    periode: str | None = Field(default=None, examples=["2026-10"])
    filter_tutor: str | None = Field(default=None, examples=["Semua Tutor"])
    fallback_text: str | None = Field(default=None)

    @field_validator("top_kategori", "periode", "filter_tutor", "fallback_text", mode="before")
    @classmethod
    def blank_to_none(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned if cleaned else None


class SummaryResponse(BaseModel):
    """AI summary response with explicit source and provider attribution."""

    status: Literal["success", "fallback"]
    source: Literal["ai", "fallback"]
    provider: str | None = None
    model: str | None = None
    summary_text: str


@lru_cache(maxsize=1)
def get_tarif_model() -> Any:
    """Lazily load and cache the scikit-learn tariff prediction model."""
    model_path = next((path for path in MODEL_CANDIDATE_PATHS if path.is_file()), None)
    if model_path is None:
        raise FileNotFoundError(
            f"model_tarif.pkl not found in {', '.join(str(p) for p in MODEL_CANDIDATE_PATHS)}"
        )
    return joblib.load(model_path)


def _is_model_available() -> bool:
    return get_tarif_model.cache_info().currsize > 0 or any(
        path.is_file() for path in MODEL_CANDIDATE_PATHS
    )


def _fmt_rp(amount: int) -> str:
    return f"Rp {int(amount):,}".replace(",", ".")


def _fmt_num(number: int) -> str:
    return f"{int(number):,}".replace(",", ".")


def _fmt_periode_id(periode: str | None) -> str:
    if not periode:
        return "periode ini"
    match = re.match(r"^(\d{4})-(\d{2})$", periode.strip())
    if match and match.group(2) in BULAN_ID:
        return f"{BULAN_ID[match.group(2)]} {match.group(1)}"
    return periode.strip()


def _strip_markdown(text: str) -> str:
    """Remove markdown formatting tokens so output is clean plain text."""
    cleaned = re.sub(r"(\*\*|__|~~|`)", "", text)
    cleaned = re.sub(r"(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", cleaned)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    return cleaned.replace("*", "").strip()


def _resolve_llm_providers() -> list[dict[str, str]]:
    """Build ordered list of LLM provider configs from environment variables."""
    providers_raw = os.getenv("LLM_PROVIDERS_JSON")
    configs: list[dict[str, str]] = []

    if providers_raw:
        try:
            parsed = json.loads(providers_raw)
            if isinstance(parsed, list):
                for item in parsed:
                    if not isinstance(item, dict):
                        continue
                    provider = str(item.get("provider", "")).strip()
                    model = str(item.get("model", "")).strip()
                    api_key = str(
                        item.get("api_key")
                        or (os.getenv(str(item["api_key_env"])) if item.get("api_key_env") else "")
                        or os.getenv(f"{provider.upper()}_API_KEY", "")
                    ).strip()
                    if provider and model and api_key:
                        configs.append(
                            {"provider": provider, "model": model, "api_key": api_key}
                        )
        except json.JSONDecodeError:
            logger.warning("Invalid LLM_PROVIDERS_JSON; falling back to single provider env vars.")

    if configs:
        return configs

    provider = os.getenv("LLM_PROVIDER", "gemini").strip()
    model = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
    api_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv(f"{provider.upper()}_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or ""
    ).strip()

    if provider and model and api_key:
        return [{"provider": provider, "model": model, "api_key": api_key}]
    return []


def _fee_bounds_and_explanation(req: FeeRequest, raw_prediction: float) -> tuple[int, int, int, str]:
    """Clamp predicted fee to policy bounds and build an everyday Indonesian explanation."""
    if req.lokasi_les == "Tempat":
        min_cap, max_cap = 15000, 15000
    elif req.jarak_km <= 3.0:
        fixed_near = 15000 if req.jenis_les == "Calistung" else 20000
        min_cap, max_cap = fixed_near, fixed_near
    elif req.jenis_les == "Calistung":
        min_cap, max_cap = 20000, 25000
    else:
        min_cap, max_cap = 25000, 50000

    rounded = round(raw_prediction / 5000.0) * 5000
    fee = int(max(min_cap, min(max_cap, rounded)))

    dur_std = "30-45 menit" if req.jenis_les == "Calistung" else "45-90 menit"
    if req.lokasi_les == "Tempat":
        note = (
            f"Tarif tetap les di tempat untuk {req.jenis_les} adalah {_fmt_rp(fee)} "
            f"per pertemuan (durasi standar {dur_std})."
        )
    elif req.jarak_km <= 3.0:
        note = (
            f"Tarif jarak dekat (kurang dari 10 menit naik motor) berlaku tetap "
            f"{_fmt_rp(fee)} per pertemuan untuk durasi standar."
        )
    elif req.jarak_km > 14.0:
        note = (
            f"Perjalanan sangat jauh (lebih dari 30 menit naik motor / di atas 14 km). "
            f"Saran tarif {req.jenis_les} {_fmt_rp(fee)} per pertemuan; silakan bicarakan "
            f"tambahan uang bensin dengan orang tua siswa."
        )
    else:
        zona_lbl = (
            "sedang (10-20 menit naik motor)"
            if req.jarak_km <= 8.0
            else "jauh (20-30 menit naik motor)"
        )
        note = (
            f"Saran tarif {req.jenis_les} privat ke rumah untuk durasi {req.durasi_menit} "
            f"menit dengan perjalanan {zona_lbl}."
        )

    return fee, min_cap, max_cap, note


def _compute_trends_and_fallback(
    req: SummaryRequest, periode_lbl: str, tutor_lbl: str
) -> tuple[str, str, str]:
    """Compute trend/estimation comparisons in Python and construct deterministic fallback text."""
    tren_info = ""
    if req.pemasukan_bulan_lalu is not None and req.pemasukan_bulan_lalu > 0:
        diff_pct = ((req.total_pemasukan - req.pemasukan_bulan_lalu) / req.pemasukan_bulan_lalu) * 100
        pct_str = f"{abs(diff_pct):.1f}".replace(".", ",")
        if abs(diff_pct) < 1.0:
            tren_info = "stabil dibanding bulan sebelumnya"
        elif diff_pct > 0:
            tren_info = (
                f"naik sekitar {pct_str}% dibanding bulan sebelumnya "
                f"({_fmt_rp(req.pemasukan_bulan_lalu)})"
            )
        else:
            tren_info = (
                f"turun sekitar {pct_str}% dibanding bulan sebelumnya "
                f"({_fmt_rp(req.pemasukan_bulan_lalu)})"
            )

    est_info = ""
    if req.estimasi_pemasukan is not None and req.estimasi_pemasukan > 0:
        selisih = req.total_pemasukan - req.estimasi_pemasukan
        batas_wajar = int(0.01 * req.estimasi_pemasukan)
        if abs(selisih) <= batas_wajar:
            est_info = f"sudah sesuai dengan perkiraan dari sesi hadir ({_fmt_rp(req.estimasi_pemasukan)})"
        elif selisih < 0:
            est_info = (
                f"masih kurang {_fmt_rp(abs(selisih))} dari perkiraan sesi hadir "
                f"({_fmt_rp(req.estimasi_pemasukan)})"
            )
        else:
            est_info = (
                f"lebih tinggi {_fmt_rp(selisih)} dari perkiraan sesi hadir "
                f"({_fmt_rp(req.estimasi_pemasukan)})"
            )

    if req.fallback_text:
        return tren_info, est_info, _strip_markdown(req.fallback_text)

    fallback = (
        f"Halo Mbak Nella, pada {periode_lbl} ({tutor_lbl}) tercatat "
        f"{_fmt_num(req.sesi_hadir)} sesi les terlaksana dengan pemasukan "
        f"{_fmt_rp(req.total_pemasukan)}."
    )
    if tren_info:
        fallback += f" Pemasukan ini {tren_info}."
    elif est_info:
        fallback += f" Pemasukan ini {est_info}."
    if req.top_kategori:
        fallback += f" Program paling banyak diikuti adalah {req.top_kategori}."
    if req.tagihan_pending > 0:
        fallback += f" Ada {req.tagihan_pending} catatan pembayaran yang sebaiknya dicek kembali."

    return tren_info, est_info, fallback


def _build_summary_prompt(
    req: SummaryRequest, periode_lbl: str, tutor_lbl: str, tren_info: str, est_info: str
) -> list[dict[str, str]]:
    """Build chat messages for the LLM executive summary."""
    prompt = (
        "Anda asisten pengelola bimbingan belajar Guru Privat. "
        "Tulis ringkasan singkat 2-3 kalimat dalam bahasa Indonesia yang ramah, santun, "
        "dan mudah dipahami di layar HP.\n"
        "Aturan wajib:\n"
        "- Tulis teks polos saja (DILARANG memakai tanda bintang **, bullet, judul, atau emoji).\n"
        "- Hindari istilah teknis seperti KPI, anomali, agregat, atau fallback.\n"
        "- Hanya gunakan angka dari data di bawah ini, jangan mengarang angka baru.\n"
        'Contoh gaya bahasa: "Halo Mbak Nella, pada Oktober 2026 (Semua Tutor) tercatat '
        "1.519 sesi les dengan pemasukan Rp 32.615.000, naik sekitar 4,0% dari bulan sebelumnya. "
        'Program Calistung paling banyak diikuti, dan ada 7 catatan pembayaran yang perlu dicek kembali."\n\n'
        f"Data: Periode {periode_lbl}, Cakupan {tutor_lbl}, Pemasukan {_fmt_rp(req.total_pemasukan)}, "
        f"Sesi hadir {_fmt_num(req.sesi_hadir)}, Murid diajar {_fmt_num(req.murid_aktif)}, "
        f"Program terbanyak: {req.top_kategori or 'belum ada'}, "
        f"Catatan perlu dicek: {req.tagihan_pending}"
        + (f", Tren bulan lalu: {tren_info}" if tren_info else "")
        + (f", Perbandingan perkiraan sesi: {est_info}" if est_info else "")
        + "."
    )
    return [{"role": "user", "content": prompt}]


@app.get("/", tags=["Health"])
@app.get("/health", tags=["Health"])
def health_check() -> dict[str, Any]:
    """Public lightweight health check endpoint."""
    return {
        "status": "awake",
        "model_loaded": _is_model_available(),
        "auth_enabled": bool(os.getenv("AI_API_SECRET")),
    }


@app.post("/predict-fee", response_model=FeeResponse, tags=["Prediction"])
def predict_fee(
    req: FeeRequest,
    _: str = Depends(verify_api_key),
) -> FeeResponse:
    """Predict tutoring fee with strict business combination validation."""
    try:
        model = get_tarif_model()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to load model_tarif.pkl")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to load prediction model: {exc}",
        ) from exc

    features_df = pd.DataFrame([req.model_dump()], columns=FEATURE_COLUMNS)
    try:
        raw_prediction = float(model.predict(features_df)[0])
    except Exception as exc:
        logger.exception("Model prediction failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction failed for input payload: {exc}",
        ) from exc

    fee, min_cap, max_cap, explanation = _fee_bounds_and_explanation(req, raw_prediction)
    is_fixed = req.lokasi_les == "Tempat" or req.jarak_km <= 3.0

    return FeeResponse(
        status="success",
        recommended_fee=fee,
        range_min=fee if is_fixed else max(min_cap, fee - 5000),
        range_max=fee if is_fixed else min(max_cap, fee + 5000),
        paket_8x=fee * 8,
        paket_12x=fee * 12,
        currency="IDR",
        explanation=explanation,
    )


@app.post("/ai-summary", response_model=SummaryResponse, tags=["AI Summary"])
async def ai_summary(
    req: SummaryRequest,
    _: str = Depends(verify_api_key),
) -> SummaryResponse:
    """Generate a plain-text Indonesian executive summary with safe fallback."""
    periode_lbl = _fmt_periode_id(req.periode)
    tutor_lbl = req.filter_tutor or "Semua Tutor"

    if req.sesi_hadir == 0 and req.total_pemasukan == 0:
        return SummaryResponse(
            status="fallback",
            source="fallback",
            summary_text=(
                f"Belum ada sesi les hadir atau pembayaran yang tercatat pada "
                f"{periode_lbl} ({tutor_lbl})."
            ),
        )

    tren_info, est_info, fallback_text = _compute_trends_and_fallback(
        req, periode_lbl, tutor_lbl
    )
    providers = _resolve_llm_providers()
    messages = _build_summary_prompt(req, periode_lbl, tutor_lbl, tren_info, est_info)
    timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", DEFAULT_LLM_TIMEOUT_SECONDS))

    for cfg in providers:
        try:
            llm = AnyLLM.create(cfg["provider"], api_key=cfg["api_key"])
            response = await llm.acompletion(
                model=cfg["model"],
                messages=messages,
                timeout=timeout_seconds,
            )
            content = response.choices[0].message.content if response.choices else None
            if content and content.strip():
                return SummaryResponse(
                    status="success",
                    source="ai",
                    provider=cfg["provider"],
                    model=cfg["model"],
                    summary_text=_strip_markdown(content),
                )
        except Exception as exc:
            logger.warning(
                "LLM provider %s (%s) failed: %s",
                cfg["provider"],
                cfg["model"],
                exc,
            )

    return SummaryResponse(
        status="fallback",
        source="fallback",
        summary_text=fallback_text,
    )
