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
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_CANDIDATE_PATHS = (
    ROOT_DIR / "model_tarif.pkl",
    ROOT_DIR / "model" / "model_tarif.pkl",
)
FEATURE_COLUMNS = ["jenis_les", "lokasi_les", "durasi_menit", "jarak_km"]
DEFAULT_LLM_TIMEOUT_SECONDS = 15.0

app = FastAPI(
    title="Guru Privat AI Service",
    version="0.1.0",
    description="FastAPI backend for tutoring fee prediction and AI session summaries.",
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Validate the X-API-Key header against AI_API_SECRET using constant-time comparison."""
    expected_secret = os.getenv("AI_API_SECRET")
    if not expected_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server API secret is not configured.",
        )
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )
    if not hmac.compare_digest(api_key, expected_secret):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )
    return api_key


class PredictFeeRequest(BaseModel):
    """Input features for tutoring fee prediction."""

    jenis_les: str = Field(..., min_length=1, examples=["Calistung"])
    lokasi_les: str = Field(..., min_length=1, examples=["Rumah"])
    durasi_menit: float = Field(..., gt=0, examples=[60])
    jarak_km: float = Field(..., ge=0, examples=[5.0])


class PredictFeeResponse(BaseModel):
    """Predicted tutoring fee response."""

    predicted_fee: float
    currency: str = "IDR"
    input: PredictFeeRequest


class AISummaryRequest(BaseModel):
    """Input payload for generating a tutoring session summary."""

    notes: str = Field(
        ...,
        min_length=1,
        examples=["Siswa sudah memahami perkalian dasar, perlu latihan soal cerita."],
    )
    student_name: str | None = Field(default=None, examples=["Budi"])
    topic: str | None = Field(default=None, examples=["Matematika Dasar"])
    language: str = Field(default="id", min_length=2, examples=["id"])
    fallback_text: str | None = Field(default=None)


class AISummaryResponse(BaseModel):
    """Generated summary response with source attribution."""

    summary: str
    source: Literal["ai", "fallback"]


@lru_cache(maxsize=1)
def get_tarif_model() -> Any:
    """Lazily load and cache the scikit-learn tariff prediction model."""
    model_path = next((path for path in MODEL_CANDIDATE_PATHS if path.is_file()), None)
    if model_path is None:
        raise FileNotFoundError(
            f"model_tarif.pkl not found in {', '.join(str(p) for p in MODEL_CANDIDATE_PATHS)}"
        )
    return joblib.load(model_path)


def _strip_markdown(text: str) -> str:
    """Remove common markdown formatting tokens from LLM output."""
    cleaned = re.sub(r"(\*\*|__|~~|`)", "", text)
    cleaned = re.sub(r"(?<!\w)\*(?!\s)|(?<!\s)\*(?!\w)", "", cleaned)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*+]\s+", "- ", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def _build_fallback_summary(payload: AISummaryRequest) -> str:
    """Return a clean deterministic summary when LLM providers are unavailable."""
    if payload.fallback_text and payload.fallback_text.strip():
        return _strip_markdown(payload.fallback_text)

    parts: list[str] = []
    if payload.student_name:
        parts.append(f"Ringkasan sesi belajar {payload.student_name}")
    else:
        parts.append("Ringkasan sesi belajar")

    if payload.topic:
        parts.append(f"topik {payload.topic}")

    header = " - ".join(parts)
    return _strip_markdown(f"{header}: {payload.notes.strip()}")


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


def _build_summary_messages(payload: AISummaryRequest) -> list[dict[str, str]]:
    """Construct chat messages for the LLM summary request."""
    context_lines = [f"Bahasa output: {payload.language}"]
    if payload.student_name:
        context_lines.append(f"Nama siswa: {payload.student_name}")
    if payload.topic:
        context_lines.append(f"Topik: {payload.topic}")
    context_lines.append(f"Catatan sesi: {payload.notes}")

    return [
        {
            "role": "system",
            "content": (
                "Kamu adalah asisten pendidikan Guru Privat. Buat ringkasan singkat, jelas, "
                "dan ramah untuk orang tua siswa dalam teks polos tanpa format Markdown."
            ),
        },
        {"role": "user", "content": "\n".join(context_lines)},
    ]


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Public health check endpoint."""
    return {"status": "ok"}


@app.post("/predict-fee", response_model=PredictFeeResponse, tags=["Prediction"])
def predict_fee(
    payload: PredictFeeRequest,
    _: str = Depends(verify_api_key),
) -> PredictFeeResponse:
    """Predict tutoring fee from lesson attributes using the trained ML pipeline."""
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

    features_df = pd.DataFrame([payload.model_dump()], columns=FEATURE_COLUMNS)
    try:
        prediction = model.predict(features_df)[0]
    except Exception as exc:
        logger.exception("Model prediction failed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Prediction failed for input payload: {exc}",
        ) from exc

    return PredictFeeResponse(
        predicted_fee=round(float(prediction), 2),
        input=payload,
    )


@app.post("/ai-summary", response_model=AISummaryResponse, tags=["AI Summary"])
async def ai_summary(
    payload: AISummaryRequest,
    _: str = Depends(verify_api_key),
) -> AISummaryResponse:
    """Generate a plain-text tutoring summary with deterministic fallback."""
    providers = _resolve_llm_providers()
    messages = _build_summary_messages(payload)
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
                return AISummaryResponse(
                    summary=_strip_markdown(content),
                    source="ai",
                )
        except Exception as exc:
            logger.warning(
                "LLM provider %s (%s) failed: %s",
                cfg["provider"],
                cfg["model"],
                exc,
            )

    return AISummaryResponse(
        summary=_build_fallback_summary(payload),
        source="fallback",
    )
