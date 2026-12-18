import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from guru_privat_ai_service.main import app, get_tarif_model


class TestHealthAndDocs(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_endpoints(self) -> None:
        with patch.dict(os.environ, {"AI_API_SECRET": "test-secret"}, clear=False):
            for path in ("/", "/health"):
                res = self.client.get(path)
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["status"], "awake")
                self.assertTrue(body["model_loaded"])
                self.assertTrue(body["auth_enabled"])

    def test_swagger_and_openapi(self) -> None:
        docs_res = self.client.get("/docs")
        self.assertEqual(docs_res.status_code, 200)

        schema_res = self.client.get("/openapi.json")
        self.assertEqual(schema_res.status_code, 200)
        schema = schema_res.json()
        self.assertIn("/predict-fee", schema["paths"])
        self.assertIn("/ai-summary", schema["paths"])
        self.assertIn("/health", schema["paths"])


class TestAuthSecurity(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.valid_payload = {
            "jenis_les": "Mapel",
            "lokasi_les": "Rumah",
            "durasi_menit": 60,
            "jarak_km": 5.5,
        }

    def test_missing_server_secret_returns_500(self) -> None:
        with patch.dict(os.environ, {"AI_API_SECRET": ""}, clear=False):
            res = self.client.post(
                "/predict-fee",
                json=self.valid_payload,
                headers={"X-API-Key": "anything"},
            )
            self.assertEqual(res.status_code, 500)

    def test_missing_or_invalid_api_key(self) -> None:
        with patch.dict(os.environ, {"AI_API_SECRET": "super-secret"}, clear=False):
            res_missing = self.client.post("/predict-fee", json=self.valid_payload)
            self.assertEqual(res_missing.status_code, 401)

            res_wrong = self.client.post(
                "/predict-fee",
                json=self.valid_payload,
                headers={"X-API-Key": "wrong-secret"},
            )
            self.assertEqual(res_wrong.status_code, 403)


class TestPredictFeeEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.headers = {"X-API-Key": "test-secret"}
        get_tarif_model.cache_clear()

    def test_predict_fee_scenarios_with_real_model(self) -> None:
        scenarios = [
            (
                {"jenis_les": "Calistung", "lokasi_les": "Tempat", "durasi_menit": 30, "jarak_km": 0.0},
                15000,
                True,
            ),
            (
                {"jenis_les": "Calistung", "lokasi_les": "Rumah", "durasi_menit": 45, "jarak_km": 2.0},
                15000,
                True,
            ),
            (
                {"jenis_les": "Mapel", "lokasi_les": "Rumah", "durasi_menit": 60, "jarak_km": 5.5},
                30000,
                False,
            ),
            (
                {"jenis_les": "Mapel", "lokasi_les": "Rumah", "durasi_menit": 90, "jarak_km": 16.0},
                50000,
                False,
            ),
        ]
        with patch.dict(os.environ, {"AI_API_SECRET": "test-secret"}, clear=False):
            for payload, expected_fee, is_fixed in scenarios:
                with self.subTest(payload=payload):
                    res = self.client.post("/predict-fee", json=payload, headers=self.headers)
                    self.assertEqual(res.status_code, 200)
                    data = res.json()
                    self.assertEqual(data["status"], "success")
                    self.assertEqual(data["recommended_fee"], expected_fee)
                    self.assertEqual(data["paket_8x"], expected_fee * 8)
                    self.assertEqual(data["paket_12x"], expected_fee * 12)
                    self.assertEqual(data["currency"], "IDR")
                    if is_fixed:
                        self.assertEqual(data["range_min"], expected_fee)
                        self.assertEqual(data["range_max"], expected_fee)
                    else:
                        self.assertLessEqual(data["range_min"], expected_fee)
                        self.assertGreaterEqual(data["range_max"], expected_fee)
                    if payload["jarak_km"] > 14.0:
                        self.assertIn("uang bensin", data["explanation"])

    def test_predict_fee_invalid_combination_returns_422(self) -> None:
        with patch.dict(os.environ, {"AI_API_SECRET": "test-secret"}, clear=False):
            res = self.client.post(
                "/predict-fee",
                json={"jenis_les": "Calistung", "lokasi_les": "Rumah", "durasi_menit": 90, "jarak_km": 5.5},
                headers=self.headers,
            )
            self.assertEqual(res.status_code, 422)


class TestAiSummaryEndpoint(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.headers = {"X-API-Key": "test-secret"}
        self.payload = {
            "total_pemasukan": 32615000,
            "sesi_hadir": 1519,
            "murid_aktif": 152,
            "top_kategori": "Calistung",
            "tagihan_pending": 7,
            "estimasi_pemasukan": 32300000,
            "pemasukan_bulan_lalu": 31365000,
            "periode": "2026-10",
            "filter_tutor": "Semua Tutor",
        }

    def test_zero_sessions_returns_fallback(self) -> None:
        with patch.dict(os.environ, {"AI_API_SECRET": "test-secret"}, clear=False):
            res = self.client.post(
                "/ai-summary",
                json={"total_pemasukan": 0, "sesi_hadir": 0, "periode": "2026-10"},
                headers=self.headers,
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "fallback")
            self.assertEqual(body["source"], "fallback")
            self.assertIn("Oktober 2026", body["summary_text"])

    def test_no_llm_key_uses_deterministic_fallback(self) -> None:
        env = {
            "AI_API_SECRET": "test-secret",
            "LLM_PROVIDERS_JSON": "",
            "LLM_API_KEY": "",
            "GEMINI_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=False):
            res = self.client.post("/ai-summary", json=self.payload, headers=self.headers)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "fallback")
            self.assertEqual(body["source"], "fallback")
            self.assertIsNone(body["provider"])
            self.assertIn("Oktober 2026", body["summary_text"])
            self.assertIn("Rp 32.615.000", body["summary_text"])

    def test_llm_success_strips_markdown(self) -> None:
        mock_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="**Halo Mbak Nella**, pemasukan Oktober 2026 adalah Rp 32.615.000."
                    )
                )
            ]
        )
        mock_llm = MagicMock()
        mock_llm.acompletion = AsyncMock(return_value=mock_response)

        env = {"AI_API_SECRET": "test-secret", "GEMINI_API_KEY": "fake-key", "LLM_PROVIDERS_JSON": ""}
        with patch.dict(os.environ, env, clear=False), patch(
            "guru_privat_ai_service.main.AnyLLM.create", return_value=mock_llm
        ):
            res = self.client.post("/ai-summary", json=self.payload, headers=self.headers)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "success")
            self.assertEqual(body["source"], "ai")
            self.assertEqual(body["provider"], "gemini")
            self.assertNotIn("**", body["summary_text"])

    def test_llm_failure_falls_back_cleanly(self) -> None:
        mock_llm = MagicMock()
        mock_llm.acompletion = AsyncMock(side_effect=TimeoutError("LLM timeout"))

        env = {"AI_API_SECRET": "test-secret", "GEMINI_API_KEY": "fake-key", "LLM_PROVIDERS_JSON": ""}
        with patch.dict(os.environ, env, clear=False), patch(
            "guru_privat_ai_service.main.AnyLLM.create", return_value=mock_llm
        ):
            res = self.client.post("/ai-summary", json=self.payload, headers=self.headers)
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["status"], "fallback")
            self.assertEqual(body["source"], "fallback")
            self.assertIn("Halo Mbak Nella", body["summary_text"])
