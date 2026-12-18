import json
import os
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from guru_privat_ai_service.main import (
    FeeRequest,
    SummaryRequest,
    _build_summary_prompt,
    _compute_trends_and_fallback,
    _fee_bounds_and_explanation,
    _fmt_num,
    _fmt_periode_id,
    _fmt_rp,
    _resolve_llm_providers,
    _strip_markdown,
)


class TestFormattingHelpers(unittest.TestCase):
    def test_fmt_rp_and_num(self) -> None:
        self.assertEqual(_fmt_rp(30000), "Rp 30.000")
        self.assertEqual(_fmt_rp(32615000), "Rp 32.615.000")
        self.assertEqual(_fmt_num(1519), "1.519")

    def test_fmt_periode_id(self) -> None:
        self.assertEqual(_fmt_periode_id("2026-10"), "Oktober 2026")
        self.assertEqual(_fmt_periode_id(" 2026-01 "), "Januari 2026")
        self.assertEqual(_fmt_periode_id(None), "periode ini")
        self.assertEqual(_fmt_periode_id("2026-Q4"), "2026-Q4")

    def test_strip_markdown(self) -> None:
        raw = "## Judul\nHalo **Mbak Nella**, ada *catatan* `penting` __ya__ ~~lama~~."
        cleaned = _strip_markdown(raw)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("__", cleaned)
        self.assertNotIn("~~", cleaned)
        self.assertNotIn("`", cleaned)
        self.assertNotIn("*", cleaned)
        self.assertTrue(cleaned.startswith("Judul\nHalo Mbak Nella"))


class TestSchemaValidation(unittest.TestCase):
    def test_fee_request_normalizes_case(self) -> None:
        req = FeeRequest(
            jenis_les=" mapel ",
            lokasi_les=" rumah ",
            durasi_menit=60,
            jarak_km=5.5,
        )
        self.assertEqual(req.jenis_les, "Mapel")
        self.assertEqual(req.lokasi_les, "Rumah")

    def test_fee_request_rejects_invalid_combinations(self) -> None:
        invalid_cases = [
            {"jenis_les": "Mapel", "lokasi_les": "Tempat", "durasi_menit": 60, "jarak_km": 2.0},
            {"jenis_les": "Mapel", "lokasi_les": "Rumah", "durasi_menit": 60, "jarak_km": 0.0},
            {"jenis_les": "Calistung", "lokasi_les": "Rumah", "durasi_menit": 60, "jarak_km": 2.0},
            {"jenis_les": "Calistung", "lokasi_les": "Rumah", "durasi_menit": 90, "jarak_km": 2.0},
            {"jenis_les": "Mapel", "lokasi_les": "Rumah", "durasi_menit": 30, "jarak_km": 2.0},
        ]
        for payload in invalid_cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    FeeRequest(**payload)

    def test_summary_request_blank_to_none(self) -> None:
        req = SummaryRequest(
            total_pemasukan=100000,
            sesi_hadir=4,
            top_kategori="   ",
            periode="",
            filter_tutor="  Semua Tutor  ",
        )
        self.assertIsNone(req.top_kategori)
        self.assertIsNone(req.periode)
        self.assertEqual(req.filter_tutor, "Semua Tutor")


class TestFeeBoundsAndExplanation(unittest.TestCase):
    def test_tempat_is_fixed_15000(self) -> None:
        req = FeeRequest(jenis_les="Mapel", lokasi_les="Tempat", durasi_menit=60, jarak_km=0.0)
        fee, min_cap, max_cap, note = _fee_bounds_and_explanation(req, 42000.0)
        self.assertEqual((fee, min_cap, max_cap), (15000, 15000, 15000))
        self.assertIn("Tarif tetap les di tempat", note)

    def test_near_distance_is_fixed(self) -> None:
        cal = FeeRequest(jenis_les="Calistung", lokasi_les="Rumah", durasi_menit=45, jarak_km=2.0)
        fee_cal, _, _, note_cal = _fee_bounds_and_explanation(cal, 28000.0)
        self.assertEqual(fee_cal, 15000)
        self.assertIn("Tarif jarak dekat", note_cal)

        mapel = FeeRequest(jenis_les="Mapel", lokasi_les="Rumah", durasi_menit=60, jarak_km=3.0)
        fee_mapel, _, _, _ = _fee_bounds_and_explanation(mapel, 12000.0)
        self.assertEqual(fee_mapel, 20000)

    def test_far_distance_includes_fuel_note(self) -> None:
        req = FeeRequest(jenis_les="Mapel", lokasi_les="Rumah", durasi_menit=90, jarak_km=16.0)
        fee, min_cap, max_cap, note = _fee_bounds_and_explanation(req, 48700.0)
        self.assertEqual((fee, min_cap, max_cap), (50000, 25000, 50000))
        self.assertIn("uang bensin", note)


class TestSummaryHelpers(unittest.TestCase):
    def test_compute_trends_and_fallback(self) -> None:
        req = SummaryRequest(
            total_pemasukan=32615000,
            sesi_hadir=1519,
            top_kategori="Calistung",
            tagihan_pending=7,
            estimasi_pemasukan=32300000,
            pemasukan_bulan_lalu=31365000,
            periode="2026-10",
            filter_tutor="Semua Tutor",
        )
        tren_info, est_info, fallback = _compute_trends_and_fallback(
            req, "Oktober 2026", "Semua Tutor"
        )
        self.assertIn("naik sekitar 4,0%", tren_info)
        self.assertIn("sudah sesuai", est_info)
        self.assertIn("Halo Mbak Nella, pada Oktober 2026 (Semua Tutor)", fallback)
        self.assertIn("Rp 32.615.000", fallback)
        self.assertIn("7 catatan pembayaran", fallback)

    def test_custom_fallback_text_strips_markdown(self) -> None:
        req = SummaryRequest(
            total_pemasukan=500000,
            sesi_hadir=10,
            fallback_text="**Ringkasan** custom",
        )
        _, _, fallback = _compute_trends_and_fallback(req, "periode ini", "Semua Tutor")
        self.assertEqual(fallback, "Ringkasan custom")

    def test_build_summary_prompt_contains_rules_and_data(self) -> None:
        req = SummaryRequest(total_pemasukan=1000000, sesi_hadir=40, murid_aktif=12)
        msgs = _build_summary_prompt(req, "Desember 2026", "Semua Tutor", "", "")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["role"], "user")
        self.assertIn("DILARANG memakai tanda bintang", msgs[0]["content"])
        self.assertIn("Desember 2026", msgs[0]["content"])
        self.assertIn("Rp 1.000.000", msgs[0]["content"])

    def test_resolve_llm_providers_json_and_fallback(self) -> None:
        providers_json = json.dumps(
            [
                {"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "key-1"},
                {"provider": "openai", "model": "gpt-4o-mini", "api_key_env": "TEST_OAI_KEY"},
            ]
        )
        with patch.dict(
            os.environ,
            {"LLM_PROVIDERS_JSON": providers_json, "TEST_OAI_KEY": "key-2"},
            clear=True,
        ):
            configs = _resolve_llm_providers()
            self.assertEqual(len(configs), 2)
            self.assertEqual(configs[0]["provider"], "gemini")
            self.assertEqual(configs[1]["api_key"], "key-2")

        with patch.dict(os.environ, {"LLM_PROVIDERS_JSON": "not-json"}, clear=True):
            self.assertEqual(_resolve_llm_providers(), [])
