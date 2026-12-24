"""Unit and integration tests for JST astronomy and 25-year calendar generation."""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from astronomy_jst import (  # noqa: E402
    earthly_branch_index,
    is_rat_day,
    lunar_apparent_longitude_deg,
    solar_apparent_longitude_deg,
)
from generate_calendar_table import (  # noqa: E402
    DEFAULT_OUTPUT,
    load_allowed_event_ids,
    main as generate_main,
    validate_calendar_records,
)
from lunar_calendar_jst import build_jst_calendar  # noqa: E402


class TestAstronomyBenchmarks(unittest.TestCase):
    """Verify astronomical precision against Meeus textbook examples and known dates."""

    def test_meeus_example_25b_solar_longitude(self) -> None:
        # 1992-10-13 0h TT -> JDE 2448908.5; Meeus apparent longitude = 199.905989 deg
        lon = solar_apparent_longitude_deg(2448908.5)
        self.assertAlmostEqual(lon, 199.905989, delta=0.001)

    def test_meeus_example_47a_lunar_longitude(self) -> None:
        # 1992-04-12 0h TT -> JDE 2448724.5; Meeus apparent longitude = 133.167265 deg
        lon = lunar_apparent_longitude_deg(2448724.5)
        self.assertAlmostEqual(lon, 133.167265, delta=0.002)

    def test_earthly_branch_known_dates(self) -> None:
        # 2000-01-01 = 戊午 (午=6), 2024-01-01 = 甲子 (子=0), 2026-01-02 = 丙子 (子=0)
        self.assertEqual(earthly_branch_index(dt.date(2000, 1, 1)), 6)
        self.assertEqual(earthly_branch_index(dt.date(2024, 1, 1)), 0)
        self.assertTrue(is_rat_day(dt.date(2024, 1, 1)))
        self.assertFalse(is_rat_day(dt.date(2026, 1, 1)))
        self.assertTrue(is_rat_day(dt.date(2026, 1, 2)))


class TestCalendar2026To2050(unittest.TestCase):
    """Validate generated 2026-2050 JST calendar table and 2026-2028 key dates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
        cls.by_date = {row["jst_date"]: row for row in cls.data}
        cls.allowed_events = load_allowed_event_ids()

    def test_total_days_and_contiguous_range(self) -> None:
        self.assertEqual(len(self.data), 9131)
        self.assertEqual(self.data[0]["jst_date"], "2026-01-01")
        self.assertEqual(self.data[-1]["jst_date"], "2050-12-31")
        expected = dt.date(2026, 1, 1)
        for row in self.data:
            self.assertEqual(row["jst_date"], expected.isoformat())
            expected += dt.timedelta(days=1)

    def test_all_records_match_schema_and_sorted_events(self) -> None:
        valid_seasons = {"spring", "summer", "autumn", "winter"}
        for row in self.data:
            self.assertIn(row["active_season"], valid_seasons)
            self.assertGreaterEqual(row["lunar_month"], 1)
            self.assertLessEqual(row["lunar_month"], 12)
            self.assertGreaterEqual(row["lunar_day"], 1)
            self.assertLessEqual(row["lunar_day"], 30)
            self.assertIsInstance(row["is_leap_month"], bool)
            events = row["active_events"]
            self.assertEqual(events, sorted(set(events)))
            self.assertTrue(set(events).issubset(self.allowed_events))

    def test_2026_key_dates(self) -> None:
        # Four-ri solar terms
        self.assertEqual(self.by_date["2026-02-04"]["solar_term"], "立春")
        self.assertEqual(self.by_date["2026-02-03"]["active_season"], "winter")
        self.assertEqual(self.by_date["2026-02-04"]["active_season"], "spring")
        self.assertIn("risshun", self.by_date["2026-02-04"]["active_events"])

        self.assertEqual(self.by_date["2026-05-05"]["solar_term"], "立夏")
        self.assertEqual(self.by_date["2026-05-04"]["active_season"], "spring")
        self.assertEqual(self.by_date["2026-05-05"]["active_season"], "summer")
        self.assertIn("tango", self.by_date["2026-05-05"]["active_events"])

        self.assertEqual(self.by_date["2026-08-07"]["solar_term"], "立秋")
        self.assertEqual(self.by_date["2026-08-06"]["active_season"], "summer")
        self.assertEqual(self.by_date["2026-08-07"]["active_season"], "autumn")
        self.assertIn("risshu", self.by_date["2026-08-07"]["active_events"])

        self.assertEqual(self.by_date["2026-11-07"]["solar_term"], "立冬")
        self.assertEqual(self.by_date["2026-11-06"]["active_season"], "autumn")
        self.assertEqual(self.by_date["2026-11-07"]["active_season"], "winter")

        # Lunar New Year, Traditional Tanabata, Jugoya, Jusanya, Lunar New Year's Eve (晦日)
        lny = self.by_date["2026-02-17"]
        self.assertEqual((lny["lunar_year"], lny["lunar_month"], lny["lunar_day"], lny["is_leap_month"]), (2026, 1, 1, False))
        self.assertIn("ganjitsu", lny["active_events"])

        joya_lunar = self.by_date["2026-02-16"]
        self.assertEqual((joya_lunar["lunar_year"], joya_lunar["lunar_month"], joya_lunar["lunar_day"]), (2025, 12, 29))
        self.assertIn("joya", joya_lunar["active_events"])
        self.assertNotIn("seibo", joya_lunar["active_events"])
        self.assertIn("seibo", self.by_date["2026-02-15"]["active_events"])

        tanabata = self.by_date["2026-08-19"]
        self.assertEqual((tanabata["lunar_month"], tanabata["lunar_day"]), (7, 7))
        self.assertIn("tanabata", tanabata["active_events"])

        jugoya = self.by_date["2026-09-25"]
        self.assertEqual((jugoya["lunar_month"], jugoya["lunar_day"]), (8, 15))
        self.assertIn("jugoya", jugoya["active_events"])

        jusanya = self.by_date["2026-10-23"]
        self.assertEqual((jusanya["lunar_month"], jusanya["lunar_day"]), (9, 13))
        self.assertIn("jusanya", jusanya["active_events"])

        # Lunar month-end (晦日) events in 2026
        self.assertIn("sangatsujin", self.by_date["2026-05-16"]["active_events"])
        self.assertIn("natsubarae", self.by_date["2026-08-12"]["active_events"])
        self.assertIn("kugatsujin", self.by_date["2026-11-08"]["active_events"])

    def test_2027_key_dates(self) -> None:
        # Four-ri solar terms
        self.assertEqual(self.by_date["2027-02-04"]["solar_term"], "立春")
        self.assertEqual(self.by_date["2027-05-06"]["solar_term"], "立夏")
        self.assertEqual(self.by_date["2027-08-08"]["solar_term"], "立秋")
        self.assertEqual(self.by_date["2027-11-08"]["solar_term"], "立冬")

        # 2027 JST Lunar New Year is Feb 7 (New Moon at 00:56 JST; China CST is Feb 6)
        lny = self.by_date["2027-02-07"]
        self.assertEqual((lny["lunar_year"], lny["lunar_month"], lny["lunar_day"], lny["is_leap_month"]), (2027, 1, 1, False))
        self.assertIn("ganjitsu", lny["active_events"])

        joya_lunar = self.by_date["2027-02-06"]
        self.assertEqual((joya_lunar["lunar_year"], joya_lunar["lunar_month"], joya_lunar["lunar_day"]), (2026, 12, 30))
        self.assertIn("joya", joya_lunar["active_events"])

        # 2027-08-08 is BOTH 立秋 and Traditional Tanabata (旧7/7)!
        tana_risshu = self.by_date["2027-08-08"]
        self.assertEqual((tana_risshu["lunar_month"], tana_risshu["lunar_day"]), (7, 7))
        self.assertEqual(tana_risshu["active_events"], ["risshu", "tanabata"])

        jugoya = self.by_date["2027-09-15"]
        self.assertEqual((jugoya["lunar_month"], jugoya["lunar_day"]), (8, 15))
        self.assertIn("jugoya", jugoya["active_events"])

        jusanya = self.by_date["2027-10-12"]
        self.assertEqual((jusanya["lunar_month"], jusanya["lunar_day"]), (9, 13))
        self.assertIn("jusanya", jusanya["active_events"])

        # 2027 lunar 3/29 coincides with Gregorian 5/5 (tango + sangatsujin)
        self.assertEqual(self.by_date["2027-05-05"]["active_events"], ["sangatsujin", "tango"])
        self.assertIn("natsubarae", self.by_date["2027-08-01"]["active_events"])
        self.assertIn("kugatsujin", self.by_date["2027-10-28"]["active_events"])

    def test_2028_key_dates_and_leap_month_exclusion(self) -> None:
        # Four-ri solar terms
        self.assertEqual(self.by_date["2028-02-04"]["solar_term"], "立春")
        self.assertEqual(self.by_date["2028-05-05"]["solar_term"], "立夏")
        self.assertEqual(self.by_date["2028-08-07"]["solar_term"], "立秋")
        self.assertEqual(self.by_date["2028-11-07"]["solar_term"], "立冬")

        # 2028 JST Lunar New Year is Jan 27 (New Moon at 00:12 JST)
        lny = self.by_date["2028-01-27"]
        self.assertEqual((lny["lunar_year"], lny["lunar_month"], lny["lunar_day"], lny["is_leap_month"]), (2028, 1, 1, False))
        self.assertIn("ganjitsu", lny["active_events"])

        joya_lunar = self.by_date["2028-01-26"]
        self.assertEqual((joya_lunar["lunar_year"], joya_lunar["lunar_month"], joya_lunar["lunar_day"]), (2027, 12, 30))
        self.assertIn("joya", joya_lunar["active_events"])

        # 2028 has leap month 5 (閏5月): non-leap 5/5 triggers tango, leap 5/5 must NOT trigger tango
        normal_5_5 = [
            r for r in self.data
            if r["lunar_year"] == 2028 and r["lunar_month"] == 5 and r["lunar_day"] == 5 and not r["is_leap_month"]
        ]
        leap_5_5 = [
            r for r in self.data
            if r["lunar_year"] == 2028 and r["lunar_month"] == 5 and r["lunar_day"] == 5 and r["is_leap_month"]
        ]
        self.assertEqual(len(normal_5_5), 1)
        self.assertEqual(len(leap_5_5), 1)
        self.assertIn("tango", normal_5_5[0]["active_events"])
        self.assertNotIn("tango", leap_5_5[0]["active_events"])

        tanabata = self.by_date["2028-08-26"]
        self.assertEqual((tanabata["lunar_month"], tanabata["lunar_day"]), (7, 7))
        self.assertIn("tanabata", tanabata["active_events"])

        jugoya = self.by_date["2028-10-03"]
        self.assertEqual((jugoya["lunar_month"], jugoya["lunar_day"]), (8, 15))
        self.assertIn("jugoya", jugoya["active_events"])

        jusanya = self.by_date["2028-10-30"]
        self.assertEqual((jusanya["lunar_month"], jusanya["lunar_day"]), (9, 13))
        self.assertIn("jusanya", jusanya["active_events"])

        self.assertIn("sangatsujin", self.by_date["2028-04-24"]["active_events"])
        self.assertIn("natsubarae", self.by_date["2028-08-19"]["active_events"])
        self.assertIn("kugatsujin", self.by_date["2028-11-15"]["active_events"])

    def test_cli_determinism_and_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "cal_2026.json"
            rc = generate_main(["--start-year", "2026", "--end-year", "2026", "--output", str(out_path)])
            self.assertEqual(rc, 0)
            generated = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(generated), 365)
            self.assertEqual(generated, self.data[:365])

        with self.assertRaises(ValueError):
            build_jst_calendar(start_year=2030, end_year=2026)

        with self.assertRaises(ValueError):
            validate_calendar_records([], allowed_events=self.allowed_events, expected_days=10)


if __name__ == "__main__":
    unittest.main()
