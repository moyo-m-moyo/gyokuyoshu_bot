"""SQLite integration and unit tests for D1 schema and seed SQL files."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
MIGRATIONS_DIR = REPO_ROOT / "worker" / "migrations"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_d1_seed import generate_seed_files, sql_literal  # noqa: E402


EVENT_CANDIDATES_SQL = """
SELECT p.number
FROM poems p
WHERE p.is_selectable = 1
  AND EXISTS (
    SELECT 1 FROM poem_events pe
    WHERE pe.poem_number = p.number
      AND pe.event_id IN ({placeholders})
  )
  AND EXISTS (
    SELECT 1 FROM poem_time_slots pts
    WHERE pts.poem_number = p.number
      AND pts.time_slot IN (?, 'any')
  )
  AND NOT EXISTS (
    SELECT 1 FROM post_history ph
    WHERE ph.jst_date = ?
      AND ph.poem_number = p.number
  )
ORDER BY p.number ASC
"""

NORMAL_CANDIDATES_SQL = """
SELECT p.number
FROM poems p
WHERE p.is_selectable = 1
  AND NOT EXISTS (
    SELECT 1 FROM poem_events pe
    WHERE pe.poem_number = p.number
  )
  AND EXISTS (
    SELECT 1 FROM poem_seasons ps
    WHERE ps.poem_number = p.number
      AND ps.season IN (?, 'any')
  )
  AND EXISTS (
    SELECT 1 FROM poem_time_slots pts
    WHERE pts.poem_number = p.number
      AND pts.time_slot IN (?, 'any')
  )
  AND NOT EXISTS (
    SELECT 1 FROM post_history ph
    WHERE ph.jst_date = ?
      AND ph.poem_number = p.number
  )
ORDER BY p.number ASC
"""


class TestD1SeedAndQueries(unittest.TestCase):
    """Execute generated D1 migrations against real sqlite3 and assert all invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.init_sql = (MIGRATIONS_DIR / "0001_init.sql").read_text(encoding="utf-8")
        cls.poems_sql = (MIGRATIONS_DIR / "0002_seed_poems.sql").read_text(encoding="utf-8")
        cls.calendar_sql = (MIGRATIONS_DIR / "0003_seed_calendar.sql").read_text(encoding="utf-8")

        cls.conn = sqlite3.connect(":memory:")
        cls.conn.execute("PRAGMA foreign_keys = ON;")
        cls.conn.executescript(cls.init_sql)
        cls.conn.executescript(cls.poems_sql)
        cls.conn.executescript(cls.calendar_sql)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.conn.close()

    def setUp(self) -> None:
        self.conn.execute("DELETE FROM post_history;")
        self.conn.execute("DELETE FROM bsky_session;")
        self.conn.commit()

    def test_no_explicit_transaction_statements_in_migrations(self) -> None:
        tx_pattern = re.compile(r"^\s*(BEGIN\b|COMMIT\b|END\s+TRANSACTION\b)", re.IGNORECASE | re.MULTILINE)
        for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
            content = sql_file.read_text(encoding="utf-8")
            self.assertIsNone(
                tx_pattern.search(content),
                f"Forbidden transaction statement found in {sql_file.name}",
            )

    def test_exact_row_counts_after_seed(self) -> None:
        cur = self.conn.cursor()
        self.assertEqual(cur.execute("SELECT COUNT(*) FROM poems").fetchone()[0], 2800)
        self.assertEqual(
            cur.execute("SELECT COUNT(*) FROM poems WHERE is_selectable = 1").fetchone()[0], 2732
        )
        self.assertEqual(
            cur.execute("SELECT COUNT(*) FROM poems WHERE is_selectable = 0").fetchone()[0], 68
        )
        self.assertEqual(
            cur.execute("SELECT COUNT(*) FROM poems WHERE reply_number IS NOT NULL").fetchone()[0], 68
        )
        self.assertEqual(
            cur.execute("SELECT COUNT(*) FROM poems WHERE notes_text IS NOT NULL").fetchone()[0], 29
        )
        self.assertEqual(
            cur.execute("SELECT COUNT(DISTINCT poem_number) FROM poem_events").fetchone()[0], 108
        )
        self.assertEqual(
            cur.execute("SELECT COUNT(DISTINCT poem_number) FROM poem_seasons").fetchone()[0], 2732
        )
        self.assertEqual(
            cur.execute("SELECT COUNT(DISTINCT poem_number) FROM poem_time_slots").fetchone()[0], 2732
        )
        self.assertEqual(cur.execute("SELECT COUNT(*) FROM calendar_days").fetchone()[0], 9131)

    def test_seed_is_idempotent_on_reexecution(self) -> None:
        self.conn.executescript(self.poems_sql)
        self.conn.executescript(self.calendar_sql)
        cur = self.conn.cursor()
        self.assertEqual(cur.execute("SELECT COUNT(*) FROM poems").fetchone()[0], 2800)
        self.assertEqual(cur.execute("SELECT COUNT(*) FROM calendar_days").fetchone()[0], 9131)

    def test_event_day_selection_and_same_day_dedup(self) -> None:
        cur = self.conn.cursor()
        # 2026-02-04 is 立春 (risshun)
        season, events_json = cur.execute(
            "SELECT active_season, active_events_json FROM calendar_days WHERE jst_date = ?",
            ("2026-02-04",),
        ).fetchone()
        self.assertEqual(season, "spring")
        events = json.loads(events_json)
        self.assertEqual(events, ["risshun"])

        sql = EVENT_CANDIDATES_SQL.format(placeholders=",".join("?" for _ in events))
        morning_cands = [
            r[0] for r in cur.execute(sql, (*events, "morning", "2026-02-04")).fetchall()
        ]
        self.assertGreater(len(morning_cands), 0)
        # Poem #1 and #2 are risshun + time_slot any
        self.assertIn(1, morning_cands)
        self.assertIn(2, morning_cands)

        # Record poem #1 in post_history for 2026-02-04 -> must be excluded same day
        cur.execute(
            """
            INSERT INTO post_history (jst_date, jst_hour, poem_number, reply_poem_number, selection_mode, post_uri, reply_uri, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("2026-02-04", 8, 1, None, "event", "at://did:example/post/1", None, "2026-02-04T08:00:00Z"),
        )
        after_dedup = [
            r[0] for r in cur.execute(sql, (*events, "morning", "2026-02-04")).fetchall()
        ]
        self.assertNotIn(1, after_dedup)
        self.assertEqual(len(after_dedup), len(morning_cands) - 1)

        # Next day (2026-02-05) would not exclude #1 based on 2026-02-04 history
        other_day = [
            r[0] for r in cur.execute(sql, (*events, "morning", "2026-02-05")).fetchall()
        ]
        self.assertIn(1, other_day)

    def test_normal_day_strictly_excludes_event_poems_and_time_mismatches(self) -> None:
        cur = self.conn.cursor()
        # 2026-03-10 is a normal spring day (no events)
        season, events_json = cur.execute(
            "SELECT active_season, active_events_json FROM calendar_days WHERE jst_date = ?",
            ("2026-03-10",),
        ).fetchone()
        self.assertEqual(season, "spring")
        self.assertEqual(json.loads(events_json), [])

        night_cands = set(
            r[0] for r in cur.execute(NORMAL_CANDIDATES_SQL, (season, "night", "2026-03-10")).fetchall()
        )
        self.assertGreater(len(night_cands), 500)

        # ZERO event poems may appear in normal day pool
        all_event_poems = set(
            r[0] for r in cur.execute("SELECT DISTINCT poem_number FROM poem_events").fetchall()
        )
        self.assertTrue(night_cands.isdisjoint(all_event_poems))

        # ZERO non-selectable (reply) poems may appear
        reply_poems = set(
            r[0] for r in cur.execute("SELECT number FROM poems WHERE is_selectable = 0").fetchall()
        )
        self.assertTrue(night_cands.isdisjoint(reply_poems))

        # Poem #5 is spring + [dawn, morning]: MUST appear in morning, MUST NOT appear in night
        morning_cands = set(
            r[0] for r in cur.execute(NORMAL_CANDIDATES_SQL, (season, "morning", "2026-03-10")).fetchall()
        )
        self.assertIn(5, morning_cands)
        self.assertNotIn(5, night_cands)

        # Winter-only poem must NOT appear in spring normal pool
        winter_only = cur.execute(
            """
            SELECT ps.poem_number
            FROM poem_seasons ps
            WHERE ps.season = 'winter'
              AND NOT EXISTS (SELECT 1 FROM poem_seasons ps2 WHERE ps2.poem_number = ps.poem_number AND ps2.season IN ('spring', 'any'))
              AND NOT EXISTS (SELECT 1 FROM poem_events pe WHERE pe.poem_number = ps.poem_number)
            LIMIT 1
            """
        ).fetchone()[0]
        self.assertNotIn(winter_only, morning_cands)
        self.assertNotIn(winter_only, night_cands)

    def test_bsky_session_single_row_constraint(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO bsky_session (id, did, handle, access_jwt, refresh_jwt, updated_at) VALUES (1, 'did:plc:abc', 'bot.bsky.social', 'a', 'r', '2026-01-01T00:00:00Z')"
        )
        with self.assertRaises(sqlite3.IntegrityError):
            cur.execute(
                "INSERT INTO bsky_session (id, did, handle, access_jwt, refresh_jwt, updated_at) VALUES (2, 'did:plc:def', 'bot2.bsky.social', 'a', 'r', '2026-01-01T00:00:00Z')"
            )

    def test_sql_literal_and_deterministic_generation(self) -> None:
        self.assertEqual(sql_literal(None), "NULL")
        self.assertEqual(sql_literal(True), "1")
        self.assertEqual(sql_literal(False), "0")
        self.assertEqual(sql_literal("it's"), "'it''s'")
        with self.assertRaises(TypeError):
            sql_literal(["bad"])

        with tempfile.TemporaryDirectory() as tmpdir:
            p_sql, c_sql = generate_seed_files(out_dir=Path(tmpdir))
            self.assertEqual(p_sql.read_text(encoding="utf-8"), self.poems_sql)
            self.assertEqual(c_sql.read_text(encoding="utf-8"), self.calendar_sql)


if __name__ == "__main__":
    unittest.main()
