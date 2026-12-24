#!/usr/bin/env python3
"""Comprehensive unit and integration tests for Phase 2 tagging schema, linter, and chunk splitter."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prepare_tagging_chunks  # noqa: E402
import tag_linter  # noqa: E402
from tag_schema import (  # noqa: E402
    DEFAULT_CHUNKS_DIR,
    DEFAULT_CLEAN_DATASET_PATH,
    DEFAULT_TAG_SCHEMA_PATH,
    CleanCorpus,
    CleanPoem,
    TaggingDataError,
    TagSchemaConfig,
    load_clean_corpus,
    load_tag_schema,
)


def _make_synthetic_corpus() -> CleanCorpus:
    """Build a compact synthetic corpus covering all categories, notes, threads, and time keywords."""
    poems = [
        CleanPoem(
            number=1,
            volume="玉葉和歌集巻第一",
            category="春歌上",
            author="紀貫之",
            kotobagaki="春たつ日よめる",
            waka_display="今日にあけて 昨日ににぬは みな人の 心に春の 立にけらしな",
            notes_text=None,
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
        CleanPoem(
            number=2,
            volume="玉葉和歌集巻第二",
            category="春歌下",
            author="詠み人しらず",
            kotobagaki="弥生つごもりの日",
            waka_display="ゆく春を をしむこころの 夕暮に さくらの花そ ちりまかひける",
            notes_text=None,
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
        CleanPoem(
            number=3,
            volume="玉葉和歌集巻第三",
            category="夏歌",
            author="詠み人しらず",
            kotobagaki="更衣をよめる",
            waka_display="今朝よりは 花のたもとも ぬきかへて ひとへのそてに 夏やきぬらん",
            notes_text=None,
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
        CleanPoem(
            number=4,
            volume="玉葉和歌集巻第四",
            category="秋歌上",
            author="詠み人しらず",
            kotobagaki="七夕の夜",
            waka_display="あまのかは よもすからこそ わたりけれ ほしあひのそらに あきかせそふく",
            notes_text=None,
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
        CleanPoem(
            number=5,
            volume="玉葉和歌集巻第五",
            category="秋歌下",
            author="詠み人しらず",
            kotobagaki="題しらず",
            waka_display="さ夜ふけて ありあけの月を なかむれは しかの音さへそ かなしかりける",
            notes_text="左注に九月十三夜とあり",
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
        CleanPoem(
            number=6,
            volume="玉葉和歌集巻第六",
            category="冬歌",
            author="詠み人しらず",
            kotobagaki="としのくれに",
            waka_display="暁の かねのひひきに 年くれて しののめちかく 雪そつもれる",
            notes_text=None,
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
        CleanPoem(
            number=7,
            volume="玉葉和歌集巻第十四",
            category="雑歌一",
            author="前参議経盛",
            kotobagaki="按察使公通家にて人々に歌よませける時、つかはしける",
            waka_display="やまのはに 雲はかかれと われひとり こころのうちは すみわたりけり",
            notes_text=None,
            thread_id="T01",
            thread_role="root",
            reply_to=None,
            reply_children=(8,),
            is_selectable=True,
        ),
        CleanPoem(
            number=8,
            volume="玉葉和歌集巻第十四",
            category="雑歌一",
            author="按察使公通",
            kotobagaki="返し",
            waka_display="有明の 月のひかりを みるたびに 子の日のまつも 思ひいてつる",
            notes_text=None,
            thread_id="T01",
            thread_role="reply",
            reply_to=7,
            reply_children=(),
            is_selectable=False,
        ),
        CleanPoem(
            number=9,
            volume="玉葉和歌集巻第十五",
            category="雑歌二",
            author="詠み人しらず",
            kotobagaki="題しらず",
            waka_display="やまふかく すみぬるみにも いにしへの こころのみちは わすれさりけり",
            notes_text=None,
            thread_id=None,
            thread_role=None,
            reply_to=None,
            reply_children=(),
            is_selectable=True,
        ),
    ]
    by_num = {p.number: p for p in poems}
    selectable = tuple(sorted(p.number for p in poems if p.is_selectable))
    non_selectable = frozenset(p.number for p in poems if not p.is_selectable)
    return CleanCorpus(
        poems_by_number=by_num,
        selectable_numbers=selectable,
        selectable_set=frozenset(selectable),
        non_selectable_set=non_selectable,
    )


def _make_valid_synthetic_tags() -> list[dict[str, Any]]:
    """Return a clean full-coverage tag list for `_make_synthetic_corpus()`."""
    return [
        {
            "number": 1,
            "seasons": ["spring"],
            "time_slots": ["any"],
            "events": ["risshun"],
            "event_evidence": "春たつ日",
            "time_override_reason": None,
        },
        {
            "number": 2,
            "seasons": ["spring"],
            "time_slots": ["evening"],
            "events": ["sangatsujin"],
            "event_evidence": "弥生つごもり",
            "time_override_reason": None,
        },
        {
            "number": 3,
            "seasons": ["summer"],
            "time_slots": ["morning"],
            "events": ["koromogae"],
            "event_evidence": "更衣",
            "time_override_reason": None,
        },
        {
            "number": 4,
            "seasons": ["autumn"],
            "time_slots": ["night"],
            "events": ["tanabata"],
            "event_evidence": "七夕の夜",
            "time_override_reason": None,
        },
        {
            "number": 5,
            "seasons": ["autumn"],
            "time_slots": ["dawn", "night"],
            "events": ["jusanya"],
            "event_evidence": "九月十三夜",  # exists in notes_text (左注)
            "time_override_reason": None,
        },
        {
            "number": 6,
            "seasons": ["winter"],
            "time_slots": ["dawn"],
            "events": ["seibo"],
            "event_evidence": "としのくれ",
            "time_override_reason": None,
        },
        {
            "number": 7,
            "seasons": ["any"],
            "time_slots": ["dawn"],
            "events": ["nenohi"],
            "event_evidence": "子の日のまつ",  # exists in reply child #8 waka_display
            "time_override_reason": None,
        },
        {
            "number": 9,
            "seasons": ["any"],
            "time_slots": ["any"],
            "events": [],
            "event_evidence": None,
        },
    ]


class TestTagSchemaLoader(unittest.TestCase):
    """Tests for `data/tag_schema.json` and `scripts/tag_schema.py`."""

    def test_load_real_schema_and_corpus(self) -> None:
        schema = load_tag_schema(DEFAULT_TAG_SCHEMA_PATH)
        self.assertEqual(schema.expected_total_poems, 2800)
        self.assertEqual(schema.expected_selectable_units, 2732)
        self.assertEqual(schema.expected_reply_poems, 68)
        self.assertEqual(schema.default_chunk_size, 100)
        self.assertEqual(schema.expected_chunk_count, 28)
        self.assertEqual(
            schema.specific_seasons,
            frozenset({"spring", "summer", "autumn", "winter"}),
        )
        self.assertEqual(
            schema.specific_time_slots,
            frozenset({"dawn", "morning", "day", "evening", "night"}),
        )
        self.assertEqual(len(schema.allowed_events), 16)
        self.assertEqual(
            schema.seasonal_category_requirements,
            {
                "春歌上": "spring",
                "春歌下": "spring",
                "夏歌": "summer",
                "秋歌上": "autumn",
                "秋歌下": "autumn",
                "冬歌": "winter",
            },
        )

        corpus = load_clean_corpus(DEFAULT_CLEAN_DATASET_PATH)
        self.assertEqual(len(corpus.poems_by_number), 2800)
        self.assertEqual(len(corpus.selectable_numbers), 2732)
        self.assertEqual(len(corpus.non_selectable_set), 68)

    def test_loader_error_handling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(TaggingDataError):
                load_tag_schema(tmp / "missing.json")
            with self.assertRaises(TaggingDataError):
                load_clean_corpus(tmp / "missing.json")

            bad_json = tmp / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(TaggingDataError):
                load_tag_schema(bad_json)

            bad_schema = tmp / "bad_schema.json"
            bad_schema.write_text("[]", encoding="utf-8")
            with self.assertRaises(TaggingDataError):
                load_tag_schema(bad_schema)


class TestTagLinterUnit(unittest.TestCase):
    """Unit tests covering valid cases, all Error conditions, and all Warning conditions."""

    schema: TagSchemaConfig
    corpus: CleanCorpus

    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = load_tag_schema(DEFAULT_TAG_SCHEMA_PATH)
        cls.corpus = _make_synthetic_corpus()

    def test_valid_full_records_pass_with_zero_errors_and_warnings(self) -> None:
        tags = _make_valid_synthetic_tags()
        report = tag_linter.lint_tag_records(tags, self.corpus, self.schema, partial=False)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(len(report.errors), 0)
        self.assertEqual(len(report.warnings), 0)
        self.assertEqual(report.total_records, 8)

    def test_valid_evidence_whitespace_collapsed_and_multi_evidence(self) -> None:
        # Whitespace-collapsed match across waka clauses + multi-evidence delimiter `/`
        tags = [
            {
                "number": 1,
                "seasons": ["spring"],
                "time_slots": ["any"],
                "events": ["risshun", "ganjitsu"],
                "event_evidence": "春たつ日 / 心に春の立にけらしな",
                "time_override_reason": None,
            }
        ]
        report = tag_linter.lint_tag_records(tags, self.corpus, self.schema, partial=True)
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(len(report.warnings), 0)

    def test_error_full_mode_missing_duplicate_out_of_range_and_child_included(self) -> None:
        # Missing #9, duplicate #1, out-of-range #9999, child #8 included
        tags = _make_valid_synthetic_tags()[:-1]  # drop #9
        tags.append(
            {
                "number": 1,
                "seasons": ["spring"],
                "time_slots": ["any"],
                "events": [],
                "event_evidence": None,
            }
        )
        tags.append(
            {
                "number": 8,  # reply child (is_selectable == False)
                "seasons": ["any"],
                "time_slots": ["dawn"],
                "events": [],
                "event_evidence": None,
            }
        )
        tags.append(
            {
                "number": 9999,  # out of range
                "seasons": ["any"],
                "time_slots": ["any"],
                "events": [],
                "event_evidence": None,
            }
        )
        report = tag_linter.lint_tag_records(tags, self.corpus, self.schema, partial=False)
        self.assertFalse(report.passed)
        codes = {issue.code for issue in report.errors}
        self.assertIn("MISSING_SELECTABLE_POEMS", codes)
        self.assertIn("DUPLICATE_NUMBER", codes)
        self.assertIn("NON_SELECTABLE_CHILD_INCLUDED", codes)
        self.assertIn("OUT_OF_RANGE_NUMBER", codes)

    def test_partial_mode_allows_subset_but_rejects_child_and_duplicates(self) -> None:
        ok_chunk = [
            {
                "number": 9,
                "seasons": ["any"],
                "time_slots": ["any"],
                "events": [],
                "event_evidence": None,
            }
        ]
        ok_report = tag_linter.lint_tag_records(
            ok_chunk, self.corpus, self.schema, partial=True, expected_numbers=[9]
        )
        self.assertTrue(ok_report.passed, ok_report.format_text())

        # Expected chunk mismatch
        mismatch_report = tag_linter.lint_tag_records(
            ok_chunk, self.corpus, self.schema, partial=True, expected_numbers=[1, 9]
        )
        self.assertFalse(mismatch_report.passed)
        self.assertIn(
            "MISSING_EXPECTED_CHUNK_POEMS",
            {e.code for e in mismatch_report.errors},
        )

        # Child poem rejected even in partial mode
        child_chunk = [
            {
                "number": 8,
                "seasons": ["any"],
                "time_slots": ["dawn"],
                "events": [],
                "event_evidence": None,
            }
        ]
        child_report = tag_linter.lint_tag_records(
            child_chunk, self.corpus, self.schema, partial=True
        )
        self.assertFalse(child_report.passed)
        self.assertIn(
            "NON_SELECTABLE_CHILD_INCLUDED",
            {e.code for e in child_report.errors},
        )

    def test_error_type_empty_enum_duplicate_and_any_mixing(self) -> None:
        # Root not a list
        root_report = tag_linter.lint_tag_records({}, self.corpus, self.schema, partial=True)
        self.assertFalse(root_report.passed)
        self.assertEqual(root_report.errors[0].code, "INVALID_ROOT_TYPE")

        bad_records: list[Any] = [
            "not-a-dict",
            {
                "number": True,  # bool must fail strict int check
                "seasons": "spring",  # wrong type
                "time_slots": [],  # empty array
                "events": "risshun",  # wrong type
                "event_evidence": 123,  # wrong type
                "time_override_reason": 456,  # wrong type
                "extra_field": "oops",  # unknown field
            },
            {
                "number": 9,
                "seasons": [],  # empty array
                "time_slots": ["midnight"],  # invalid enum
                "events": ["christmas"],  # invalid enum
                "event_evidence": None,
            },
            {
                "number": 9,
                "seasons": ["any", "spring"],  # any mixed
                "time_slots": ["any", "dawn"],  # any mixed
                "events": ["ganjitsu", "ganjitsu"],  # duplicate enum
                "event_evidence": None,
            },
            {
                "number": 9,
                "seasons": ["spring", "spring"],  # duplicate season
                "time_slots": ["dawn", "dawn"],  # duplicate time_slot
                "events": [],
                "event_evidence": None,
            },
        ]
        report = tag_linter.lint_tag_records(bad_records, self.corpus, self.schema, partial=True)
        self.assertFalse(report.passed)
        codes = {issue.code for issue in report.errors}
        expected_codes = {
            "INVALID_RECORD_TYPE",
            "INVALID_NUMBER_TYPE",
            "UNKNOWN_FIELDS",
            "INVALID_SEASONS_TYPE",
            "EMPTY_SEASONS",
            "EMPTY_TIME_SLOTS",
            "INVALID_EVENTS_TYPE",
            "INVALID_EVENT_EVIDENCE_TYPE",
            "INVALID_TIME_OVERRIDE_REASON_TYPE",
            "INVALID_TIME_SLOT_VALUE",
            "INVALID_EVENT_VALUE",
            "SEASONS_ANY_MIXED",
            "TIME_SLOTS_ANY_MIXED",
            "DUPLICATE_SEASON_VALUE",
            "DUPLICATE_TIME_SLOT_VALUE",
            "DUPLICATE_EVENT_VALUE",
        }
        self.assertTrue(expected_codes.issubset(codes), f"Missing error codes: {expected_codes - codes}")

    def test_error_seasonal_category_consistency_all_six_categories(self) -> None:
        # #1 春歌上, #2 春歌下, #3 夏歌, #4 秋歌上, #5 秋歌下, #6 冬歌
        test_cases = [
            (1, ["any"]),
            (1, ["winter"]),
            (2, ["any"]),
            (2, ["summer"]),
            (3, ["any"]),
            (3, ["spring"]),
            (4, ["any"]),
            (4, ["summer"]),
            (5, ["any"]),
            (5, ["winter"]),
            (6, ["any"]),
            (6, ["autumn"]),
        ]
        for number, bad_seasons in test_cases:
            with self.subTest(number=number, bad_seasons=bad_seasons):
                rec = [
                    {
                        "number": number,
                        "seasons": bad_seasons,
                        "time_slots": ["dawn"],
                        "events": [],
                        "event_evidence": None,
                    }
                ]
                report = tag_linter.lint_tag_records(rec, self.corpus, self.schema, partial=True)
                self.assertFalse(report.passed)
                self.assertIn(
                    "SEASONAL_CATEGORY_MISMATCH",
                    {e.code for e in report.errors},
                )

        # Multi-season containing required season MUST pass (e.g., 春歌下 with ["spring", "summer"])
        multi_ok = [
            {
                "number": 2,
                "seasons": ["spring", "summer"],
                "time_slots": ["evening"],
                "events": [],
                "event_evidence": None,
            }
        ]
        report_ok = tag_linter.lint_tag_records(multi_ok, self.corpus, self.schema, partial=True)
        self.assertTrue(report_ok.passed, report_ok.format_text())

    def test_error_event_evidence_presence_and_hallucination(self) -> None:
        # 1. events non-empty, evidence null -> MISSING_EVENT_EVIDENCE
        r1 = tag_linter.lint_tag_records(
            [
                {
                    "number": 1,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": ["risshun"],
                    "event_evidence": None,
                }
            ],
            self.corpus,
            self.schema,
            partial=True,
        )
        self.assertIn("MISSING_EVENT_EVIDENCE", {e.code for e in r1.errors})

        # 2. events non-empty, evidence whitespace -> MISSING_EVENT_EVIDENCE
        r2 = tag_linter.lint_tag_records(
            [
                {
                    "number": 1,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": ["risshun"],
                    "event_evidence": "   ",
                }
            ],
            self.corpus,
            self.schema,
            partial=True,
        )
        self.assertIn("MISSING_EVENT_EVIDENCE", {e.code for e in r2.errors})

        # 3. events empty, evidence non-null -> UNEXPECTED_EVENT_EVIDENCE
        for bad_ev in ("春たつ日", ""):
            r3 = tag_linter.lint_tag_records(
                [
                    {
                        "number": 1,
                        "seasons": ["spring"],
                        "time_slots": ["any"],
                        "events": [],
                        "event_evidence": bad_ev,
                    }
                ],
                self.corpus,
                self.schema,
                partial=True,
            )
            self.assertIn("UNEXPECTED_EVENT_EVIDENCE", {e.code for e in r3.errors})

        # 4. hallucinated evidence -> EVENT_EVIDENCE_NOT_FOUND
        r4 = tag_linter.lint_tag_records(
            [
                {
                    "number": 1,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": ["tanabata"],
                    "event_evidence": "存在しない七夕の語句",
                }
            ],
            self.corpus,
            self.schema,
            partial=True,
        )
        self.assertIn("EVENT_EVIDENCE_NOT_FOUND", {e.code for e in r4.errors})

        # 5. partially hallucinated multi-evidence -> EVENT_EVIDENCE_NOT_FOUND
        r5 = tag_linter.lint_tag_records(
            [
                {
                    "number": 1,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": ["risshun", "ganjitsu"],
                    "event_evidence": "春たつ日 / 架空の元日語句",
                }
            ],
            self.corpus,
            self.schema,
            partial=True,
        )
        self.assertIn("EVENT_EVIDENCE_NOT_FOUND", {e.code for e in r5.errors})

        # 6. trailing delimiter empty segment -> EVENT_EVIDENCE_NOT_FOUND
        r6 = tag_linter.lint_tag_records(
            [
                {
                    "number": 1,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": ["risshun"],
                    "event_evidence": "春たつ日 / ",
                }
            ],
            self.corpus,
            self.schema,
            partial=True,
        )
        self.assertIn("EVENT_EVIDENCE_NOT_FOUND", {e.code for e in r6.errors})

    def test_warning_strong_time_keyword_and_override_suppression(self) -> None:
        # #2 has 夕暮, #3 has 今朝, #4 has よもすから, #5 has さ夜, #6 has 暁/しののめ, #7 has reply child #8 with 有明
        for num, season in [
            (2, ["spring"]),
            (3, ["summer"]),
            (4, ["autumn"]),
            (5, ["autumn"]),
            (6, ["winter"]),
            (7, ["any"]),
        ]:
            with self.subTest(number=num):
                # Without time_override_reason -> Warning emitted, still passes
                rec = [
                    {
                        "number": num,
                        "seasons": season,
                        "time_slots": ["any"],
                        "events": [],
                        "event_evidence": None,
                        "time_override_reason": None,
                    }
                ]
                rep = tag_linter.lint_tag_records(rec, self.corpus, self.schema, partial=True)
                self.assertTrue(rep.passed, rep.format_text())
                self.assertIn(
                    "STRONG_TIME_KEYWORD_WITH_ANY",
                    {w.code for w in rep.warnings},
                )

                # Whitespace-only time_override_reason MUST NOT suppress warning
                rec_blank = [dict(rec[0], time_override_reason="   ")]
                rep_blank = tag_linter.lint_tag_records(
                    rec_blank, self.corpus, self.schema, partial=True
                )
                self.assertIn(
                    "STRONG_TIME_KEYWORD_WITH_ANY",
                    {w.code for w in rep_blank.warnings},
                )

                # Non-empty time_override_reason suppresses warning
                rec_override = [
                    dict(rec[0], time_override_reason="比喩表現のため時間帯限定しない")
                ]
                rep_override = tag_linter.lint_tag_records(
                    rec_override, self.corpus, self.schema, partial=True
                )
                self.assertTrue(rep_override.passed)
                self.assertEqual(len(rep_override.warnings), 0)

    def test_warning_excessive_time_slots(self) -> None:
        # 3 slots -> NO warning
        ok_3 = [
            {
                "number": 9,
                "seasons": ["any"],
                "time_slots": ["dawn", "morning", "day"],
                "events": [],
                "event_evidence": None,
            }
        ]
        rep_3 = tag_linter.lint_tag_records(ok_3, self.corpus, self.schema, partial=True)
        self.assertTrue(rep_3.passed)
        self.assertEqual(len(rep_3.warnings), 0)

        # 4 slots -> EXCESSIVE_TIME_SLOTS warning
        warn_4 = [
            {
                "number": 9,
                "seasons": ["any"],
                "time_slots": ["dawn", "morning", "day", "evening"],
                "events": [],
                "event_evidence": None,
            }
        ]
        rep_4 = tag_linter.lint_tag_records(warn_4, self.corpus, self.schema, partial=True)
        self.assertTrue(rep_4.passed)
        self.assertEqual([w.code for w in rep_4.warnings], ["EXCESSIVE_TIME_SLOTS"])

        # 5 slots -> EXCESSIVE_TIME_SLOTS warning
        warn_5 = [
            {
                "number": 9,
                "seasons": ["any"],
                "time_slots": ["dawn", "morning", "day", "evening", "night"],
                "events": [],
                "event_evidence": None,
            }
        ]
        rep_5 = tag_linter.lint_tag_records(warn_5, self.corpus, self.schema, partial=True)
        self.assertTrue(rep_5.passed)
        self.assertEqual([w.code for w in rep_5.warnings], ["EXCESSIVE_TIME_SLOTS"])


class TestRealDatasetAndChunkSplitter(unittest.TestCase):
    """Integration tests against real `data/gyokuyoshu_clean.json` and chunk generation."""

    def test_prepare_tagging_chunks_exact_invariants(self) -> None:
        corpus = load_clean_corpus(DEFAULT_CLEAN_DATASET_PATH)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "tagging_chunks"
            result = prepare_tagging_chunks.write_tagging_chunks(
                dataset_path=DEFAULT_CLEAN_DATASET_PATH,
                schema_path=DEFAULT_TAG_SCHEMA_PATH,
                output_dir=out_dir,
            )

            self.assertEqual(result.total_units, 2732)
            self.assertEqual(result.total_threads, 68)
            self.assertEqual(len(result.chunks), 28)

            chunk_files = sorted(out_dir.glob("chunk_*.json"))
            self.assertEqual(len(chunk_files), 28)
            self.assertEqual(chunk_files[0].name, "chunk_01.json")
            self.assertEqual(chunk_files[-1].name, "chunk_28.json")

            seen_numbers: list[int] = []
            seen_reply_numbers: set[int] = set()
            expected_root_numbers = {
                p.number for p in corpus.poems_by_number.values() if p.thread_role == "root"
            }
            self.assertEqual(len(expected_root_numbers), 68)

            required_unit_keys = {
                "number",
                "category",
                "author",
                "kotobagaki",
                "waka_display",
                "notes_text",
            }
            required_reply_keys = {"number", "author", "kotobagaki", "waka_display"}

            for idx, chunk_file in enumerate(chunk_files, start=1):
                units = json.loads(chunk_file.read_text(encoding="utf-8"))
                self.assertIsInstance(units, list)
                expected_len = 100 if idx < 28 else 32
                self.assertEqual(len(units), expected_len, f"{chunk_file.name} count mismatch")

                for unit in units:
                    self.assertTrue(required_unit_keys.issubset(unit.keys()))
                    num = unit["number"]
                    seen_numbers.append(num)
                    poem = corpus.poems_by_number[num]
                    self.assertTrue(poem.is_selectable)
                    if num in expected_root_numbers:
                        self.assertIn("reply_poem", unit, f"Root #{num} missing reply_poem")
                        reply = unit["reply_poem"]
                        self.assertTrue(required_reply_keys.issubset(reply.keys()))
                        child_num = reply["number"]
                        child = corpus.poems_by_number[child_num]
                        self.assertFalse(child.is_selectable)
                        self.assertEqual(child.reply_to, num)
                        self.assertEqual(reply["author"], child.author)
                        self.assertEqual(reply["kotobagaki"], child.kotobagaki)
                        self.assertEqual(reply["waka_display"], child.waka_display)
                        seen_reply_numbers.add(child_num)
                    else:
                        self.assertNotIn("reply_poem", unit)

            # Total 2,732, 0 duplicates, strictly ascending, exact selectable set
            self.assertEqual(len(seen_numbers), 2732)
            self.assertEqual(len(set(seen_numbers)), 2732)
            self.assertEqual(seen_numbers, sorted(seen_numbers))
            self.assertEqual(frozenset(seen_numbers), corpus.selectable_set)
            # All 68 reply poems attached
            self.assertEqual(len(seen_reply_numbers), 68)
            self.assertEqual(seen_reply_numbers, corpus.non_selectable_set)

    def test_generated_workspace_chunks_directory_matches_invariants(self) -> None:
        if not DEFAULT_CHUNKS_DIR.exists():
            self.skipTest("data/tagging_chunks/ not yet generated")
        chunk_files = sorted(DEFAULT_CHUNKS_DIR.glob("chunk_[0-9][0-9].json"))
        self.assertEqual(len(chunk_files), 28)
        total = 0
        threads = 0
        for path in chunk_files:
            units = json.loads(path.read_text(encoding="utf-8"))
            total += len(units)
            threads += sum(1 for u in units if "reply_poem" in u)
        self.assertEqual(total, 2732)
        self.assertEqual(threads, 68)

    def test_linter_cli_full_and_partial_exit_codes(self) -> None:
        corpus = load_clean_corpus(DEFAULT_CLEAN_DATASET_PATH)
        schema = load_tag_schema(DEFAULT_TAG_SCHEMA_PATH)

        # Generate a valid full-dataset mock tag list for all 2,732 selectable units
        full_tags: list[dict[str, Any]] = []
        for num in corpus.selectable_numbers:
            poem = corpus.poems_by_number[num]
            req_season = schema.seasonal_category_requirements.get(poem.category)
            full_tags.append(
                {
                    "number": num,
                    "seasons": [req_season] if req_season else ["any"],
                    "time_slots": ["dawn"],
                    "events": [],
                    "event_evidence": None,
                    "time_override_reason": None,
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            full_path = tmp / "poem_tags_full.json"
            full_path.write_text(json.dumps(full_tags, ensure_ascii=False), encoding="utf-8")

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                rc = tag_linter.main([str(full_path), "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertTrue(payload["passed"])
            self.assertEqual(payload["total_records"], 2732)
            self.assertEqual(payload["error_count"], 0)
            self.assertEqual(payload["warning_count"], 0)

            # Test --strict-warnings exit code 1 when warning exists
            # Poem #12 or #50? Use #5 ("春きぬと 思ひなしぬる 朝けより ...") which contains strong keyword `朝け`
            warn_chunk = [
                {
                    "number": 5,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": [],
                    "event_evidence": None,
                    "time_override_reason": None,
                }
            ]
            warn_path = tmp / "warn_chunk.json"
            warn_path.write_text(json.dumps(warn_chunk, ensure_ascii=False), encoding="utf-8")

            out_non_strict = io.StringIO()
            with redirect_stdout(out_non_strict):
                rc_non_strict = tag_linter.main([str(warn_path), "--partial"])
            self.assertEqual(rc_non_strict, 0)
            self.assertIn("STRONG_TIME_KEYWORD_WITH_ANY", out_non_strict.getvalue())

            out_strict = io.StringIO()
            with redirect_stdout(out_strict):
                rc_strict = tag_linter.main([str(warn_path), "--partial", "--strict-warnings"])
            self.assertEqual(rc_strict, 1)

            # Test missing file -> exit code 2
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_missing = tag_linter.main([str(tmp / "nonexistent.json")])
            self.assertEqual(rc_missing, 2)

            # Test invalid --expected-numbers-from without --partial -> exit code 2
            err_buf2 = io.StringIO()
            with redirect_stderr(err_buf2):
                rc_bad_args = tag_linter.main(
                    [str(warn_path), "--expected-numbers-from", str(warn_path)]
                )
            self.assertEqual(rc_bad_args, 2)

            # Test prepare_tagging_chunks invalid chunk_size -> TaggingDataError
            with self.assertRaises(TaggingDataError):
                prepare_tagging_chunks.split_into_chunks([], chunk_size=0)


if __name__ == "__main__":
    unittest.main()
