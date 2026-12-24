#!/usr/bin/env python3
"""Unit and integration tests for `scripts/merge_poem_tags.py` and `data/poem_tags.json`."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import merge_poem_tags  # noqa: E402
import tag_linter  # noqa: E402
from tag_schema import (  # noqa: E402
    DEFAULT_CLEAN_DATASET_PATH,
    DEFAULT_TAG_SCHEMA_PATH,
    TaggingDataError,
    load_clean_corpus,
    load_tag_schema,
)


class TestMergePoemTagsUnit(unittest.TestCase):
    """Synthetic unit tests for chunk discovery, sorting, and error handling."""

    def test_discover_and_merge_sorts_ascending_and_ignores_input_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_dir = Path(tmpdir)
            # Input chunks should be ignored by discover_chunk_tag_files
            (chunks_dir / "chunk_01.json").write_text("[]", encoding="utf-8")
            (chunks_dir / "chunk_02_tags.json").write_text(
                json.dumps(
                    [
                        {
                            "number": 20,
                            "seasons": ["any"],
                            "time_slots": ["any"],
                            "events": [],
                            "event_evidence": None,
                        },
                        {
                            "number": 10,
                            "seasons": ["spring"],
                            "time_slots": ["morning"],
                            "events": [],
                            "event_evidence": None,
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (chunks_dir / "chunk_01_tags.json").write_text(
                json.dumps(
                    [
                        {
                            "number": 5,
                            "seasons": ["spring"],
                            "time_slots": ["any"],
                            "events": [],
                            "event_evidence": None,
                        },
                        {
                            "number": 1,
                            "seasons": ["spring"],
                            "time_slots": ["any"],
                            "events": ["risshun"],
                            "event_evidence": "春たつ日",
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            files = merge_poem_tags.discover_chunk_tag_files(chunks_dir)
            self.assertEqual([p.name for p in files], ["chunk_01_tags.json", "chunk_02_tags.json"])

            merged = merge_poem_tags.load_and_merge_chunk_records(files, expected_chunk_count=2)
            self.assertEqual([r["number"] for r in merged], [1, 5, 10, 20])

    def test_duplicate_number_across_chunks_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_dir = Path(tmpdir)
            rec = [
                {
                    "number": 1,
                    "seasons": ["spring"],
                    "time_slots": ["any"],
                    "events": [],
                    "event_evidence": None,
                }
            ]
            (chunks_dir / "chunk_01_tags.json").write_text(json.dumps(rec), encoding="utf-8")
            (chunks_dir / "chunk_02_tags.json").write_text(json.dumps(rec), encoding="utf-8")
            files = merge_poem_tags.discover_chunk_tag_files(chunks_dir)
            with self.assertRaises(TaggingDataError):
                merge_poem_tags.load_and_merge_chunk_records(files)

    def test_wrong_chunk_count_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks_dir = Path(tmpdir)
            (chunks_dir / "chunk_01_tags.json").write_text("[]", encoding="utf-8")
            files = merge_poem_tags.discover_chunk_tag_files(chunks_dir)
            with self.assertRaises(TaggingDataError):
                merge_poem_tags.load_and_merge_chunk_records(files, expected_chunk_count=28)

    def test_missing_directory_raises(self) -> None:
        with self.assertRaises(TaggingDataError):
            merge_poem_tags.discover_chunk_tag_files(Path("/nonexistent/tagging_chunks_dir"))


class TestMergedPoemTagsIntegration(unittest.TestCase):
    """Integration tests against the generated `data/poem_tags.json`."""

    def test_poem_tags_json_passes_strict_full_linter_and_is_sorted(self) -> None:
        tags_path = merge_poem_tags.DEFAULT_OUTPUT_PATH
        if not tags_path.exists():
            self.skipTest("data/poem_tags.json not yet generated")

        corpus = load_clean_corpus(DEFAULT_CLEAN_DATASET_PATH)
        schema = load_tag_schema(DEFAULT_TAG_SCHEMA_PATH)
        records = json.loads(tags_path.read_text(encoding="utf-8"))

        self.assertIsInstance(records, list)
        self.assertEqual(len(records), schema.expected_selectable_units)
        numbers = [r["number"] for r in records]
        self.assertEqual(numbers, sorted(numbers))
        self.assertEqual(tuple(numbers), corpus.selectable_numbers)

        report = tag_linter.lint_tag_file(
            tags_path,
            dataset_path=DEFAULT_CLEAN_DATASET_PATH,
            schema_path=DEFAULT_TAG_SCHEMA_PATH,
            partial=False,
        )
        self.assertTrue(report.passed, report.format_text())
        self.assertEqual(len(report.errors), 0)
        self.assertEqual(len(report.warnings), 0)

    def test_cli_merge_to_temp_output_succeeds(self) -> None:
        chunks_dir = merge_poem_tags.DEFAULT_CHUNKS_DIR
        if not chunks_dir.exists() or len(list(chunks_dir.glob("chunk_[0-9][0-9]_tags.json"))) < 28:
            self.skipTest("All 28 chunk tag files not present")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "poem_tags.json"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = merge_poem_tags.main(["--output", str(out_path)])
            self.assertEqual(rc, 0, err_buf.getvalue())
            self.assertTrue(out_path.exists())
            self.assertIn("errors=0 warnings=0", out_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
