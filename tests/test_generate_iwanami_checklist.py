#!/usr/bin/env python3
"""Unit and integration tests for Iwanami Bunko verification checklist generation."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_iwanami_checklist as gic  # noqa: E402
import iwanami_checklist_data as icd  # noqa: E402
import nichibunken_parser as nbp  # noqa: E402


def _make_nb_entry(
    number: int,
    section_id: str,
    section_title: str,
    author_name: str,
    author_code: str,
    waka_kana: str = "あ−い−う−え−お",
    *,
    alt_number: int | None = None,
) -> nbp.NichibunkenEntry:
    resolved_alt = number if alt_number is None else alt_number
    return nbp.NichibunkenEntry(
        number=number,
        number_raw=f"{number:05d}",
        section_id=section_id,
        section_title=section_title,
        anchor_id=f"{section_id}-{number:03d}",
        author_raw=f"{author_name} ({author_code})",
        author_name=author_name,
        author_code=author_code,
        waka_kana=waka_kana,
        waka_clauses=tuple(waka_kana.split("\u2212")),
        alt_number=resolved_alt,
        alt_number_raw=f"{resolved_alt:05d}",
    )


def _make_nb_dataset(entries: list[nbp.NichibunkenEntry]) -> nbp.NichibunkenDataset:
    summary = nbp.summarize_entries(
        entries=entries,
        encoding="utf-8",
        meta_charset="UTF-8",
        byte_size=1024,
    )
    return nbp.NichibunkenDataset(
        source_path=Path("synthetic.html"),
        entries=tuple(entries),
        summary=summary,
        by_number={e.number: e for e in entries},
        by_alt_number={
            e.alt_number: e for e in entries if e.alt_number is not None
        },
    )


class TestVolumeAndPositionCalculation(unittest.TestCase):
    """Tests for Nichibunken section title parsing and volume boundary correction."""

    def test_parse_nb_section_title_variants(self) -> None:
        self.assertEqual(
            icd.parse_nb_section_title("玉葉集\u3000巻一：春上"),
            ("巻一", "春歌上", "巻一：春歌上"),
        )
        self.assertEqual(
            icd.parse_nb_section_title("玉葉集\u3000巻七：賀"),
            ("巻七", "賀歌", "巻七：賀歌"),
        )
        self.assertEqual(
            icd.parse_nb_section_title("玉葉集\u3000巻十一：恋三"),
            ("巻十一", "恋歌三", "巻十一：恋歌三"),
        )
        self.assertEqual(
            icd.parse_nb_section_title("玉葉集\u3000巻二十：神祇"),
            ("巻二十", "神祇歌", "巻二十：神祇歌"),
        )

    def test_volume_boundary_correction_and_formatting(self) -> None:
        # Simulate NIJL #1104 labeled as 旅歌, while NB aligns alt_number=1104 to NB #1103 (end of 巻七：賀)
        entries = [
            _make_nb_entry(
                1037 + i,
                "i016-007",
                "玉葉集\u3000巻七：賀",
                "番号外作者",
                "999",
                alt_number=1038 + i,
            )
            for i in range(67)
        ]
        entries.append(
            _make_nb_entry(
                1104,
                "i016-008",
                "玉葉集\u3000巻八：旅",
                "千里",
                "023",
                alt_number=1105,
            )
        )
        nb_dataset = _make_nb_dataset(entries)
        sr_by_id = {sr.section_id: sr for sr in nb_dataset.summary.section_ranges}

        nijl_1104 = {
            "number": 1104,
            "volume": "玉葉和歌集巻第八",
            "category": "旅歌",
            "author": "",
            "kotobagaki": "大嘗会悠紀方稲舂歌",
            "waka_display": "いにしへに 今をくらふの 里人は 世ゝにこえたる みしねをそつく",
            "notes": None,
        }
        pos = icd.compute_corrected_position(
            nijl_1104, nb_dataset.by_alt_number[1104], sr_by_id
        )
        self.assertEqual(pos.display_name, "巻七：賀歌")
        self.assertEqual(pos.position_in_volume, 67)
        self.assertEqual(pos.volume_total, 67)
        self.assertEqual(pos.percent_approx, 100)
        self.assertEqual(pos.boundary_tag, "巻末")
        self.assertTrue(pos.is_nijl_mismatch)
        self.assertEqual(
            pos.format_position_long(),
            "巻七：賀歌 — 67首中 67首目（約100%・巻末）",
        )
        mismatch_note = pos.format_mismatch_note()
        self.assertIsNotNone(mismatch_note)
        assert mismatch_note is not None
        self.assertIn("旅歌", mismatch_note)
        self.assertIn("賀歌", mismatch_note)
        self.assertIn("末尾", mismatch_note)


class TestSyntheticChecklistGeneration(unittest.TestCase):
    """Tests for target extraction, warning notes, error handling, and rendering."""

    def test_synthetic_all_three_categories_and_consecutive_empty(self) -> None:
        honka = [
            {
                "number": 1,
                "number_raw": "00001",
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "院御製",
                "kotobagaki": "春詞書",
                "waka_display": "一首目 の 和歌 本文 です",
                "notes": None,
            },
            {
                "number": 2,
                "number_raw": "00002",
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "",
                "kotobagaki": "夢にみえける歌",
                "waka_display": "二首目 の 和歌 本文 です",
                "notes": None,
            },
            {
                "number": 3,
                "number_raw": "00003",
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "",
                "kotobagaki": "連続空欄の詞書",
                "waka_display": "三首目 の 和歌 本文 です",
                "notes": None,
            },
            {
                "number": 4,
                "number_raw": "00004",
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "尚侍藤原■子朝臣",
                "kotobagaki": "花をよめる",
                "waka_display": "四首目 の 和歌 本文 です",
                "notes": None,
            },
            {
                "number": 5,
                "number_raw": "00005",
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "二条院宣旨",
                "kotobagaki": "思ひいつ＋＋とかきて",
                "waka_display": "五首目 の 和歌 本文 です",
                "notes": {"左注原表記": "左注テスト本文"},
            },
            {
                "number": 6,
                "number_raw": "00006",
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "紀貫之",
                "kotobagaki": "結びの詞書",
                "waka_display": "六首目 の 和歌 本文 です",
                "notes": None,
            },
        ]
        entries = [
            _make_nb_entry(1, "i016-001", "玉葉集\u3000巻一：春上", "伏見院", "629"),
            _make_nb_entry(2, "i016-001", "玉葉集\u3000巻一：春上", "番号外作者", "999"),
            _make_nb_entry(3, "i016-001", "玉葉集\u3000巻一：春上", "番号外作者", "999"),
            _make_nb_entry(4, "i016-001", "玉葉集\u3000巻一：春上", "番号外作者", "999"),
            _make_nb_entry(5, "i016-001", "玉葉集\u3000巻一：春上", "番号外作者", "999"),
            _make_nb_entry(6, "i016-001", "玉葉集\u3000巻一：春上", "貫之", "035"),
        ]
        nb_dataset = _make_nb_dataset(entries)

        ds = icd.build_checklist_from_loaded(
            honka=honka,
            nb_dataset=nb_dataset,
            kotobagaki_odoriji_targets=((5, "思ひいつ＋＋とかきて", "テスト確認理由"),),
            strict_validate_targets=False,
        )
        self.assertEqual([item.poem.number for item in ds.items], [2, 3, 4, 5])
        self.assertTrue(ds.items[0].high_alert)  # #2 follows 伏見院(629)
        self.assertFalse(ds.items[1].high_alert)  # #3 follows #2 (999)

        md = gic.render_checklist_markdown(ds)
        self.assertIn("矛盾警告", md)
        self.assertIn("夢歌注記", md)
        self.assertIn("#1 `院御製`", md)  # nearest non-empty author for consecutive #3
        self.assertIn("尚侍藤原■子朝臣", md)
        self.assertIn("思ひいつ＋＋とかきて", md)
        self.assertIn("左注テスト本文", md)
        self.assertEqual(md.count("- 岩波文庫確認結果: "), 4)

    def test_error_on_missing_nijl_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "nonexistent.json"
            with self.assertRaises(icd.ChecklistGenerationError):
                icd.load_nijl_honka(missing)

    def test_error_on_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_json = Path(tmpdir) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(icd.ChecklistGenerationError):
                icd.load_nijl_honka(bad_json)

    def test_error_on_missing_kotobagaki_excerpt(self) -> None:
        honka = [
            {
                "number": 1,
                "volume": "玉葉和歌集巻第一",
                "category": "春歌上",
                "author": "紀貫之",
                "kotobagaki": "別の詞書",
                "waka_display": "あ い う え お",
                "notes": None,
            }
        ]
        nb_dataset = _make_nb_dataset(
            [_make_nb_entry(1, "i016-001", "玉葉集\u3000巻一：春上", "貫之", "035")]
        )
        with self.assertRaises(icd.ChecklistGenerationError):
            icd.build_checklist_from_loaded(
                honka=honka,
                nb_dataset=nb_dataset,
                kotobagaki_odoriji_targets=((1, "存在しない抜粋＋＋", "理由"),),
                strict_validate_targets=False,
            )


class TestRealDatasetIntegration(unittest.TestCase):
    """Integration tests against the actual read-only NIJL and Nichibunken files."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.nijl_path = REPO_ROOT / "data" / "gyokuyoshu.json"
        cls.nb_path = (
            REPO_ROOT / "data" / "reference" / "nichibunken_waka_i016.html"
        )
        cls.dataset = icd.build_checklist_dataset(
            nijl_path=cls.nijl_path,
            nichibunken_path=cls.nb_path,
            strict_validate_targets=True,
        )
        cls.markdown = gic.render_checklist_markdown(cls.dataset)

    def test_counts_and_ordering(self) -> None:
        ds = self.dataset
        self.assertEqual(ds.total_honka, 2800)
        self.assertEqual(ds.aligned_honka, 2800)
        self.assertEqual(ds.volume_boundary_correction_count, 19)
        self.assertEqual(ds.missing_char_poem_count, 7)
        self.assertEqual(ds.missing_char_unique_pattern_count, 5)
        self.assertEqual(ds.empty_author_c_count, 12)
        self.assertEqual(ds.kotobagaki_odoriji_count, 2)
        self.assertEqual(len(ds.items), 21)

        numbers = tuple(item.poem.number for item in ds.items)
        self.assertEqual(numbers, icd.EXPECTED_ALL_TARGET_NUMBERS)
        self.assertEqual(list(numbers), sorted(set(numbers)))

    def test_key_positions_and_boundary_correction(self) -> None:
        by_num = {item.poem.number: item for item in self.dataset.items}

        # #16: 巻一：春歌上 — 135首中 16首目（約12%）
        p16 = by_num[16].poem.corrected_position
        self.assertEqual(p16.display_name, "巻一：春歌上")
        self.assertEqual((p16.position_in_volume, p16.volume_total, p16.percent_approx), (16, 135, 12))
        self.assertFalse(p16.is_nijl_mismatch)

        # #1104: NIJL 旅歌 -> corrected 巻七：賀歌 — 67首中 67首目（約100%・巻末）
        p1104 = by_num[1104].poem.corrected_position
        self.assertEqual(p1104.display_name, "巻七：賀歌")
        self.assertEqual((p1104.position_in_volume, p1104.volume_total, p1104.percent_approx), (67, 67, 100))
        self.assertEqual(p1104.boundary_tag, "巻末")
        self.assertTrue(p1104.is_nijl_mismatch)
        self.assertEqual(p1104.nijl_category, "旅歌")

        # #1104's next neighbor #1105 is start of 巻八：旅歌
        next_1104 = by_num[1104].next_poem
        self.assertIsNotNone(next_1104)
        assert next_1104 is not None
        self.assertEqual(next_1104.number, 1105)
        self.assertEqual(next_1104.corrected_position.display_name, "巻八：旅歌")
        self.assertEqual(next_1104.corrected_position.position_in_volume, 1)
        self.assertEqual(next_1104.corrected_position.boundary_tag, "巻頭")

        # #2784: 巻二十：神祇歌 — 74首中 57首目（約77%）
        p2784 = by_num[2784].poem.corrected_position
        self.assertEqual(p2784.display_name, "巻二十：神祇歌")
        self.assertEqual((p2784.position_in_volume, p2784.volume_total, p2784.percent_approx), (57, 74, 77))

    def test_required_warnings_and_annotations_present(self) -> None:
        by_num = {item.poem.number: item for item in self.dataset.items}

        # High alerts on #1391 and #2338 only
        self.assertTrue(by_num[1391].high_alert)
        self.assertTrue(by_num[2338].high_alert)
        self.assertEqual(
            [item.poem.number for item in self.dataset.items if item.high_alert],
            [1391, 2338],
        )

        # Dream & oracle annotations
        self.assertTrue(any("夢歌注記" in d for d in by_num[2338].check_details))
        self.assertTrue(any("夢歌注記" in d for d in by_num[2465].check_details))
        self.assertTrue(any("託宣注記" in d for d in by_num[2784].check_details))

        # Consecutive empty author #2659 -> #2660 cites #2658 前権少僧都源信
        self.assertTrue(
            any("#2658" in d and "前権少僧都源信" in d for d in by_num[2659].check_details)
        )
        self.assertTrue(
            any("#2658" in d and "前権少僧都源信" in d for d in by_num[2660].check_details)
        )

    def test_markdown_contains_all_unabridged_poems_and_neighbors(self) -> None:
        md = self.markdown
        # 21 index table checkboxes + 21 detail heading checkboxes = 42
        self.assertEqual(md.count("| - [ ] | #"), 21)
        self.assertEqual(md.count("\n- [ ] #"), 21)
        self.assertEqual(md.count("- 岩波文庫確認結果: "), 21)

        # Verify every target poem and its neighbors appear unabridged
        for item in self.dataset.items:
            self.assertIn(item.poem.waka_display, md)
            if item.poem.kotobagaki:
                self.assertIn(item.poem.kotobagaki, md)
            self.assertIsNotNone(item.prev_poem)
            self.assertIsNotNone(item.next_poem)
            assert item.prev_poem is not None
            assert item.next_poem is not None
            self.assertIn(item.prev_poem.waka_display, md)
            self.assertIn(item.next_poem.waka_display, md)

    def test_cli_writes_output_to_temp_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "checklist.md"
            rc = gic.main(
                [
                    "--nijl",
                    str(self.nijl_path),
                    "--nichibunken",
                    str(self.nb_path),
                    "--output",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            content = out_path.read_text(encoding="utf-8")
            self.assertEqual(content, self.markdown)


if __name__ == "__main__":
    unittest.main()
